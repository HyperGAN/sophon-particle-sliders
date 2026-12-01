"""Check mandatory BF16 allocation lower bounds under the A4 two-GPU speech leases."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import math
from pathlib import Path
import re
import struct
import subprocess

from sophon_speech.placement import PLAN, layer_device


def mandatory_mib(base):
    index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    sizes, layers_seen = [0, 0], set()
    for shard in sorted(set(index.values())):
        with (base / shard).open("rb") as data:
            header_bytes, = struct.unpack("<Q", data.read(8))
            header = json.loads(data.read(header_bytes))
        for key, spec in header.items():
            layer = re.match(r"language_model\.model\.layers\.(\d+)\.", key)
            if layer:
                number = int(layer.group(1))
                gpu = int(layer_device(number).split(":")[1])
                layers_seen.add(number)
            elif key in {"language_model.model.embed_tokens.weight", "language_model.lm_head.weight"}:
                gpu = 1
            else:
                continue
            if index.get(key) != shard or spec["dtype"] != "BF16":
                raise ValueError("unexpected source tensor " + key)
            sizes[gpu] += math.prod(spec["shape"]) * 2
    if layers_seen != set(range(64)):
        raise ValueError("incomplete trunk")
    return [(x + 2**20 - 1) // 2**20 for x in sizes]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    args = parser.parse_args()
    bound = mandatory_mib(args.base)
    lease_dir = Path.home() / ".cache/particle-sliders"
    lease_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as held:
        for gpu in PLAN["physical_gpu_ids"]:
            lease = held.enter_context((lease_dir / f"gpu{gpu}.lock").open("a+"))
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(json.dumps({"stage": "lease_wait", "busy_gpu": gpu}))
                return 73
        raw = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.total,memory.free",
                                       "--format=csv,noheader,nounits"], text=True)
        devices = {i: (cap, free) for i, cap, free in (map(int, row.split(",")) for row in raw.splitlines())}
        refused = any(devices[i][1] - 5120 < n for i, n in enumerate(bound))
        print(json.dumps({"stage": "insufficient_for_trunk" if refused else "trunk_lower_bound_fits",
                          "leased_gpu_order": PLAN["physical_gpu_ids"], "mandatory_trunk_and_heads_mib": bound,
                          "total_mib": [devices[i][0] for i in range(2)], "free_mib": [devices[i][1] for i in range(2)],
                          "free_floor_mib": 5120, "new_model_forwards": 0, "owner_granted": False}, sort_keys=True))
        return 75 if refused else 0


if __name__ == "__main__":
    raise SystemExit(main())
