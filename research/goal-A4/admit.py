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


def header(path):
    with path.open("rb") as data:
        header_bytes, = struct.unpack("<Q", data.read(8))
        tensors = json.loads(data.read(header_bytes))
    tensors.pop("__metadata__", None)
    return tensors


def mib(size):
    return (size + 2**20 - 1) // 2**20


def mandatory_bytes(base):
    index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    sizes, layers_seen = [0, 0], set()
    for shard in sorted(set(index.values())):
        for key, spec in header(base / shard).items():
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
    return sizes


def speech_bytes(root):
    # NativeRuntime retains the original layers, FP32 talker heads on GPU1
    # and FP32 E2/HiFT on GPU0. The original layer LoRAs may use BF16.
    loras = [0, 0]
    heads = 0
    layers = set()
    for key, spec in header(root / "talker/model.safetensors").items():
        elements = math.prod(spec["shape"])
        if key.startswith("layers."):
            match = re.fullmatch(r"layers\.(\d+)\..+\.lora_[AB]", key)
            if not match or spec["dtype"] != "F32":
                raise ValueError("unexpected original layer adapter " + key)
            number = int(match.group(1))
            gpu = int(layer_device(number).split(":")[1])
            loras[gpu] += 2 * elements
            layers.add(number)
        else:
            if spec["dtype"] not in ("BF16", "F32"):
                raise ValueError("unexpected talker head dtype")
            heads += 4 * elements
    if layers != set(range(64)):
        raise ValueError("incomplete acoustic layer adapters")
    decoder = 0
    for name in ("e2/model.safetensors", "e2/hift.safetensors"):
        for spec in header(root / name).values():
            if spec["dtype"] != "F32":
                raise ValueError("unexpected original E2 tensor dtype")
            decoder += 4 * math.prod(spec["shape"])
    return loras, heads, decoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--speech", required=True, type=Path)
    args = parser.parse_args()
    trunk = mandatory_bytes(args.base)
    loras, heads, decoder = speech_bytes(args.speech)
    bound = [mib(trunk[0] + loras[0] + decoder), mib(trunk[1] + loras[1] + heads)]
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
        print(json.dumps({"stage": "insufficient_for_mandatory_weights" if refused else "mandatory_weights_lower_bound_fits",
                          "leased_gpu_order": PLAN["physical_gpu_ids"], "mandatory_weights_mib": bound,
                          "base_trunk_embedding_lmhead_mib": list(map(mib, trunk)),
                          "talker_layer_lora_lower_bound_mib": list(map(mib, loras)),
                          "gpu1_talker_head_mib": mib(heads), "gpu0_decoder_mib": mib(decoder),
                          "total_mib": [devices[i][0] for i in range(2)], "free_mib": [devices[i][1] for i in range(2)],
                          "free_floor_mib": 5120, "new_model_forwards": 0, "owner_granted": False}, sort_keys=True))
        return 75 if refused else 0


if __name__ == "__main__":
    raise SystemExit(main())
