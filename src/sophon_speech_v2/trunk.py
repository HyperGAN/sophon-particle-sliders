"""Differentiate the native talker trunk from its recorded neutral first-KF input."""
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

import torch
from torch import nn

from particle_sliders.anima_v2 import Cycle28Projection, shared_particles
from particle_sliders.audio import PreparedAudioResponse
from sophon_speech.cache import file_record, load_cache


class TalkerSlider(nn.Module):
    def __init__(self, runtime):
        super().__init__()
        self.particles = shared_particles(device=runtime.pg_device)
        self.branches = nn.ModuleList()
        self.names = []
        self._hosts = []
        self._strength = 0.
        object.__setattr__(self, "_talker", runtime.m)
        self._original = runtime.m.trunk
        if runtime.response is not None:
            raise ValueError("The native talker already owns a slider")
        try:
            for index, layer in enumerate(runtime.m.layers):
                for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    # The frozen upstream LoRA switches on only inside layer_fwd_t.
                    # Its original base linear is called on both talker and thinker streams.
                    host = getattr(layer.self_attn, name).base
                    if not isinstance(host, nn.Linear) or host.weight.requires_grad:
                        raise ValueError("Expected a frozen native attention base projection")
                    path = f"layers.{index}.self_attn.{name}.base"
                    branch = Cycle28Projection(path, host, self.particles, attach=False)
                    self._hosts.append((host, vars(host).get("forward"), branch))
                    self.branches.append(branch)
                    self.names.append(path)
                    host.forward = branch.forward
            runtime.m.trunk = self._adapted
        except BaseException:
            self.close()
            raise

    def _adapted(self, *args, **kwargs):
        # The thinker shares these very same weights. Only a talker trunk call
        # activates the branches, both during fit and autoregressive synthesis.
        previous = [branch.multiplier for branch in self.branches]
        try:
            for branch in self.branches:
                branch.multiplier = self._strength
            return self._original(*args, **kwargs)
        finally:
            for branch, strength in zip(self.branches, previous):
                branch.multiplier = strength

    @contextmanager
    def scaled(self, strength):
        strength = float(strength)
        if not 0 <= strength <= 1:
            raise ValueError("Sophon supports strengths between zero and one")
        previous, self._strength = self._strength, strength
        try:
            yield
        finally:
            self._strength = previous

    def close(self):
        if self._talker.trunk == self._adapted:
            self._talker.trunk = self._original
        for host, previous, branch in reversed(self._hosts):
            if host.forward != branch.forward:
                raise RuntimeError("Another projection owns the native attention forward")
            if previous is None:
                del host.forward
            else:
                host.forward = previous
        self._hosts.clear()


@dataclass(frozen=True)
class TrunkRow:
    input_file: dict
    native_state: dict
    scale: float = 1.


def checked(record):
    path = Path(record["path"])
    if file_record(path) != record:
        raise ValueError("Native first-KF journal record differs from its cache")
    return path


def paired_rows(options, runtime):
    cache = dict(path=options["cache_file"], bytes=options["cache_bytes"], sha256=options["cache_sha256"])
    stored = load_cache(cache["path"], runtime.model_identity, runtime.pg_device, cache)
    rows = []
    for row in stored:
        context = row.row.context
        calls = context["actual_teacher_calls"]
        # The neutral returns before the single positive-EV replay, at the exact
        # matched first KF. Prior neutral trunk calls are other native events.
        neutral, positive = (json.loads(checked(call["claim"]).read_text()) for call in calls[-2:])
        if (neutral["label"], positive["label"]) != ("neutral-native-trunk", "positive-EV-same-prior-trunk"):
            raise ValueError("Expected the matched neutral/positive original talker calls")
        checked(neutral["input"])
        rows.append(PreparedAudioResponse(TrunkRow(neutral["input"], context["native_state"]), row.target, row.neutral))
    return rows


class TalkerResponse:
    family = "sophon_original_talker_first_KF_cycle28"
    def __init__(self, runtime):
        self.runtime = runtime
        self.model_identity = runtime.model_identity
        self.slider = self.network = TalkerSlider(runtime)
        runtime.response = self.slider
        self.fresh_initialization = None

    def metadata(self):
        return dict(model=self.model_identity, targets=self.slider.names,
                    fresh_initialization=self.fresh_initialization,
                    protocol="full-talker-QKVO-same-prior-first-KF")

    def generated(self, row):
        return self.sample(row, scale=row.row.scale)

    def sample(self, row, *, scale=1.):
        return self.frame(input_file=row.row.input_file, native_state=row.row.native_state, strength=scale)

    def frame(self, *, input_file, native_state, strength=1., seed=0):
        runtime = self.runtime
        runtime.owner.check()
        # Source-bound producer packets also contain Python and NumPy RNG state.
        # The neutral trunk receives only its returned tensor inputs.
        # The producer's RNG record includes the NumPy uint32 MT19937 state.
        from numpy._core.multiarray import _reconstruct
        allowed = [np.ndarray, np.dtype, type(np.dtype("uint32")), _reconstruct,
                   (_reconstruct, "numpy.core.multiarray._reconstruct")]
        with torch.serialization.safe_globals(allowed):
            packet = torch.load(checked(input_file), map_location="cpu", weights_only=True)
        data = packet["inputs"]
        if data["model_identity"] != self.model_identity or data["native_state"] != native_state:
            raise ValueError("Native model or first-KF state differs from the paired teacher")
        x, pos, keys, values, mask = data["args"]
        cache = data["kwargs"]["cache"]
        layer_devices = [next(layer.parameters()).device for layer in runtime.m.layers]
        keys = [v.to(d) for v, d in zip(keys, layer_devices, strict=True)]
        values = [v.to(d) for v, d in zip(values, layer_devices, strict=True)]
        cache = [None if kv is None else tuple(v.to(d) for v in kv)
                 for kv, d in zip(cache, layer_devices, strict=True)]
        device = runtime.pg_device
        with self.slider.scaled(strength), runtime.lock, torch.autocast(device.type, dtype=torch.bfloat16,
                                                                   enabled=device.type == "cuda"):
            y, _ = runtime.m.trunk(x.to(device), pos.to(device), keys, values, mask.to(device), cache=cache)
        frame = runtime.m.fm.from_z(runtime.m.reg(y[:, -1].float()).float())
        if frame.shape != (1, 5120) or frame.dtype != torch.float32 or not torch.isfinite(frame).all():
            raise ValueError("Expected one complete native 5120-coordinate acoustic frame")
        return frame

    def close(self):
        self.runtime.close()
