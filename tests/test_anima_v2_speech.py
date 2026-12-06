"""Exercise the real journal, native trunk binding, stock game and archive readers on CPU."""
from types import SimpleNamespace
from threading import RLock

import pytest
import torch
from torch import nn
from particle_sliders.lifecycle import SessionConfig

from sophon_speech import cache
from sophon_speech_v2 import backend
from sophon_speech_v2.trunk import TalkerResponse


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        for role in ("q", "k", "v", "o"):
            host = nn.Module()
            host.base = nn.Linear(4, 4)
            setattr(self, role + "_proj", host)

    def forward(self, x, keys, values):
        q, k, v = [getattr(self, role + "_proj").base(x) for role in ("q", "k", "v")]
        y = nn.functional.scaled_dot_product_attention(q, torch.cat((keys, k), 1), torch.cat((values, v), 1))
        return self.o_proj.base(y)


class Talker(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Module(), nn.Module()])
        for layer in self.layers:
            layer.self_attn = Attention()
        self.reg = nn.Linear(4, 5120)
        self.fm = nn.Identity()
        self.fm.from_z = self.fm.forward

    def trunk(self, x, pos, keys, values, mask, *, cache):
        for i, layer in enumerate(self.layers):
            x = x + layer.self_attn(x, keys[i], values[i])
        return x, None


class Runtime:
    def __init__(self, _):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(234)
            self.m = Talker().requires_grad_(False).eval()
        self.pg_device = torch.device("cpu")
        self.lock = RLock()
        self.owner = SimpleNamespace(check=lambda: None)
        self.response = None
        self.model_identity = {"fixture": "CPU random two-layer talker; original 5120-coordinate frame"}

    def close(self):
        if self.response:
            self.response.close()
            self.response = None


def events(tmp_path):
    runtime = Runtime({})
    rows = []
    for index in range(2):
        x = torch.tensor([[[.1, -.2, .3, .4]]]) + index
        state = {"r": index, "p": 1}
        keys = [x.clone(), x.clone()]
        inputs = dict(args=(x, torch.tensor([[1]]), keys, keys, torch.ones(1, 1, 1, 2, dtype=torch.bool)),
                      kwargs={"cache": [None, None]}, native_state=state, model_identity=runtime.model_identity)
        journal = cache.OnceJournal(tmp_path / f"case-{index}")
        def run(data):
            return runtime.m.trunk(*data["args"], **data["kwargs"])
        y, _ = journal.call("neutral-native-trunk", inputs, lambda: run(inputs))
        positive = {**inputs, "args": (x + .25, *inputs["args"][1:])}
        py, _ = journal.call("positive-EV-same-prior-trunk", positive, lambda: run(positive))
        y, py = y[:, -1], py[:, -1]
        context = dict(model_identity=runtime.model_identity, native_state=state, actual_teacher_calls=journal.calls,
                       same_prior_KV_and_action_state=True, positive_action_independently_KF=True,
                       previous_acoustic_frames=0)
        rows.append(dict(neutral_y=y.repeat(1, 1280), positive_y=py.repeat(1, 1280), context=context,
                         neutral=runtime.m.reg(y), target=runtime.m.reg(py)))
    path = tmp_path / "native-KF-cache.pt"
    cache.save(path, dict(schema="Sophon-original-native-KF-cache-v1", model_identity=runtime.model_identity, rows=rows))
    return cache.file_record(path)


def test_public_training_stream_ownership_and_archives(tmp_path, monkeypatch):
    record = events(tmp_path)
    options = dict(source_dir="/original", base_model_dir="/base", speech_model_dir="/speech",
                   device="cpu", placement={"fixture": "cpu"}, cache_file=record["path"],
                   cache_bytes=record["bytes"], cache_sha256=record["sha256"], steps=2)
    monkeypatch.setattr(backend.original, "validate_options", lambda *a, **kw: None)
    monkeypatch.setattr(backend, "NativeRuntime", Runtime)
    config = SessionConfig(backend.BACKEND, "tiny-native-speech", **options)
    with backend.open_training(config, admission=None) as session:
        game = session.game
        row = game.rows[0]
        assert len(game.backend.slider.names) == 8 and game.prior.z.shape == (256, 4)
        torch.testing.assert_close(game.backend.sample(row, scale=0), row.neutral, rtol=0, atol=0)
        session.train(stop_after=1)
        full = session.checkpoint()
        artifact = session.export_inference()
        expected = game.backend.sample(row).detach()
        assert not torch.equal(expected, row.neutral)
        assert all(torch.count_nonzero(p.up.weight) for p in game.backend.slider.branches)
        x = torch.zeros(1, 1, 4)
        thinker = game.backend.runtime.m.layers[0].self_attn.q_proj.base
        with game.backend.slider.scaled(1):
            torch.testing.assert_close(thinker(x), game.backend.slider.branches[0].org_forward(x), rtol=0, atol=0)
        step = game.step()
    with backend.open_training(config, admission=None, resume=full) as resumed:
        assert resumed.game.step() == step
    local = {k: options[k] for k in backend.LOCAL_KEYS}
    request = dict(input_file=row.row.input_file, native_state=row.row.native_state)
    with backend.open_inference(artifact, options=local, admission=None, operation="response",
                                native_request=request) as session:
        reloaded = session.response(**request)
        torch.testing.assert_close(reloaded, expected, rtol=0, atol=0)
        with pytest.raises(ValueError, match="first-KF state"):
            session.response(**{**request, "native_state": {"r": "wrong"}})
