"""The joint2 winner on the real journal, native trunk binding and archive readers on CPU."""
from hashlib import sha256
import json
from pathlib import Path

import pytest
import torch
from particle_sliders.joint2 import JointComparatorCritic, SharedNetProjection
from particle_sliders.export_v2 import EXPORT_V2, verify_receipt
from particle_sliders.inference import read_inference
from particle_sliders.lifecycle import SessionConfig, read_packet

from sophon_speech import cli
from sophon_speech_v2 import backend as cycle28, joint2_backend as backend
from test_anima_v2_speech import Runtime, events


def options_for(tmp_path):
    record = events(tmp_path)
    return dict(source_dir="/original", base_model_dir="/base", speech_model_dir="/speech",
                device="cpu", placement={"fixture": "cpu"}, cache_file=record["path"],
                cache_bytes=record["bytes"], cache_sha256=record["sha256"], steps=2)


@pytest.fixture
def fake_native(monkeypatch):
    for module in (backend, cycle28):
        monkeypatch.setattr(module, "NativeRuntime", Runtime)
    monkeypatch.setattr(backend.original, "validate_options", lambda *a, **kw: None)


def test_joint2_training_stream_ownership_and_archives(tmp_path, fake_native):
    options = options_for(tmp_path)
    config = SessionConfig(backend.BACKEND, "tiny-native-speech", **options)
    with backend.open_training(config, admission=None) as session:
        game = session.game
        row = game.rows[0]
        slider = game.backend.slider
        assert type(game).__name__ == "Joint2Game" and isinstance(game.critic, JointComparatorCritic)
        assert game.signature["formulation"]["formulation"] == "particle-joint2-r16-v1"
        assert len(slider.names) == 8 and game.prior.z.shape == (256, 4)
        assert all(isinstance(b, SharedNetProjection) for b in slider.branches)
        assert {id(b.net) for b in slider.branches} == {id(slider.net)}
        torch.testing.assert_close(game.backend.sample(row, scale=0), row.neutral, rtol=0, atol=0)
        session.train(stop_after=1)
        full = session.checkpoint()
        artifact = session.export_inference()
        assert any(key.startswith("net.") for key in artifact["network"])
        expected = game.backend.sample(row).detach()
        assert not torch.equal(expected, row.neutral)
        x = torch.zeros(1, 1, 4)
        thinker = game.backend.runtime.m.layers[0].self_attn.q_proj.base
        with slider.scaled(1):
            torch.testing.assert_close(thinker(x), slider.branches[0].org_forward(x), rtol=0, atol=0)
        step = game.step()
    with backend.open_training(config, admission=None, resume=full) as resumed:
        assert resumed.game.step() == step
    local = {k: options[k] for k in backend.LOCAL_KEYS}
    request = dict(input_file=row.row.input_file, native_state=row.row.native_state)
    with backend.open_inference(artifact, options=local, admission=None, operation="response",
                                native_request=request) as session:
        torch.testing.assert_close(session.response(**request), expected, rtol=0, atol=0)


class Chosen(Exception):
    """Stops cli.train once it has picked a training backend."""


def test_fresh_public_fits_train_joint2_and_archived_fulls_keep_cycle28(tmp_path, fake_native, monkeypatch):
    options = options_for(tmp_path)
    chosen = []
    for module in (backend, cycle28):
        def pick(config, *, admission, resume=None, module=module):
            chosen.append((module, config.backend))
            raise Chosen
        monkeypatch.setattr(module, "open_training", pick)
    archived = {"manifest": {"config": SessionConfig(cycle28.BACKEND, "old", **options).as_dict()}}
    for config, resume in ((SessionConfig("sophon_speech", "fresh", **options), None),
                           (SessionConfig("sophon_speech", "old", **options), archived),
                           (SessionConfig("sophon_speech", "c28", formulation="anima-2b-v2", **options), None)):
        with pytest.raises(Chosen):
            cli.train(config, tmp_path / config.cohort, admission=None, resume=resume)
    assert chosen == [(backend, backend.BACKEND), (cycle28, cycle28.BACKEND), (cycle28, cycle28.BACKEND)]


def test_archived_cycle28_factories_stay_byte_identical():
    # Archived RAWs and FULLs bind these files' sha256 and their classes' module names.
    root = Path(cycle28.__file__).parents[1]
    assert {name: sha256((root / name).read_bytes()).hexdigest() for name in FROZEN} == FROZEN


def test_public_delivery_only_adjusts_the_last_native_speech_export(tmp_path, fake_native):
    config = SessionConfig("sophon_speech", "speech-v2", **options_for(tmp_path))
    first, second = tmp_path / "first", tmp_path / "second"
    cli.train(config, first, admission=None, stop_after=1)
    resume = first / "FULL-000001.pt"
    cli.train(config, second, admission=None, stop_after=2, resume=resume)
    for folder, step in ((first, 0), (first, 1), (second, 1), (second, 2)):
        commit = json.loads((folder / f"COMMIT-{step:06d}.json").read_text())
        assert commit["export_policy"] == EXPORT_V2
        raw = Path(commit["RAW"]["path"])
        full = read_packet(commit["FULL"]["path"])["payload"]["game"]["network"]
        deployed = read_inference(raw)["network"]
        changed = {k for k, v in deployed.items() if not torch.equal(v, full[k])}
        if step < 2:
            assert not changed and "export_v2" not in commit
            assert not raw.with_suffix(".pt.export-v2.json").exists()
            continue
        proof = verify_receipt(raw)
        assert proof == commit["export_v2"]
        assert proof["training_sha256"] == commit["FULL"]["sha256"]
        assert proof["sha256"] == commit["RAW"]["sha256"]
        assert proof["report"]["num_sites"] == 8
        assert bool(changed) == (proof["status"] == "calibrated")
        assert all(key.endswith(".up.weight") for key in changed)

    marker = first / "COMMIT-000001.json"
    receipt = json.loads(marker.read_text())
    receipt["FULL"]["sha256"] = "0" * 64
    marker.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="checksum"):
        cli.train(config, tmp_path / "tampered", admission=None, stop_after=2, resume=resume)
    # Unmarked archived packets keep their original export law.
    legacy = tmp_path / "archive.pt"
    legacy.write_bytes(resume.read_bytes())
    old = tmp_path / "legacy"
    cli.train(config, old, admission=None, stop_after=2, resume=legacy)
    assert "export_v2" not in json.loads((old / "COMMIT-000002.json").read_text())
    original = read_inference(old / "RAW-000002.pt")["network"]
    assert all(torch.equal(value, full[k]) for k, value in original.items())


FROZEN = {
    "sophon_speech_v2/backend.py": "cadcf7d1368f2c7ede4f06970d3febcd9ef8f65b4e6d6c654928db914ba5b9a4",
    "sophon_speech_v2/trunk.py": "72a6948eee83236ca1365e3b8a827e8e662501621fd277b786f737217ed1079a",
    "sophon_speech/backend.py": "e61c1481085b6c0759b552bd6a1495af72c881613a116959cfc168699636b889",
}
