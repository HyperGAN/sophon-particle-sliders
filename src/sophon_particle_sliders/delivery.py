"""Export the completed Sophon slider without modifying any resumable state."""

import hashlib
import json
from pathlib import Path

from particle_sliders.export_v2 import EXPORT_V2, export_weights, verify_receipt, write_receipt


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export_policy(resume):
    """Only the owning CLI's hash-bound receipt can mark a FULL for v2 delivery."""
    if resume is None:
        return EXPORT_V2
    if isinstance(resume, dict):
        return None
    path = Path(resume)
    if path.name == "training.pt":
        marker = path.with_name("run.json")
    elif path.name.startswith("FULL-") and path.suffix == ".pt":
        marker = path.with_name("COMMIT-" + path.stem[5:] + ".json")
    else:
        return None
    if not marker.is_file():
        return None
    saved = json.loads(marker.read_text())
    if "export_policy" not in saved:
        return None
    if saved["export_policy"] != EXPORT_V2 or saved["FULL"]["sha256"] != sha256(path):
        raise ValueError("Sophon export policy or FULL checksum differs from its receipt")
    return EXPORT_V2


def export(session, path, *, policy, full, target, groups):
    """Keep initialization and partial snapshots raw, including the restored starting step."""
    if policy is None or session.game.completed_steps != target:
        session.export_inference(path, selection="raw")
        return {}
    with export_weights(session.game, policy=policy, adapter=session.game.backend.slider,
                        groups=groups, observation=session.binding.observation) as proof:
        session.export_inference(path, selection="raw")
    write_receipt(path, dict(proof, training_sha256=full["sha256"]))
    return {"export_v2": verify_receipt(path)}
