"""Train and restore the Anima V2 game on the original matched Sophon talker inputs."""
from contextlib import contextmanager

import torch
from particle_sliders.anima_v2 import PG_SOURCE_PROFILE, PG_VERSION, PROFILE, PairedFormCritic, geometry
from particle_sliders.anima_v2_attachment import (
    NativeConstruction, PairedFieldRows, open_native_training, paired_native_game,
)
from particle_sliders.field_critic import seed_initialization_rng
from particle_sliders.inference import InferenceBackend, InferenceBinding, native_identity
from particle_sliders.lifecycle import Binding, Capabilities
from particle_sliders.response import ResponseBackend, ResponseCapabilities

from sophon_speech import contract as original
from sophon_speech.backend import preflight_inference
from sophon_speech.finished_audio import generate
from sophon_speech.native import NativeRuntime
from sophon_speech.placement import admitted
from .trunk import TalkerResponse, paired_rows

BACKEND = "sophon_speech_anima_v2"
PROTOCOL = "sophon-original-64-layer-talker-qkvo-first-KF-E2-HiFT24k-anima-v2"
LOCAL_KEYS = {"source_dir", "base_model_dir", "speech_model_dir", "device", "placement"}
PARAMETERS = {"formulation": PROFILE, "pg_version": PG_VERSION, "pg_source_profile": PG_SOURCE_PROFILE,
              "penalty_input_domain": "continuous", "ema_decay": None}
CAPABILITIES = ResponseCapabilities(
    "routed_particle_gan", "speech", "sophon_original_native_KF_acoustic_frame", "continuous_vector",
    (1, 5120), PG_VERSION, PG_SOURCE_PROFILE, "continuous", base_precisions=("bfloat16",),
    qualification="Original talker Q/K/V/O and full acoustic frame; pretrained effect unmeasured.")


def frozen_loader_options(options):
    # The unmodified original loader validates its own frozen trunk/placement
    # selectors before loading the base. It creates no training game or adapter.
    return {**{k: options[k] for k in LOCAL_KEYS}, **original.DEFAULTS,
            "source_profile": original.SOURCE_PROFILE, "initialization_policy": original.INITIALIZATION_POLICY,
            "pg_version": "0.16.0", "pg_source_profile": "release-0.16.0",
            "penalty_input_domain": "continuous", "ema_decay": None}


def validate(options):
    allowed = LOCAL_KEYS | PARAMETERS.keys() | {"seed", "steps", "batch", "lr", "d_lr_mult", "prior_lr_mult",
                                              "cache_file", "cache_bytes", "cache_sha256", "base_precision"}
    if set(options) - allowed or any(options.get(k, v) != v for k, v in PARAMETERS.items()):
        raise ValueError("Options differ from the Sophon Anima V2 training profile")
    declared = frozen_loader_options(options)
    declared.update({k: options[k] for k in ("seed", "steps", "batch", "lr", "d_lr_mult", "prior_lr_mult",
                                             "cache_file", "cache_bytes", "cache_sha256") if k in options})
    original.validate_options(declared, training=True)


class FrozenEvents:
    def __init__(self, rows):
        self.rows = tuple(rows)
        self.response_shape = tuple(self.rows[0].target.shape)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]

    def identity(self):
        return dict(protocol=PROTOCOL, rows=self.rows)


def train(options, *, construction):
    if not isinstance(construction, NativeConstruction) or construction.config["options"] != options:
        raise ValueError("Use open_training for fresh or FULL construction")
    runtime = NativeRuntime(frozen_loader_options(options))
    try:
        devices = [0, 1] if runtime.pg_device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            seed_initialization_rng(options.get("seed", 7), devices)
            native = TalkerResponse(runtime)
            critic = PairedFormCritic(5120).to(runtime.pg_device)
        rows = PairedFieldRows(FrozenEvents(paired_rows(options, runtime)))
        rates_and_budget = {"steps": 128, "lr": .00075, "d_lr_mult": 12., "prior_lr_mult": 40., **options}
        resolved = NativeConstruction({**construction.config, "options": rates_and_budget}, construction.receipt)
        game = paired_native_game(native, native.slider, rows, critic, resolved, response_domain="continuous_vector")
        spec = INFERENCE.specification(native, model_identity=native.model_identity, protocol=PROTOCOL,
                                       configuration=dict(profile=geometry(), placement=options["placement"]))
        return Binding(game, runtime.close, inference=spec, before_update=lambda _: runtime.owner.check())
    except BaseException:
        runtime.close()
        raise


def validate_inference(options, spec):
    if set(options) != LOCAL_KEYS or spec.configuration != dict(profile=geometry(), placement=options["placement"]):
        raise ValueError("RAW requires its original native placement and Anima V2 architecture")
    original.validate_options(frozen_loader_options(options), training=False)


def inference(options, spec):
    runtime = NativeRuntime(frozen_loader_options(options))
    try:
        native = TalkerResponse(runtime)
        return InferenceBinding(native.network, native_identity(native, model_identity=native.model_identity,
                                protocol=PROTOCOL), runtime.close, response=native.frame, render=lambda **kw: generate(runtime, **kw))
    except BaseException:
        runtime.close()
        raise


TRAINING = ResponseBackend(BACKEND, CAPABILITIES, train, validate)
INFERENCE = InferenceBackend(BACKEND, Capabilities("routed_particle_gan", render=True,
    render_outputs=("audio",), operations=("render", "response")), inference, validate_inference,
    preflight=preflight_inference)


def open_training(config, *, admission, resume=None):
    with admitted(admission):
        return open_native_training(TRAINING, config, resume=resume)


@contextmanager
def open_inference(artifact, *, options, admission, **request):
    from particle_sliders.inference import open_inference as shared_open
    with admitted(admission), shared_open(artifact, options=options, backend=INFERENCE, **request) as session:
        yield session
