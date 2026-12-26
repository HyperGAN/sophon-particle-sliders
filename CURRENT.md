# Scoped initialization and tagged native text

Install this checkout in a fresh environment. It pins Particle Sliders core
0.18.1 at `0fcc428add5f94378cf57e7170c682d20b814b50` and ParticleGAN 0.18.1.
The `sophon_scoped` backend keeps the official Sophon source, frozen unmerged
tag, full thinker coordinates and continuous penalty inputs. Its packaged
`current_core.json` checks source hashes before model loading. That lock
retains the original training API revision and hashes for checkpoint replay.

The `sophon_scoped` trainer applies Export v2 only at the requested final
step. It tests a correction to the up projections on matched training rows
after saving `training.pt`. Keep `run.json` alongside the checkpoint when
resuming. The delivered `adapter-v2.pt.export-v2.json` records the file
digest and whether the correction was accepted or the original weights
were retained (`identity`).

For ParticleGAN 0.11.1 checkpoints, install the [original Sophon source and pins](https://github.com/HyperGAN/sophon-particle-sliders/tree/9d505a4d36d8d644a7f8c37c4416a9d73d1cd2eb). [November 9 CPU evidence](https://github.com/HyperGAN/sophon-particle-sliders/blob/9c6ca508c8fb66cac9fc07263e87199d4a98e844/evidence/current-pg095-cpu-qualification-20261109.md)
records the earlier source and dependency versions.

## Pinned environment and CPU checks

Use a new Python 3.11 or later environment. The CPU checks use Torch 2.13.0,
ParticleGAN 0.18.1 with the stock Unified v20 recipe, NumPy 2.2.6,
Transformers 4.57.6, PEFT 0.20.0 and Accelerate 1.15.0. A version number alone is insufficient for the shared core: install its
exact commit above. From this product checkout, the following uses the actual
declared public dependencies and tested API versions:

```sh
python -m pip install 'setuptools==84.2.1'
python -m pip install \
  'particle-sliders-core @ git+https://github.com/HyperGAN/particle-sliders.git@0fcc428add5f94378cf57e7170c682d20b814b50#subdirectory=packages/particle-sliders-core' \
  'torch==2.13.0' 'particlegan==0.18.1' 'numpy==2.2.6' \
  'transformers==4.57.6' 'peft==0.20.0' 'accelerate==1.15.0' \
  'librosa==0.11.0' 'soundfile==0.14.0' 'soxr==1.1.0' 'audioread==3.1.0' \
  'safetensors==0.8.0' 'tokenizers==0.22.2' 'pytest==8.4.2' '.[native,test]'
git clone https://github.com/adventists-ai/sophon-realtime sophon-source
git -C sophon-source checkout 67fe6cfc02616cec5a5a883b063bdefd7b31fc2b
```

The previous cohort's exact versions are recorded in the [portable evidence JSON](https://github.com/HyperGAN/sophon-particle-sliders/blob/9c6ca508c8fb66cac9fc07263e87199d4a98e844/evidence/current-pg095-cpu-qualification-20261109.json).
The following tiny random model checks need no pretrained weights:

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  SOPHON_SOURCE="$PWD/sophon-source" SOPHON_NATIVE_LOADER=1 \
  python -m pytest -q \
  tests/test_current_profile.py tests/test_current_native_text.py \
  tests/test_native_small.py::test_official_audio_merge_hidden_equivalence_and_native_gradients \
  tests/test_native_small.py::test_official_processor_chunk_counts \
  tests/test_native_loader.py
```

The real base/tag loader tests create their own tiny random files. The 32B base
and tag weights for real use must be staged separately in the original offline
layout (`base/` and `adapters/tag/`); this package never downloads them.

## Fresh training and exact resume

Use `examples/current-config.json`, choose a new cohort and local paths. Optional
literal `lr`, `d_lr_mult`, `prior_lr_mult` go to the actual shared recipe overrides:
G=`lr`, D=`lr*d_lr_mult`, bank=`lr*prior_lr_mult`. Values must be finite positive
non-Boolean numbers. Omitted values keep shared defaults; no Sophon LR optimum
is claimed. Nested `recipe_overrides` is refused in this new public profile.
For future LR selection, use one equal-case mean of intended-effect intensity
ON minus matched OFF in finished text, retaining negatives, zeros and all ties.
Teacher/student SSE is diagnostic only; generic beauty, preservation drift and
training loss do not rank candidates. Reuse completed work rather than adding
confirmation runs. The CPU receipt supplies no effect scores or LR winner.

Fresh initialization is explicit through source/policy fields. The product scopes
only newly added adapter/router/MLP and critic leaves. Official deterministic
orthogonal initialization retains their declared Kaiming/default-Linear RMS,
preserves all constructor zeros (including zero-up) and frozen base/audio/tag,
and applies R2Normal(mean0,std0.1) to the already-present four-coordinate bank.
The existing default bank is128×4; no new bank is inserted. Down remains nonzero,
so zero-up remains a trainable neutral adapter. This is a declared new cohort,
not numerical equivalence to historical random initialization. Named seeds and
actual PG/helper/product identities, method/gain/distributions and before/after
hashes are recorded in the shared initialization receipt.

`open_training(config,resume=...)` authenticates the new packet/config/receipt and
supplies fresh-versus-restore intent **before** model/critic optimizers. A fresh
call initializes once before constructing the game. Resume only validates and
restores its original receipt/state; inference constructs shape then loads RAW,
without fresh initialization. The marker and supplied intent cannot discover an
arbitrary external load hidden by a caller. Direct generic training without this
intent is refused; use this product dispatcher rather than assuming a universal
initialization CLI flag:

```sh
sophon-slider train --config current-config.json --out first --stop-after 2 --selection raw
sophon-slider train --config current-config.json --resume first/training.pt --out resumed --selection raw
```

The shared core owns actual updates, both optimizers, bank, all RNG and exact
FULL resume. All fresh configs use `ema_decay:null`; weight EMA and non-RAW
selection are refused. Changing options/cohort/source requires new work, not
retagging old packets. The original declared total horizon is retained on resume.
The CLI writes `run.json` after closing the training session. Its `status` is
`checkpointed` below the recorded `target_steps` and `completed` at the horizon.

## Finished text from a RAW artifact

The new inference factory supports numerical response and finished **text**.
It calls the actual pinned `DuplexJevForConditionalGeneration.generate`; official
prefill merges native audio and the frozen tag stays active while the routed
slider spans generation. It does not use an ASR transcript, hidden-state decoder
approximation or waveform generator. Greedy `do_sample=False` and
`use_model_defaults=False` are direct kwargs. `use_cache=False` retains native
audio on every full-prefix call: the official67fe wrapper expects a prefill flag
that Transformers4.57.6 does not supply for the cached path. The official Source
is unchanged; no text-only fallback is permitted. Seed/RNG and slider scales are
scoped. Sound tags and native EOS tokens are preserved in decoded text. A legal
EOS or length-bound truncation is not classified as catastrophic here.

For an open `sophon_scoped` or `sophon_explicit_twogpu` RAW session, call
`sophon_particle_sliders.scheduled_text.render(session, step_gains=gains, ...)`
with the native render arguments. Supply a gain for each possible output token.
The first gain covers the packed prompt. Every later position keeps its gain
when the thinker recomputes the prefix. Each call keeps the original audio
conditioning and the frozen tag adapter active. The finished-text sidecar
records the strengths applied through native EOS. The pretrained effect
comparison is pending.

```python
from particle_sliders.inference import open_inference
runtime = {"model_dir": "/models/Sophon-Realtime-v1", "source_dir": "/src/sophon-realtime", "device": "cpu"}
messages = [
    {"role":"system", "content":"Answer naturally. When it fits, you may use sound tags for laughter, coughs and emphasis."},
    {"role":"user", "content":"<audio>"},
]
with open_inference("resumed/adapter-v2.pt", options=runtime,
                    operation="render", output_type="text") as session:
    result = session.render(messages=messages, audios=["/data/question.wav"],
                            max_new_tokens=64, strength=0.5, seed=7)
    result.save("finished.txt")
```

For the common CLI, put the runtime dictionary above in `runtime.json`. Put
`output_type:"text"`, `messages`, `audios`, `max_tokens` and `max_new_tokens` in
`text-request.json`; strength and seed are CLI arguments:

```sh
particle-slider infer --artifact resumed/adapter-v2.pt --runtime runtime.json \
  --mode render --native text-request.json --strength 0.5 --seed 7 --out finished.txt
```

`.save()` writes text plus a `.native.json` token/generation receipt; the common
CLI adds its normal artifact receipt. Output paths must be fresh. This API path
is implemented and CPU-tested with tiny random official models, not a published
pretrained sample or a trained Sophon LR recommendation.

CPU-only admission guards remain. Full32B/two-GPU placement and execution need
separate explicit ownership, measured fit and qualification; no auto device map
or removed CPU guard is supplied here. The nine-check receipt covers actual
source pins; literal rates/refusals; fresh/full4 versus split2+resume2 on the
synthetic contract host; zero-up/down/frozen ownership and RAW; no initializer
on restore/inference; intent refusal before allocation; official tiny native
gradients/processor/generation; and local-random tag loading in both precisions.
The old 14-check cohort is retained separately and is not relabelled as this run.

Primary generation source: [official pinned thinker](https://github.com/adventists-ai/sophon-realtime/blob/67fe6cfc02616cec5a5a883b063bdefd7b31fc2b/finetune/sophon_swift/modeling_duplexjev.py).

### Activation-dependent tagged text

Use `sophon_particle_sliders.scheduled_text.render_adaptive` with a
`GatePlan` from `sophon_particle_sliders.activation_gate`. Select
`TAGGED_TEXT_SIGNAL`. The gate reads the last position of the layer-0
decoder input after the native audio merge and before any routed projection.
It decides once for each output prediction, starting at the final prompt
position. Earlier prompt positions stay at zero RAW strength. Full-prefix
calls replay the decision for each old position and retain the frozen tag
adapter. Returned text and its sidecar still include native EOS.

Pass the `particle_sliders_core` wheel built at the shared steering revision
as `core_wheel`. The helper checks the exact steering module bytes and
leaves the installed checkpoint owner in place. For CFP or CLABS, provide a
unit `direction` fitted on this signal, the measured CFP threshold or CLABS
bias as `parameter`, and the `calibration_sha256` of the source record.
Pass the CLABS statistics and controller parameters as a `clabs` dictionary,
plus an explicit gate `seed`. The matched random control uses the calibrated
rate and an explicit seed. These methods allocate edits from the saved RAW
adapter at the requested `strength`. [Shared equations and calibration](https://github.com/HyperGAN/particle-sliders/blob/b1f780decc516808cfd3019d5e5b674457161f86/docs/strength-schedules.md#activation-dependent-steering) · [Shared source PR](https://github.com/HyperGAN/particle-sliders/pull/269).

```python
from sophon_particle_sliders.activation_gate import GatePlan, TAGGED_TEXT_SIGNAL
from sophon_particle_sliders.scheduled_text import render_adaptive

plan = GatePlan(
    core_wheel=steering_wheel,
    signal=TAGGED_TEXT_SIGNAL,
    method="cfp",
    parameter=calibrated_threshold,
    direction=fitted_direction,
    calibration_sha256=calibration_record_sha256,
)
result = render_adaptive(session, gate_plan=plan, strength=calibrated_strength,
                         messages=messages, audios=audio_paths)
```

The sidecar records the direction, controller inputs, decisions and realized
firing rate. Reproduce those positions with fixed `render`, `context_gain=0`
and gains of 0 or 1 from the trace. Supply one gain per possible output token.
Product-specific fitting, calibration and held-out tagged-text effect remain
unmeasured. Set `SOPHON_STEERING_WHEEL` to the same verified wheel alongside
`SOPHON_SOURCE` to exercise the adaptive native CPU fixture.
