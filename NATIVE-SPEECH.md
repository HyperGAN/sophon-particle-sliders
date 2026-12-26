# Native Sophon speech: owner-supplied Python API

## Fresh joint2 speech fits

The default fresh speech formulation is `particle-joint2-r16-v1`, the current leaderboard winner, on Particle Sliders core 0.18.1. Each of the 64-layer talker's Q, K, V and O projections keeps its own rank-16 down, router and zero-initialized up (alpha 8). All branches share one width-384 mixing net and one 256×4 bank. The width-128 joint2 critic treats a matched first-KF event as one position with all 5120 native acoustic features. It reads the [candidate, target, neutral] triplet in one spectrally normalized encoder and scores `0.5 * (J(c, t, n) − J(t, c, n))`, so the target itself scores exactly zero. The stock ParticleGAN 0.18.1 Unified v20 game applies common noise at sigma 0.15 and exports RAW weights.

Use the existing cache command and keep the complete output directory. Each row includes the journal record for the neutral trunk inputs, per-layer prior keys and values, attention mask and native action state. Training runs the adapted neutral trunk from that exact event and scores the original full acoustic frame against its cached positive and neutral. The thinker and its frozen prefix remain on the original path. Production loading and synthesis use the existing owned two-GPU placement and original E2/HiFT decoder.

Set the session backend to `sophon_speech_joint2`, or use `sophon_speech` in the public train command and omit historical profile selectors. Keep the existing local roots, placement and cache FileRecord. The optional explicit formulation is `particle-joint2-r16-v1`. Archived `anima-2b-v2` (cycle28) RAWs render through their own `sophon_speech_anima_v2` backend, whose files stay byte-identical because archived artifacts bind their hashes. A FULL binds the source of every module its backend, network and critic reach, so an archived FULL resumes with the product revision that wrote it; the public train command picks `sophon_speech_anima_v2` from the FULL. An explicit `formulation="anima-2b-v2"` still trains cycle28. For example, with the original runner's `owner` and existing matched `cache_record`:

```python
from particle_sliders.lifecycle import SessionConfig
from sophon_speech.cli import train

config = SessionConfig("sophon_speech_joint2", "expressive-voice-v2",
    **local_options, cache_file=cache_record["path"], cache_bytes=cache_record["bytes"],
    cache_sha256=cache_record["sha256"], steps=448, seed=1, batch=2,
    lr=.00075, d_lr_mult=12., prior_lr_mult=40.)
train(config, fresh_output, admission=owner, stop_after=448)
```

Fresh joint2 fits run Export v2 at the final step using the frozen first-KF
training pairs. Only the final RAW can receive an up-projection correction.
Its `.export-v2.json` file records the selection and exact RAW digest.
Preserve each `COMMIT-*.json` beside its FULL when resuming. The FULL,
initialization and intermediate snapshots retain their training weights.

The CPU fixture reproduced the trained 5120-coordinate frame bit-for-bit after RAW reload and the next update after FULL restore. A separate check using the pinned upstream talker and two BF16 Qwen3 blocks measured nonzero gradients on all eight Q/K/V/O projections. Studio deployment and a pretrained speech comparison are pending. [Native CPU receipts](docs/anima-v2-speech-native-cpu.json). Those receipts predate the joint2 port and record the cycle28 formulation.

The same public render command reads the RAW backend identity. For archived reg-head FULL/RAW and older thinker cohorts, retain their original training environment or install [the previous release and its pins](https://github.com/HyperGAN/sophon-particle-sliders/tree/cd19f3c8a3d1ba13830471f1699e8336eb23d093). The instructions below document that reg-head release.

The `sophon_speech` backend produces original Sophon speech through its full
64-layer BF16 base, frozen tag adapter and original E2/HiFT decoder. It trains
the added reg branch, critic and 128×4 bank on full 5120-coordinate native acoustic
responses using the stock Unified v20 recipe in ParticleGAN 0.18.1. All model-weight EMA is disabled.
The older tagged-text backends and their checkpoints remain separate. See the
[speech attribution and historical notice scope](NOTICE-SPEECH.md).

This interface needs an execution owner supplied by your runner. The library
does not acquire devices, reserve memory, download models or create admission.
The `sophon-speech-slider` console entry deliberately refuses without an owner;
your runner can call `sophon_speech.cli.main(argv, admission=owner)`. A receipt
string, configuration flag or generic training command is insufficient.

## Dependencies and original assets

Install the package's `native-speech` extra in your owned environment. This
captured profile additionally checks exact core API bytes from
[`9e3a89867cf98109c0cc8e8ef7800449697bfdd9`](https://github.com/HyperGAN/particle-sliders/tree/9e3a89867cf98109c0cc8e8ef7800449697bfdd9),
not just a compatible version label. Its locks are
[current_core.json](src/sophon_speech/current_core.json),
[upstream.json](src/sophon_speech/upstream.json) and
[model_files.json](src/sophon_speech/model_files.json).

Stage the original source at
[`67fe6cfc02616cec5a5a883b063bdefd7b31fc2b`](https://github.com/adventists-ai/sophon-realtime/tree/67fe6cfc02616cec5a5a883b063bdefd7b31fc2b)
and the original model at
[`c6e664d8ddca6522ef905fa170d9ca6cfa5dd568`](https://huggingface.co/AdventistsAI/Sophon-Realtime-v1/tree/c6e664d8ddca6522ef905fa170d9ca6cfa5dd568).
Provide the source, base/tag and speech roots through `source_dir`,
`base_model_dir` and `speech_model_dir`. The lock lists 35 original files; the
library validates their whole sizes/hashes. No weights are bundled here.

The runtime requires Torch 2.13.0, Transformers 4.57.6, Torchaudio 2.11.1,
x-transformers 2.31.7, einops 0.8.1, safetensors 0.8.0 and NumPy 2.2.6. It also
records the installed SciPy, librosa and soundfile versions. RAW identity includes
the actual runtime metadata, so an environment satisfying the extra is not by
itself proof that an existing artifact is compatible. Preserve its exact runtime
and locks; there is no implicit source or checkpoint migration.

## Supply a real owner

Your runner supplies an `OwnedTwoGPUAdmission` from
[placement.py](src/sophon_speech/placement.py), backed by its actual ownership
receipt and live check. Its plan must equal `PLAN`, and visible devices must be
the explicitly owned physical 0/1 pair (`CUDA_VISIBLE_DEVICES=0,1`). The live check
must enforce that runner's caps, memory floors and lifetime. The default plan
uses 32 original trunk layers on each GPU, PG/heads on GPU1 and decoder on GPU0.
It makes no automatic placement or fit promise.
The runner must authorize framework imports and establish ownership before it
imports `backend`/`native` or enters a cache, train or render call. The library
owner is a live ownership hook, not a replacement for that runner lifecycle.

These functions accept that already-created owner; none manufactures one:

```python
from sophon_speech.cli import cache, train, render

def capture_missing_cache(owner, native_options, declared_cases, new_cache_dir):
    return cache(native_options, declared_cases, new_cache_dir, admission=owner)

def train_missing_updates(owner, config, new_output_dir, *, full=None, stop_after=2):
    return train(config, new_output_dir, admission=owner,
                 resume=full, stop_after=stop_after)

def render_raw(owner, raw, local_options, new_output_dir, *, text, seed=7):
    return render(raw, local_options, new_output_dir, text=text,
                  language="en", seed=seed, strength=1.0, admission=owner)
```

`local_options` contains only the three local roots, `device="cuda:1"` and
`placement=PLAN`. RAW supplies the immutable architecture/source/init profile.
Strength 0 is OFF and strength 1 is ON; the captured public factory supports only
the closed interval [0,1]. An exploratory strength 2 consumer is a separate
execution profile and is not supplied by this interface.

## Cache once, then fresh or exact FULL restore

The cache builder accepts cases with exactly `neutral`, `positive`, `language`.
Use original supported EV conditioning while keeping identical cleaned speech
text. It captures neutral/positive full 5120 acoustic targets at a naturally
matched first-KF event and persists each returned teacher call. It refuses a
forced event or mismatched text/history. Training requires at least two genuine
matched rows. Reuse a completed cache; an incomplete or unknown call is not
permission to execute it again.

Build a `SessionConfig` with backend `sophon_speech`, your explicit cohort and
these option members in addition to the local roots/placement and actual saved
cache FileRecord (`cache_file`, `cache_bytes`, `cache_sha256`):

```json
{
  "source_profile": "sophon-original-speech-reg5120-engine-v1",
  "initialization_policy": "sophon-speech-fresh-Kaiming-QR-zeroUP-bankR2std01-v1",
  "pg_version": "0.18.1",
  "pg_source_profile": "release-0.18.1",
  "penalty_input_domain": "continuous",
  "ema_decay": null,
  "rank": 8,
  "particles": 128,
  "particle_dim": 4,
  "response_width": 5120,
  "base_precision": "bfloat16",
  "steps": 128,
  "batch": 2,
  "seed": 7,
  "lr": 0.012,
  "d_lr_mult": 1.5,
  "prior_lr_mult": 2.5
}
```

Use `sophon_speech.backend.open_training(config, admission=owner, resume=full)`
or the `train` wrapper above. That wrapper declares fresh/restore intent before
allocation and optimizer construction; direct generic backend dispatch lacks
this required construction context. Fresh mode scopes only the owned Parameters,
uses the declared host laws/QR/R2 bank std 0.1 and preserves zero-UP/frozen weights.
It saves an initialization receipt. A genuine FULL restore validates that receipt
and restores game, optimizers, bank, cursors and RNG without initializing or
calling teachers. Head-only cached training retains all 5120 coordinates and the
official critic penalty; it does not load the full trunk just to replay teachers.

The train wrapper durably saves FULL/RAW/COMMIT for its starting state and every
new update. Keep the frozen `steps=128` horizon when stopping at 32 or restoring
later. `stop_after` sets the stopping budget. Once the training session closes,
the returned `status` is `checkpointed` below the recorded `target_steps` and
`completed` at the horizon. Acoustic qualification requires its own measurements.
Use RAW for inference.
FULL resume requires its exact configuration, including saved paths/cache;
relocating the package does not migrate those configuration paths. Never rerun
completed updates, searches, cache rows or initializers to recreate an example.

The literal rate tuple above is the **provisional exploratory** measured G0.012
choice, not an ordinary default. D=`lr*d_lr_mult` is 0.018000000000000002 and the
bank rate=`lr*prior_lr_mult` is 0.03. The completed matched RAW32 one-case laughter
comparison scored G0.012 gain +0.25 versus G0.001 gain 0.0; the latter used the
literal tuple 0.001/18.0/30.0 with the same actual D/bank. Trait qualification is
false and catastrophic eligibility unknown. Later 128 updates/strength changes
are separate budgets, not another LR comparison. Retain ties, zeros and original
observations; there is no global optimum, released weight or automatic promotion.

## Explicit mixed-device RAW inference

The separately packaged `sophon_speech_execution.mixed_execution` companion
retains the captured factory files and strict RAW identity. It places original
layers 0–19 on GPU0, 20–43 on CPU and 44–63 on GPU1, all BF16; PG/heads/embedding/norm
remain GPU1 and E2/HiFT remains GPU0. It records the actual placement separately
from the captured 32/32 declaration. Use CPU BF16 autocast during native sampling;
there is no bitwise CUDA equivalence or fit claim.

```python
def render_mixed(owner, raw, local_options, new_output_dir, *, text, seed=7):
    owner.check()  # Runner has already authorized imports and acquired ownership.
    from sophon_speech import backend, native
    from sophon_speech_execution import mixed_execution as mixed
    request = dict(text=text, language="en")
    # The callback is active only during original factory construction/RAW load.
    with mixed.construction(native) as construction:
        inference = backend.open_inference(
            raw, options=local_options, admission=owner, operation="render",
            output_type="audio",
            native_request=dict(request, durable_directory=str(new_output_dir)))
    with inference:
        placement = mixed.describe(inference, construction, owner.check)
        with mixed.cpu_sampling() as autocast:
            result = inference.render(
                **request, seed=seed, strength=1.0, output_type="audio",
                durable_directory=str(new_output_dir))
    # Persist result, placement and restored autocast with your runner's receipts.
    return result, placement, autocast
```

`new_output_dir` must be unused. Generation preserves complete original native
frames and decoder inputs before native decoding, then saves its native 24k PCM16
WAV and JSON receipt. Native EOS may legitimately contain zero samples; that is
recorded as an empty native result, not described as playable speech. The library
does not normalize waveforms, substitute ASR/hidden vectors, rerate outputs or
issue a categorical guard/semantic qualification. Your runner owns durable
completion accounting and cleanup; an unknown render claim must not auto-retry.

## Scheduled acoustic strength

For an open RAW speech inference session, call `sophon_speech.scheduled_audio.render`
with `frame_gains` and the original native render arguments. Gains apply in
acoustic-frame order. The last gain repeats through native EOS. Each
`strength * gain` must be within `[0, 1]`.

```python
from sophon_speech.scheduled_audio import render

receipt = render(session, text=text, seed=7, strength=0.5,
                 frame_gains=[1.5] * 8 + [0.5], durable_directory=destination)
```

The original renderer saves the native audio and a separate
`scheduled-strength.json` records the applied strengths. The new scope passed
a CPU acoustic-event fixture. A matched native speech comparison is pending.

### Activation-dependent acoustic strength

Call `sophon_speech.scheduled_audio.render_adaptive` with a
`GatePlan` for `SPEECH_SIGNAL` and the usual render arguments. Use the same
verified shared core wheel and calibration fields as the tagged-text path,
with a direction fitted on the native 5120-wide acoustic input. The native
talker chooses a KF frame first. The gate then reads its live input to
`reg` before the saved RAW edit and decides the strength for that frame.
Read events, the stop event and waveform decoding add no gate decisions.
The decoder and native EOS path are the same as for fixed gains. [Gate plan and shared equations](CURRENT.md#activation-dependent-tagged-text).

```python
from sophon_particle_sliders.activation_gate import GatePlan, SPEECH_SIGNAL
from sophon_speech.scheduled_audio import render_adaptive

plan = GatePlan(
    core_wheel=steering_wheel,
    signal=SPEECH_SIGNAL,
    method="cfp",
    parameter=calibrated_threshold,
    direction=fitted_kf_direction,
    calibration_sha256=calibration_record_sha256,
)
receipt = render_adaptive(session, text=text, seed=seed, strength=calibrated_strength,
                          gate_plan=plan, durable_directory=destination)
```

`scheduled-strength.json` records each frame's decision, effective strength
and realized firing rate. Replay with the fixed renderer using gains of 0 or 1
from the trace. Capture paired native KF inputs for the intended trait and
use separate active calibration cases before evaluating on fresh utterances.

### FP32 dose-matched acoustic controls

Use the combined receipt returned by the scheduled renderer. Both the adaptive
schedule and the fixed control must finish with nonempty native KF frames and
clean EOS. Supply a wheel built from the shared
[core PR #338](https://github.com/HyperGAN/particle-sliders/pull/338) or
[PR #339](https://github.com/HyperGAN/particle-sliders/pull/339), which contain the
same verified strength scheduler. This wheel is read separately from the
steering wheel and the installed native core.

```python
from sophon_speech.acoustic_dose import propose_constant_control, verify_constant_control
from sophon_speech.scheduled_audio import render

proposal = propose_constant_control(adaptive_receipt, core_wheel=dose_wheel)
fixed_receipt = render(session, text=text, seed=seed, strength=proposal.constant_strength,
                       frame_gains=[1.0], durable_directory=control_destination)
result = verify_constant_control(adaptive_receipt, fixed_receipt,
                                 proposal=proposal, core_wheel=dose_wheel)
```

The proposal initially assumes the adaptive KF frame count. The comparison
uses the fixed control's actual EOS frame count. If it changes,
`result.clock_changed` requires re-evaluating the control with
`result.actual_clock_proposal` before calling it matched. Each receipt has one
FP32 coefficient per KF frame. The result exposes both coefficient sequences
and the exact signed dose difference (fixed minus adaptive) as a `Fraction`.
`result.matched` requires an exact zero residual. `result.qualified_nearest`
accepts the nearest applied coefficient on the proposal’s clock and
can have a rounding residual. If the constant clock is too short to deliver
the adaptive dose even at strength 1, the proposal flags `saturated` and the
comparison cannot qualify. The evaluator verifies paired request, seed, RAW
checkpoint and observer integrity separately from the coefficient and clock
checks. Native tensor rounding and finished speech effect require their own
measurements.

The Keys23 RAW8 nominal study compared strengths 0.5 and 1 against the same
strict OFF recording. All three clips reached native EOS at 24 kHz and passed
speech integrity. Laughter intensity changed by −0.00002652 at strength 0.5
and −0.00006508 at strength 1. Both strengths missed nominal qualification.
Calibration and held-out timing gain for this profile remain unmeasured.
[Measured native endpoints](docs/keys23-raw8-laughter-nominal.json).

## Merge trained sliders

Install the shared `particle-slider-merging` package and this product. From an
environment that supplies the core CLI, create a one-file adapter with signed
source strengths.

```sh
particle-slider merge --model sophon-v1 --slider voice-a.pt 1 --slider voice-b.pt -0.5 --out blend.safetensors
```

For a pinned core with the original CLI, `python -m particle_slider_merging.task`
takes the same flags after `merge`. The speech render entry accepts the resulting
file as its RAW argument and uses the original runtime admission and placement.
All sources must use the same native backend, model, source versions and graph.
Every branch sees the same acoustic activation and uses its original particle
bank and router. The render strength scales the complete sum, including its signs.
The file contains the source weights and can be used without the original files.
