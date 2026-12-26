"""Root-owned native speech cache/train/render entry; no implicit CUDA admission."""
from pathlib import Path
import argparse,json

from particle_sliders.paired_profiles import ARCHIVED, FRESH, resume_backend

# Paired speech backends by formulation: fresh fits train the joint2 winner;
# archived anima-2b-v2 (cycle28) FULLs resume on their own byte-identical backend.
PAIRED = {FRESH: "sophon_speech_joint2", ARCHIVED: "sophon_speech_anima_v2"}


def paired_backend(name):
    if name == "sophon_speech_joint2":
        from sophon_speech_v2 import joint2_backend as module
    else:
        from sophon_speech_v2 import backend as module
    return module


def train(config,output,*,admission,resume=None,stop_after=2):
    if getattr(config, "backend", None) == "sophon_speech" and (
        config.options.get("formulation") in PAIRED or "source_profile" not in config.options
    ):
        from particle_sliders.lifecycle import SessionConfig
        # A FULL resumes on the backend it was written with.
        config = SessionConfig(resume_backend(PAIRED, config.options, resume), config.cohort, **config.options)
    if getattr(config, "backend", None) in PAIRED.values():
        open_training = paired_backend(config.backend).open_training
    else:
        from .backend import open_training
    from .cache import record,file_record
    from sophon_particle_sliders.delivery import export, export_policy
    policy = export_policy(resume) if getattr(config, "backend", None) == PAIRED[FRESH] else None
    horizon = config.options.get('steps', 128)
    if type(stop_after) is not int or not 0 < stop_after <= horizon:
        raise ValueError('explicit new stop within frozen horizon required')
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    with open_training(config,resume=resume,admission=admission)as session:
        if session.game.completed_steps >= stop_after:
            raise ValueError('stop must follow the restored step')
        output.mkdir(parents=True, exist_ok=False)

        def group(_, row):
            # All variants of the same clean text share one validation fold.
            ids = row.row.native_state.get("ids")
            return tuple(ids) if ids is not None else row.row.input_file["sha256"]

        def commit():
            completed = session.game.completed_steps
            full = output / f'FULL-{completed:06d}.pt'
            raw = output / f'RAW-{completed:06d}.pt'
            session.checkpoint(full)
            checkpoint = file_record(full)
            delivery = export(session, raw, policy=policy, full=checkpoint, target=horizon, groups=group)
            if policy:
                delivery["export_policy"] = policy
            record(output / f'COMMIT-{completed:06d}.json', dict(
                schema='Sophon-speech-native-exact-state-commit-v1', completed_steps=completed,
                FULL=checkpoint, RAW=file_record(raw), raw_selection='raw', ema_decay=None,
                cache=dict(path=config.options['cache_file'], bytes=config.options['cache_bytes'],
                           sha256=config.options['cache_sha256']),
                initialization=session.game.backend.fresh_initialization, **delivery,
            ))
        # Includes authentic initialized FULL0/RAW0 and all core RNG/optimizer0
        # before update1; resume saves its restored starting state without init.
        commit()
        session.train(stop_after=stop_after,on_step=lambda metrics:commit())
        completed = session.game.completed_steps
    return dict(
        status='completed' if completed == horizon else 'checkpointed',
        completed_steps=completed,
        target_steps=horizon,
        automatic_continuation=False,
        effect_or_quality_qualified=False,
    )

def cache(options,cases,output,*,admission):
    from .native import NativeRuntime
    from .cache import build_cache
    from .placement import admitted
    cases = list(cases)
    if len(cases) < 2:
        raise ValueError('at least two matched native speech cases required')
    for case in cases:
        if not isinstance(case, dict) or set(case) != {'neutral', 'positive', 'language'}:
            raise ValueError('literal matched native speech case fields required')
        if (case['language'] not in ('en', 'zh', 'ja') or
                any(not isinstance(case[key], str) or not case[key].strip() for key in ('neutral', 'positive')) or
                case['neutral'] == case['positive']):
            raise ValueError('distinct neutral and positive speech with supported language required')
    if options.get("formulation") in PAIRED or "source_profile" not in options:
        from sophon_speech_v2.backend import frozen_loader_options
        options = frozen_loader_options(options)
    with admitted(admission):
        runtime=NativeRuntime(options)
        try:return build_cache(runtime,cases,output)
        finally:runtime.close()

def render(artifact,options,output,*,text,language='en',seed=7,strength=1.,admission):
    from .backend import open_inference
    request = dict(options=options, operation='render', output_type='audio',
                   native_request=dict(text=text,language=language,durable_directory=str(output)))
    if Path(artifact).suffix == ".safetensors":
        from sophon_merge import merge
        from .placement import admitted
        with admitted(admission):
            opened = merge.open_inference(artifact, **request)
    else:
        from particle_sliders.inference import read_inference
        packet = read_inference(artifact)
        if packet["specification"]["backend"] in PAIRED.values():
            open_inference = paired_backend(packet["specification"]["backend"]).open_inference
        opened = open_inference(packet, admission=admission, **request)
    with opened as session:
        if session.selection!='raw':raise ValueError('RAW inference only')
        return session.render(text=text,language=language,strength=strength,seed=seed,output_type='audio',durable_directory=str(output))

def main(argv=None,*,admission=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('cache','train','render'));p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--cases',type=Path);p.add_argument('--resume',type=Path);p.add_argument('--raw',type=Path);p.add_argument('--stop-after',type=int,default=2);p.add_argument('--text');p.add_argument('--language',default='en');p.add_argument('--seed',type=int,default=7);p.add_argument('--strength',type=float,default=1.);a=p.parse_args(argv)
    if admission is None:p.error('Root execution owner must call main(argv, admission=actual_owned_twoGPU_admission); a receipt string alone is not live authority')
    value=json.loads(a.config.read_text());options=value['options']if set(value)=={'backend','cohort','options'}else value
    if a.mode=='cache':
        if a.cases is None:p.error('literal native cases file required')
        result=cache(options,json.loads(a.cases.read_text()),a.output,admission=admission)
    elif a.mode=='train':
        from particle_sliders.lifecycle import SessionConfig
        result=train(SessionConfig.from_dict(value),a.output,admission=admission,resume=a.resume,stop_after=a.stop_after)
    else:
        if a.raw is None or a.text is None:p.error('actual RAW artifact and literal text required')
        local={k:options[k]for k in ('source_dir','base_model_dir','speech_model_dir','device','placement')}
        result=render(a.raw,local,a.output,text=a.text,language=a.language,seed=a.seed,strength=a.strength,admission=admission)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
