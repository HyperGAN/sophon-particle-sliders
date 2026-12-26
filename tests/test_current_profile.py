"""New profile only; authored for a future admitted current-core CPU run."""
from copy import deepcopy
import json
import math
import sys
import pytest
import torch
from conftest import options, native, rows
from particle_sliders.export_v2 import EXPORT_V2, verify_receipt
from particle_sliders.lifecycle import SessionConfig, read_packet
from particle_sliders.inference import open_inference
from test_lifecycle import equal
from sophon_particle_sliders import current_backend as current
from sophon_particle_sliders import current_cli
from sophon_particle_sliders.current_contract import (
    INITIALIZATION_POLICY, SOURCE_PROFILE, rate_overrides, validate_installed_core)


def current_options(tmp_path):
    (tmp_path/'base').mkdir(exist_ok=True)
    (tmp_path/'base/config.json').write_text('{"text_config":{"hidden_size":32}}')
    (tmp_path/'rows.jsonl').write_text('matched fixture rows')
    return dict(options(tmp_path), source_profile=SOURCE_PROFILE,
        initialization_policy=INITIALIZATION_POLICY, pg_version='0.18.1',
        pg_source_profile='release-0.18.1', penalty_input_domain='continuous')


def test_actual_current_core_source_identity():
    validate_installed_core()


def test_exact_common_literals_and_refusals():
    literal = dict(lr=.012, d_lr_mult=1.5000000000000002, prior_lr_mult=2.4999999999999996)
    assert rate_overrides(literal) == literal and rate_overrides({}) == {}
    for value in (True, False, 0, -.1, math.nan, math.inf, '0.012'):
        for key in literal:
            with pytest.raises(ValueError):rate_overrides({key: value})


def test_new_fresh_full_resume_raw_and_initializer_boundary(tmp_path, monkeypatch):
    opts = current_options(tmp_path)
    opts.update(lr=.012, d_lr_mult=.5, prior_lr_mult=.75)
    config = SessionConfig('sophon_scoped', 'new-synthetic-fresh-v1', **opts)
    monkeypatch.setattr(current, 'load_native', native)
    monkeypatch.setattr(current, 'read_rows', lambda *a, **kw: rows())
    with current.open_training(config) as full:
        n=full.game.backend
        assert full.game.signature['penalty_input_domain']=='continuous'
        assert full.game.recipe.critic_formulation == 'unified_v20'
        assert full.game.recipe.optimizer_family == 'unified_v20_equil'
        assert full.game.recipe.ema_decay == 0.0
        assert all(torch.count_nonzero(p.lora_up.weight)==0 and torch.count_nonzero(p.lora_down.weight)>0 for p in n.slider.projections)
        assert all(not p.requires_grad and p.grad is None for p in n.model.parameters())
        receipt=deepcopy(n.fresh_initialization)
        assert receipt['completed_steps']==0 and receipt['restored_from']is None
        assert receipt['components']['adapter.bank']['parameters']['particles']['host_declaration']['std']==.1
        assert [group['lr']for group in full.game.opt_g.param_groups]==[opts['lr'],opts['lr']*opts['prior_lr_mult']]
        assert all(group['lr']==.006 for group in full.game.opt_d.param_groups)
        full.train();expected=full.checkpoint()
        assert full.ema.values is None
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps(config.as_dict()))
    split = tmp_path / 'split'
    args = ['sophon-slider', 'train', '--config', str(config_path)]
    monkeypatch.setattr(sys, 'argv', args + ['--out', str(split), '--stop-after', '2'])
    current_cli.main()
    stopped = json.loads((split / 'run.json').read_text())
    assert stopped['status'] == 'checkpointed'
    assert (stopped['completed_steps'], stopped['target_steps']) == (2, 4)
    assert stopped['export_policy'] == EXPORT_V2 and 'export_v2' not in stopped
    assert not (split / 'adapter-v2.pt.export-v2.json').exists()

    import sophon_particle_sliders.fresh_initialization as initialization
    monkeypatch.setattr(initialization,'initialize_fresh_components',lambda *a,**kw: pytest.fail('fresh initializer during restore/inference'))
    resumed = tmp_path / 'resumed'
    monkeypatch.setattr(sys, 'argv', args + [
        '--out', str(resumed), '--resume', str(split / 'training.pt'),
    ])
    current_cli.main()
    finished = json.loads((resumed / 'run.json').read_text())
    assert finished['status'] == 'completed'
    assert finished['completed_steps'] == finished['target_steps'] == 4
    equal(expected, read_packet(resumed / 'training.pt'))
    artifact = resumed / 'adapter-v2.pt'
    proof = verify_receipt(artifact)
    assert proof == finished['export_v2'] and proof['policy'] == EXPORT_V2
    assert proof['training_sha256'] == finished['FULL']['sha256']
    assert proof['report']['num_sites'] == 2
    monkeypatch.setattr(current,'read_rows',lambda *a,**kw: pytest.fail('inference read teacher rows'))
    with open_inference(artifact,backend=current.INFERENCE,options=dict(model_dir=str(tmp_path),source_dir=str(tmp_path),device='cpu'),operation='response') as session:
        assert session.selection=='raw'
    assert not torch.cuda.is_initialized()


def test_missing_intent_and_legacy_packet_refuse_before_allocation(tmp_path,monkeypatch):
    config=SessionConfig('sophon_scoped','new-fresh',**current_options(tmp_path))
    monkeypatch.setattr(current,'load_native',lambda *a:pytest.fail('native allocation before intent refusal'))
    with pytest.raises(ValueError,match='intent'):current.TRAINING.open(config)
    bad=deepcopy(config.as_dict());bad['options']['recipe_overrides']={'lr':.01}
    with pytest.raises(ValueError,match='literal'):current.open_training(SessionConfig.from_dict(bad))
