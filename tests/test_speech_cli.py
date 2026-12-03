from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from sophon_speech import cli


CASE = {'neutral': 'Hello', 'positive': '[laughter] Hello', 'language': 'en'}


@pytest.mark.parametrize('cases', [
    [], [CASE], [CASE, dict(CASE, extra=True)], [CASE, dict(CASE, language='unknown')],
    [CASE, dict(CASE, positive=CASE['neutral'])], [CASE, dict(CASE, neutral=' ')],
])
def test_invalid_cache_manifest_does_not_start_capture(monkeypatch, tmp_path, cases):
    from sophon_speech import native

    monkeypatch.setattr(native, 'NativeRuntime', lambda *_: pytest.fail('allocated native runtime'))
    with pytest.raises(ValueError):
        cli.cache({}, cases, tmp_path / 'cache', admission=None)
    assert not (tmp_path / 'cache').exists()


def test_training_uses_default_horizon_and_checks_resume_before_writing(monkeypatch, tmp_path):
    from sophon_speech import backend

    config = SimpleNamespace(options=dict(cache_file='cache.pt', cache_bytes=1, cache_sha256='a' * 64))
    game = SimpleNamespace(completed_steps=0, backend=SimpleNamespace(fresh_initialization={}))
    def train(*, stop_after, on_step):
        while game.completed_steps < stop_after:
            game.completed_steps += 1
            on_step({})
    session = SimpleNamespace(game=game, train=train, checkpoint=lambda path: path.write_bytes(b'full'),
                              export_inference=lambda path, **kwargs: path.write_bytes(b'raw'))
    @contextmanager
    def open_session(*_, **kwargs):
        yield session
    monkeypatch.setattr(backend, 'open_training', open_session)
    output = tmp_path / 'first'
    checkpointed = cli.train(config, output, admission=None, stop_after=1)
    assert checkpointed == dict(
        status='checkpointed', completed_steps=1, target_steps=128,
        automatic_continuation=False, effect_or_quality_qualified=False,
    )
    assert sorted(p.name for p in output.glob('COMMIT-*')) == ['COMMIT-000000.json', 'COMMIT-000001.json']
    with pytest.raises(ValueError, match='follow the restored step'):
        cli.train(config, tmp_path / 'resume', admission=None, resume={}, stop_after=1)
    assert not (tmp_path / 'resume').exists()
    config.options['steps'] = 2
    completed = cli.train(config, tmp_path / 'resume', admission=None, resume={}, stop_after=2)
    assert completed['status'] == 'completed'
    assert completed['completed_steps'] == completed['target_steps'] == 2
    assert not completed['effect_or_quality_qualified']
