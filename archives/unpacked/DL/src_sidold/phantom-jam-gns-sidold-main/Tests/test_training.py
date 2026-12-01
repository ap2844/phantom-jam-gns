"""Small independent checkpoint/resume and training-data-isolation checks."""
import json

import numpy as np
import pytest
import torch

import phantomjam.training as training


@pytest.fixture
def synthetic_training(monkeypatch):
    rng = np.random.default_rng(16)
    x = rng.normal(size=(192, 3)).astype(np.float32)
    x *= np.array([10., 2., 5.], np.float32)
    x += np.array([30., 0., 20.], np.float32)
    c = np.arange(len(x), dtype=np.int64) % 3
    y = (.03*x[:, 0] + .2*x[:, 1] - .05*x[:, 2]).astype(np.float32)
    data = {'train': {'x': x, 'y': y, 'c': c},
            'val': {'x': x[::-1].copy(), 'y': y[::-1].copy(), 'c': c[::-1].copy()},
            'events': None}
    cfg = dict(epochs=4, steps_cap=2, batch_size=64, hidden=8, lr=.01,
               weight_decay=0., patience=10, partial_alpha=.5, speed_sd_mps=3.77)
    monkeypatch.setattr(training, 'load_config', lambda *_: cfg.copy())
    # These tests isolate training; frozen real-data counts are checked separately.
    monkeypatch.setattr(training, 'validate_frozen_counts', lambda _: {'synthetic': True})
    return data


def last_checkpoint(path):
    return torch.load(path/'last.pt', map_location='cpu', weights_only=False)


def test_checkpoint_roundtrip_preserves_predictions_and_training_state(tmp_path, synthetic_training):
    model, path = training.train(data=synthetic_training, epochs=3,
                                 out_root=tmp_path, device='cpu')
    loaded, ck = training.load_model(path/'best.pt')
    x = torch.from_numpy(synthetic_training['train']['x'])
    c = torch.from_numpy(synthetic_training['train']['c'])
    torch.testing.assert_close(model(x, c), loaded(x, c), rtol=0., atol=0.)
    state = last_checkpoint(path)
    assert state['epoch'] == 2
    assert len(state['history']) == 3
    assert state['optimizer']['state']
    assert torch.isfinite(torch.tensor([r['train_mse'] for r in state['history']])).all()
    assert state['history'][-1]['clean_train_mse_sample'] < state['history'][0]['clean_train_mse_sample']
    assert json.loads((path/'manifest.json').read_text())['test_used_for_selection'] is False


def test_resume_matches_uninterrupted_optimizer_and_rng_trajectory(tmp_path, synthetic_training):
    _, full = training.train('corrected', 5., 2, data=synthetic_training, epochs=4,
                             out_root=tmp_path/'full', device='cpu')
    training.train('corrected', 5., 2, data=synthetic_training, epochs=2,
                   out_root=tmp_path/'resume', device='cpu')
    _, resumed = training.train('corrected', 5., 2, data=synthetic_training, epochs=4,
                                out_root=tmp_path/'resume', device='cpu')
    a, b = last_checkpoint(full), last_checkpoint(resumed)
    for name in a['model']:
        torch.testing.assert_close(a['model'][name], b['model'][name], rtol=0., atol=0.)
    torch.testing.assert_close(a['index_rng'], b['index_rng'], rtol=0., atol=0.)
    torch.testing.assert_close(a['noise_rng'], b['noise_rng'], rtol=0., atol=0.)
    assert [r['train_mse'] for r in a['history']] == [r['train_mse'] for r in b['history']]
    for key, av in a['optimizer']['state'].items():
        for field, value in av.items():
            torch.testing.assert_close(value, b['optimizer']['state'][key][field], rtol=0., atol=0.)


def test_controlled_budget_runs_through_patience_with_same_selection(tmp_path,synthetic_training,monkeypatch):
    cfg=training.load_config(None)
    cfg.update(lr=0.,patience=1)
    monkeypatch.setattr(training,'load_config',lambda *_:cfg.copy())
    _,early=training.train(data=synthetic_training,epochs=4,out_root=tmp_path/'early',device='cpu')
    _,fixed=training.train(data=synthetic_training,epochs=4,out_root=tmp_path/'fixed',device='cpu',fixed_budget=True)
    a,b=last_checkpoint(early),last_checkpoint(fixed)
    assert len(a['history'])==2 and len(b['history'])==4
    assert a['best']==b['best']
    manifest=json.loads((fixed/'manifest.json').read_text())
    assert manifest['fixed_budget'] and manifest['epochs_completed']==4
    assert manifest['steps_per_epoch']==2


def test_validation_values_cannot_change_training_normalisation(tmp_path, synthetic_training):
    data = synthetic_training
    data['val'] = {key: value.copy() for key, value in data['val'].items()}
    data['val']['x'] += 10_000.
    _, path = training.train(data=data, epochs=1, out_root=tmp_path, device='cpu')
    ck = last_checkpoint(path)
    np.testing.assert_allclose(ck['mean'], data['train']['x'].mean(0), rtol=1e-6)
    np.testing.assert_allclose(ck['scale'], data['train']['x'].std(0), rtol=1e-6)
