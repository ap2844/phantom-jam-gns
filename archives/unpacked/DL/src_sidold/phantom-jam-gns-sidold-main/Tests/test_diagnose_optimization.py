"""Known-answer checks for read-only diagnostic instrumentation."""
import numpy as np
import pytest
import torch
from phantomjam.models import MonotonicDrift
from phantomjam.diagnose_optimization import (
    activation_summary,distribution,recreate_initial_model,state_sha256,
)


def test_seeded_reconstruction_matches_training_constructor_and_preserves_rng():
    torch.manual_seed(43)
    original=MonotonicDrift([30.,0.,20.],[15.,2.,5.],hidden=8)
    ck={'mean':np.array([30.,0.,20.]),'scale':np.array([15.,2.,5.]),
        'hidden':8,'architecture':'monotonic','manifest':{'seed':43}}
    torch.manual_seed(188)
    rng=torch.get_rng_state().clone()
    rebuilt=recreate_initial_model(ck)
    assert state_sha256(original)==state_sha256(rebuilt)
    torch.testing.assert_close(torch.get_rng_state(),rng,rtol=0,atol=0)
    ck['manifest']['seed']=44
    assert state_sha256(original)!=state_sha256(recreate_initial_model(ck))


def test_saturation_summary_has_known_threshold_fractions():
    metrics=activation_summary(np.array([0.,np.arctanh(.96),np.arctanh(-.995)]))
    assert metrics['fraction_abs_activation_gt_0_95']==pytest.approx(2/3)
    assert metrics['fraction_abs_activation_gt_0_99']==pytest.approx(1/3)
    assert metrics['mean_tanh_derivative']==pytest.approx((1+(1-.96**2)+(1-.995**2))/3)


def test_variance_is_population_variance_and_nonfinite_count_is_explicit():
    metrics=distribution([0.,2.,np.nan,np.inf])
    assert metrics['n']==4 and metrics['n_finite']==2
    assert metrics['mean']==1 and metrics['variance']==1
    assert metrics['median']==1
