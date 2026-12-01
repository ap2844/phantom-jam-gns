import numpy as np
import pandas as pd
import pytest
from phantomjam.diagnose_ar1 import align_predictions, aggregation_audit, integrated_noise_variance, ranking_comparison
from phantomjam.replay import measured_prediction
from phantomjam.baseline4 import kalman_scalar
from phantomjam.kalman import kalman_nll


def test_alignment_uses_keys_even_when_saved_seed_rows_shuffled():
    ref = pd.DataFrame({'event_id':['a','b'],'pair_id':[2,3]})
    seed1 = ref.assign(D_hat=[1.,2.])
    seed2 = ref.assign(D_hat=[3.,4.]).iloc[::-1]
    stored = ref.assign(D_hat=[2.,3.],D_hat_seed_sd=[np.sqrt(2),np.sqrt(2)])
    report,mean,sd = aggregation_audit(ref,[seed1,seed2],stored)
    assert np.array_equal(mean,[2.,3.])
    assert report['stored_mean_matches']
    assert not report['all_seed_original_orders_match']
    wrong = ref.assign(D_hat=[2.5,2.5])
    report,_,_ = aggregation_audit(ref,[seed1,seed2],wrong)
    assert not report['stored_mean_matches']


def test_alignment_rejects_duplicate_missing_and_extra_keys():
    ref = pd.DataFrame({'event_id':['a','b'],'pair_id':[2,3]})
    for bad in (ref.iloc[:1],pd.concat([ref,ref.iloc[:1]]),ref.assign(event_id=['a','c'])):
        with pytest.raises(ValueError):
            align_predictions(ref,bad)


def test_ar1_stationary_and_innovation_conventions_known_answers():
    sigma = .7
    assert integrated_noise_variance(.9,sigma,1) == pytest.approx(.01*sigma*sigma)
    assert integrated_noise_variance(.9,sigma,1,initial='zero') == pytest.approx(0.)
    assert integrated_noise_variance(0.,sigma,10) == pytest.approx(.1*sigma*sigma)
    assert integrated_noise_variance(0.,sigma,10,initial='zero') == pytest.approx(.09*sigma*sigma)
    # Independent Monte Carlo verifies n-step integration and the fact xi0 is applied
    # before the first innovation, rather than adding innovation noise directly as sigma.
    rng = np.random.default_rng(71)
    rho,n = .8,5
    for initial in ('stationary','zero'):
        xi = rng.normal(size=100000)*sigma if initial == 'stationary' else np.zeros(100000)
        total = np.zeros_like(xi)
        for _ in range(n):
            total += .1*xi
            xi = rho*xi+sigma*np.sqrt(1-rho*rho)*rng.normal(size=len(xi))
        assert total.var() == pytest.approx(integrated_noise_variance(rho,sigma,n,initial=initial),rel=.015)


def test_speed_kalman_initial_covariance_and_timing_match_dense():
    speed = np.array([10.,10.01,10.02,10.015,10.])
    acceleration = np.array([.01,.02,-.03,-.02,0.])
    assert kalman_scalar(speed,acceleration,.99,.6) == pytest.approx(
        kalman_nll(speed,acceleration,.99,.6),rel=1e-11)


def test_average_dips_differs_from_dip_of_mean_trajectory():
    t = np.arange(101)*.1
    first,second = np.full(101,10.),np.full(101,10.)
    first[60],second[80] = 6.,6.
    ev = pd.Series({'t_fall':5.,'t_arr3':6.,'lead_depth':2.})
    d1 = measured_prediction(first,t,ev)[0]
    d2 = measured_prediction(second,t,ev)[0]
    dm = measured_prediction((first+second)/2,t,ev)[0]
    assert (d1+d2)/2 == 2.
    assert dm == 1.


def test_rank_audit_finds_inversions_despite_equal_mae():
    y = np.array([1.,1.1,1.2])
    deterministic = np.array([.9,1.,1.1])
    stochastic = np.array([1.2,1.1,1.])
    result = ranking_comparison(y,deterministic,stochastic)
    assert result['deterministic_correct_became_inverted'] == 3
    assert result['deterministic_discordant'] == 0
    assert result['stochastic_discordant'] == 3
