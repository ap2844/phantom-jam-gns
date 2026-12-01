"""Independent Gaussian known-answer checks for the conditional two-observation filter."""
import numpy as np
import pandas as pd
import pytest
import torch
from phantomjam.joint_residual import joint_nll, dense_joint_nll, fit_joint_residual


def stacked_gaussian_nll(gap,speed,acceleration,dl,rho,sigma,gap_sd=.02,speed_sd=.02,dt=.1):
    """Construct the entire unfiltered observation Gaussian, independent of any Kalman update."""
    a = np.array([[1.,-dt,-dt*dt],[0.,1.,dt],[0.,0.,rho]])
    h = np.eye(3)[:2]
    r = np.diag([gap_sd**2,speed_sd**2])
    q = np.diag([0.,0.,sigma**2*(1-rho*rho)])
    state = np.array([gap[0],speed[0],0.])
    p = np.diag([gap_sd**2,speed_sd**2,sigma**2])
    state_to_old_obs = np.zeros((3,0))
    covariance = np.zeros((0,0))
    means = []
    for k in range(1,len(speed)):
        state = a@state+np.array([dl[k-1]-dt*dt*acceleration[k-1],dt*acceleration[k-1],0.])
        p = a@p@a.T+q
        state_to_old_obs = a@state_to_old_obs
        cross = h@state_to_old_obs
        covariance = np.block([[covariance,cross.T],[cross,h@p@h.T+r]])
        means.extend(h@state)
        state_to_old_obs = np.concatenate((state_to_old_obs,p@h.T),axis=1)
    observed = np.column_stack((gap[1:],speed[1:])).reshape(-1)
    error = observed-np.asarray(means)
    sign,logdet = np.linalg.slogdet(covariance)
    assert sign > 0
    return .5*(len(error)*np.log(2*np.pi)+logdet+error@np.linalg.solve(covariance,error))


def example(n=12):
    rng = np.random.default_rng(940)
    speed = 19+np.cumsum(rng.normal(0,.05,n))
    dl = np.full(n-1,1.9)
    gap = 24+np.r_[0.,np.cumsum(dl-.1*speed[1:])]+rng.normal(0,.02,n)
    acceleration = rng.normal(0,.3,n)
    return gap,speed,acceleration,dl


@pytest.mark.parametrize('rho,sigma',[(0.,.01),(.8,.3),(.999,.9),(-.5,.1)])
def test_joint_filter_matches_dense_and_full_gaussian(rho,sigma):
    data = example()
    expected = stacked_gaussian_nll(*data,rho,sigma)
    assert joint_nll(*data,rho,sigma) == pytest.approx(expected,rel=1e-9,abs=1e-8)
    assert dense_joint_nll(*data,rho,sigma) == pytest.approx(expected,rel=1e-9,abs=1e-8)


def test_gap_observation_changes_likelihood_independently_of_speed():
    s,v,a,dl = example()
    base = joint_nll(s,v,a,dl,.95,.4)
    changed = s.copy()
    changed[6] += .2
    assert joint_nll(changed,v,a,dl,.95,.4) != pytest.approx(base)
    assert joint_nll(changed,v,a,dl,.95,.4,gap_sd=.2) != pytest.approx(
        joint_nll(changed,v,a,dl,.95,.4,gap_sd=.02))


def test_semiimplicit_leader_forcing_constant_motion_zero_innovations():
    n = 8
    s,v = np.full(n,20.),np.full(n,10.)
    a,dl = np.zeros(n),np.ones(n-1)
    # All observations exactly follow the specified mean. Entire-Gaussian normalization
    # checks the initial P=diag(Rgap,Rspeed,sigma²) and AR process-noise timing.
    assert joint_nll(s,v,a,dl,.9,.2) == pytest.approx(
        stacked_gaussian_nll(s,v,a,dl,.9,.2),abs=1e-8)
    wrong_dl = np.full(n-1,.99)
    assert joint_nll(s,v,a,wrong_dl,.9,.2) > joint_nll(s,v,a,dl,.9,.2)


@pytest.mark.parametrize('rho,sigma',[(1.,.2),(-1.,.2),(.9,0.),(.9,-.2)])
def test_invalid_ar1_parameters_rejected(rho,sigma):
    with pytest.raises(ValueError):
        joint_nll(*example(),rho,sigma)


def test_missing_observation_and_wrong_forcing_lengths_rejected():
    s,v,a,dl = example()
    with pytest.raises(ValueError):
        joint_nll(s,v,a,dl[:-1],.9,.2)
    s[4] = np.nan
    with pytest.raises(ValueError):
        joint_nll(s,v,a,dl,.9,.2)


def test_fit_refuses_validation_rows_before_optimization(tmp_path):
    class ZeroDrift(torch.nn.Module):
        def forward(self,x,c):
            return torch.zeros(len(x))
    frame = pd.DataFrame({'split':['train','val']})
    with pytest.raises(ValueError,match='non-training'):
        fit_joint_residual({'train':{'frame':frame}},ZeroDrift(),tmp_path/'bad.json')
    assert not (tmp_path/'bad.json').exists()
