"""Independent known-answer checks for the registered baseline implementations."""
import numpy as np
import pytest
import torch
from phantomjam.baseline3_idm import rollout_sse, IDM
from phantomjam.baseline4 import kalman_scalar
from phantomjam.baseline5 import predict, full_validation, sample_segments, rollout_losses
from phantomjam.models import CFMLP
from phantomjam.kalman import kalman_nll


def test_idm_equilibrium_trajectory_has_zero_rmse():
    p = np.array([30.,1.5,2.,1.,1.5])
    v = 10.
    gap = (p[2]+v*p[1])/np.sqrt(1-(v/p[0])**4)
    vl = np.full((2,101),v)
    xl = np.tile(np.arange(101)*.1*v,(2,1))
    assert rollout_sse(p,vl,xl,vl.copy(),np.full(2,gap),np.array([101,101])) < 1e-9
    model = IDM({t:{'parameters':p} for t in ('human','ACC-min','ACC-max')})
    a = model(torch.tensor([[gap,0.,v]],dtype=torch.float32),torch.tensor([0]))
    assert abs(float(a[0])) < 1e-6


@pytest.mark.parametrize('rho,sigma',[(.1,.05),(.8,.3),(.999,.9)])
def test_scalar_kalman_matches_dense_independent_reference(rho,sigma):
    rng = np.random.default_rng(83)
    v = 20+np.cumsum(rng.normal(0,.02,80))
    a = rng.normal(0,.1,len(v))
    assert kalman_scalar(v,a,rho,sigma) == pytest.approx(kalman_nll(v,a,rho,sigma),rel=1e-10,abs=1e-10)


def test_per_type_normalization_fold_preserves_all_physical_predictions():
    torch.manual_seed(83)
    m = CFMLP(np.zeros(3),np.ones(3))
    mean,scale = torch.tensor([30.,.4,15.]),torch.tensor([10.,2.,5.])
    x = torch.randn(20,3)*scale+mean
    expected = predict(m.nets[0],x,mean,scale).detach()
    with torch.no_grad():
        w = m.nets[0][0].weight.clone()
        lm = mean[[0,2,1]]*torch.tensor([1.,1.,-1.])
        ls = scale[[0,2,1]]
        m.nets[0][0].weight.copy_(w/ls)
        m.nets[0][0].bias.sub_(w@(lm/ls))
    actual = m(x,torch.zeros(len(x),dtype=torch.long))
    assert torch.allclose(expected,actual,atol=1e-6)


def test_full_validation_known_constant_speed_and_variable_chunk_lengths():
    net = torch.nn.Sequential(torch.nn.Linear(3,1))
    net[0].weight.data.zero_()
    net[0].bias.data.zero_()
    t = np.arange(100)*.1
    b = np.stack([t*0+10,t*10,t*0+10,t*0+20],axis=1).astype('float32')
    g,v = full_validation(net,[b,b[:90]],torch.zeros(3),torch.ones(3),'cpu')
    assert g < 1e-4 and v < 1e-4


def test_rollout_masks_truncated_futures_and_samples_rows_proportionally():
    rng = np.random.default_rng(28)
    b1 = np.column_stack((np.full(100,10.),np.arange(100),np.full(100,10.),np.full(100,20.))).astype('float32')
    b2 = np.column_stack((np.full(200,10.),np.arange(200),np.full(200,10.),np.full(200,30.))).astype('float32')
    seg,mask = sample_segments([b1,b2],10000,rng,'cpu')
    second = (seg[:,0,3] == 30).float().mean()
    assert abs(float(second)-2/3) < .02
    assert (~mask).any() and mask[:,0].all()
    net = torch.nn.Sequential(torch.nn.Linear(3,1))
    net[0].weight.data.zero_()
    net[0].bias.data.zero_()
    loss,_,_ = rollout_losses(net,(seg[:32],mask[:32]),torch.zeros(3),torch.ones(3))
    assert float(loss) < 1e-8
