"""Monotone controller-conditioned drift in physical units; no stability penalty."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class PositiveLinear(nn.Module):
    def __init__(self, n_in, n_out, n_types):
        super().__init__()
        # Row sums near one, not softplus(0)*fan_in: avoids tanh saturation.
        w = torch.empty(n_out, n_in).uniform_(.5/n_in, 1.5/n_in)
        self.raw = nn.Parameter(torch.log(torch.expm1(w)))
        self.bias = nn.Parameter(torch.zeros(n_types, n_out))

    def forward(self, x, c):
        return F.linear(x, F.softplus(self.raw)) + self.bias[c]


class MonotonicDrift(nn.Module):
    def __init__(self, mean, scale, hidden=64, n_types=3):
        super().__init__()
        self.register_buffer('mean', torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer('scale', torch.as_tensor(scale, dtype=torch.float32).clamp_min(1e-5))
        self.register_buffer('sign', torch.tensor([1., 1., -1.]))
        self.layers = nn.ModuleList([PositiveLinear(3,hidden,n_types), PositiveLinear(hidden,hidden,n_types), PositiveLinear(hidden,1,n_types)])

    def forward(self, x, types):
        z = (x-self.mean)/self.scale*self.sign
        for layer in self.layers[:-1]:
            z = torch.tanh(layer(z,types))
        return self.layers[-1](z,types).squeeze(-1)


class CFMLP(nn.Module):
    """Independent baseline networks; release input convention [s,v,v-vlead]."""
    def __init__(self, mean, scale, hidden=64, n_types=3):
        super().__init__()
        self.register_buffer('mean', torch.as_tensor(mean,dtype=torch.float32))
        self.register_buffer('scale', torch.as_tensor(scale,dtype=torch.float32).clamp_min(1e-5))
        self.nets=nn.ModuleList([nn.Sequential(nn.Linear(3,hidden),nn.Tanh(),nn.Linear(hidden,hidden),nn.Tanh(),nn.Linear(hidden,1)) for _ in range(n_types)])

    def forward(self,x,types):
        z=(x-self.mean)/self.scale
        z=torch.stack([z[:,0],z[:,2],-z[:,1]],dim=1)
        out=torch.stack([net(z).squeeze(-1) for net in self.nets],dim=1)
        return out.gather(1,types[:,None]).squeeze(1)


def semi_implicit(s,v,vl_next,a,dt=.1):
    vn=torch.clamp(v+dt*a,min=0)
    return s+dt*(vl_next-vn),vn


def derivatives(model,x,types):
    with torch.enable_grad():
        x=x.detach().clone().requires_grad_(True)
        return torch.autograd.grad(model(x,types).sum(),x,create_graph=False)[0]


def margin(model,x,types):
    g=derivatives(model,x,types)
    fs,fdv,fv=g.unbind(-1)
    return .5*fv.square()-fdv*fv-fs


def corrupt_inputs(x,y,delta,alpha,dt=.1):
    vf,vl,pf,pl=delta.unbind(-1)
    return x+torch.stack([pl-pf,vl-vf,vf],dim=-1),y-alpha*vf/dt


def random_walk_noise(n,eta,device,generator=None,nvel=5):
    inc=torch.randn((n,2,nvel),device=device,generator=generator)*eta/math.sqrt(nvel)
    walk=inc.cumsum(-1)
    vel=walk[:,:,-1]; pos=.1*walk.sum(-1)
    return torch.stack([vel[:,0],vel[:,1],pos[:,0],pos[:,1]],dim=-1)
