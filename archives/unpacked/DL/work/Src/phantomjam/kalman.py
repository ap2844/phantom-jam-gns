"""Conditional speed-observation likelihood, stationary residual sigma convention.

State [v,xi], v'=v+dt*(a+xi), xi'=rho*xi+epsilon.
Innovation SD = sigma*sqrt(1-rho**2). a is evaluated at recorded states.
This conditional residual fit is NOT a joint drift/gap likelihood.
"""
import numpy as np
from scipy.optimize import minimize


def kalman_nll(speed, acceleration, rho, sigma, obs_sd=.02, dt=.1):
    if not (-1 < rho < 1) or sigma <= 0 or obs_sd <= 0:
        raise ValueError('Require |rho|<1, sigma>0 and observation SD>0')
    speed=np.asarray(speed,dtype=float); acceleration=np.asarray(acceleration,dtype=float)
    state=np.array([speed[0],0.])
    cov=np.diag([obs_sd**2,sigma**2])
    A=np.array([[1.,dt],[0.,rho]])
    Q=np.diag([0.,sigma**2*(1-rho*rho)])
    nll=0.
    for t in range(1,len(speed)):
        state=A@state+np.array([dt*acceleration[t-1],0.])
        cov=A@cov@A.T+Q
        error=speed[t]-state[0]; var=cov[0,0]+obs_sd**2
        nll+=.5*(np.log(2*np.pi*var)+error**2/var)
        gain=cov[:,0]/var
        state=state+gain*error
        cov=cov-np.outer(gain,cov[0,:])
        cov=.5*(cov+cov.T)
    return float(nll)


def fit_residual(chunks):
    def loss(z):
        return sum(kalman_nll(v,a,z[0],np.exp(z[1])) for v,a in chunks)
    result=minimize(loss,[.97,np.log(.3)],bounds=[(.0,.9999),(-8.,3.)],method='L-BFGS-B')
    return {'rho':float(result.x[0]),'sigma_stationary':float(np.exp(result.x[1])),
            'sigma_innovation':float(np.exp(result.x[1])*np.sqrt(1-result.x[0]**2)),
            'nll':float(result.fun),'converged':bool(result.success),
            'interpretation':'conditional speed likelihood; includes model mismatch and measurement effects'}
