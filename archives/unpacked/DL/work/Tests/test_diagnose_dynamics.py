import numpy as np
import pandas as pd
from phantomjam.diagnose_dynamics import symmetric_ratio,matched_comparisons,support_comparisons


def test_match_reports_degradation_instead_of_dropping_unmatched_models():
    rows=[]
    for mode,mse,rmse,fsr in [('plain',1.,1.,0.),('corrected',4.,1.1,.9)]:
        rows.append(dict(checkpoint='selected',seed=0,eta_percent=5,mode=mode,
          acc_min_val_mse=mse,speed_rmse=rmse,false_stability_rate=fsr,collision_rate=.2))
    result=matched_comparisons(pd.DataFrame(rows))
    assert len(result)==1 and not result.validation_match.iloc[0]
    assert result.fsr_difference.iloc[0]==.9
    assert not result.validation_and_trajectory_match.iloc[0]
    assert symmetric_ratio(0,1)==float('inf')


def test_common_support_does_not_manufacture_or_extrapolate_equilibria():
    runs=pd.DataFrame([dict(run='z',checkpoint='selected',seed=0,eta_percent=0,mode='zero'),
                       dict(run='c',checkpoint='selected',seed=0,eta_percent=5,mode='corrected')])
    rows=[]
    for run,speeds in [('z',[15,17]),('c',[17,19])]:
        for speed in speeds:
            rows.append(dict(run=run,checkpoint='selected',controller='ACC-min',speed=speed,
                             supported=True,fs=.2,fdv=.3,fv=-.1,margin=-.165,gap=20))
    comparison,global_support=support_comparisons(pd.DataFrame(rows),runs)
    acc=comparison[comparison.controller=='ACC-min']
    assert set(acc.n_common_bins)=={1} and all(x==[17] for x in acc.common_speeds)
    assert set(acc.n_own_bins)=={2}
    assert global_support[0]['common_speeds']==[17]
