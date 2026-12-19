"""Cell- and time-matched GoC voltage and spike statistics."""
import numpy as np
from protocol import DT


def compare(v,ref):
    assert v.shape==ref.shape and np.isfinite(v).all()
    stats={}
    for a,b in [(0,20),(0,28),(28,30),(30,90),(90,200),(0,200)]:
        if v.shape[1]<=b*40:continue
        d=v[:,a*40+1:b*40+1]-ref[:,a*40+1:b*40+1]
        stats[f'{a}_{b}']=dict(mae_mV=abs(d).mean(),max_mV=abs(d).max(),rmse_mV=np.sqrt((d*d).mean()))
    def events(x):
        return (x[:,:-1]<-20.)&(x[:,1:]>=-20.)
    x,y=events(v),events(ref)
    first=(np.argmax(x,axis=1)+1)*DT
    target=(np.argmax(y,axis=1)+1)*DT
    assert x.any(1).all() and y.any(1).all()
    return dict(windows=stats,model_events=x.sum(),reference_events=y.sum(),same_tick=(x&y).sum(),
                identical_counts=(x.sum(1)==y.sum(1)).sum(),first_exact=(first==target).sum(),
                first_mae_ms=abs(first-target).mean(),first_max_ms=abs(first-target).max(),
                first_self=first,first_author=target)
