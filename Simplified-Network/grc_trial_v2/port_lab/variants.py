"""No extra PF sections. Fit anchored port laws for the old five boundaries.
CPU training input is the 25 development traces only, before any free-run
selection. No case names, stimulus or absolute time are features.
"""
import argparse
from pathlib import Path
import json
import numpy as np
from itertools import combinations_with_replacement
import pf_load_screen as pf

K=(0,3,6,9,13)
CASES=('quad','cubic','delay','cubic_charge','delay_charge','mixed_charge')
LAGS=np.array([1,2,4,8,16,32])
WINDOWS=((.5,4.),(5.,40.),(25.,200.))


def indices(method,dt):
    lag=np.rint(LAGS*.025/dt).astype(int)
    if method.startswith('cubic') or method=='quad':
        features=np.arange(7)
    elif method.startswith('delay'):
        features=np.arange(13)
    elif method.startswith('mixed'):
        features=np.r_[0,7,9,11,4,5,6]
    else:raise ValueError(method)
    deg=3 if method.startswith(('cubic','mixed')) else 2
    powers=[list(v)+[13]*(3-j) for j in range(1,deg+1)
            for v in combinations_with_replacement(features,j)]
    return lag,np.asarray(powers)


def history(v,dt):
    n,m=len(v)-1,v.shape[1]
    lag,_=indices('quad',dt)
    x=np.zeros((n,m,14))
    x[:,:,13]=1.
    x[:,:,0]=(v[:-1]+65.)/100.
    for j,h in enumerate(lag):
        x[h:,:,7+j]=x[:-h,:,0]
    decay=np.exp(-dt/pf.TAU)
    h=np.zeros((m,len(decay)))
    for j,z in enumerate(x[:,:,0]):
        h=decay*h+(1.-decay)*z[:,None]
        x[j,:,1:7]=h
    return x


def fit(x,r,method,dt):
    powers=indices(method,dt)[1]
    a,b,c=powers.T
    xx=x.reshape(-1,14)
    mat=(xx[:,a]*xx[:,b])*xx[:,c]
    y=r.ravel()
    mean=mat.mean(0)
    scale=mat.std(0)
    assert scale.min()>1e-13
    mat-=mean
    mat/=scale
    # Include intercept in all objective terms. No penalty on intercept.
    full=np.column_stack([mat,np.ones(len(y)),y])
    gram=full.T@full/len(y)
    if method.endswith('_charge'):
        for window,w in WINDOWS:
            width=round(window/dt)
            nwin=len(r)//width
            reduced=full[:nwin*width*r.shape[1]].reshape(nwin,width,r.shape[1],-1).mean(axis=1).reshape(-1,full.shape[1])
            gram+=w*(reduced.T@reduced)/len(reduced)
    reg=pf.RIDGE*np.eye(gram.shape[0]-1)
    reg[-1,-1]=0.
    theta=np.linalg.solve(gram[:-1,:-1]+reg,gram[:-1,-1])
    coef=theta[:-1]/scale
    bias=theta[-1]-coef@mean
    residual=(mat@theta[:-1]+theta[-1]-y).reshape(r.shape)
    return dict(coef=coef.tolist(),bias=float(bias),powers=powers.tolist(),
        train_rmse_pA=pf.rms(residual),train_max_charge_error_fC=float((abs(residual.sum(0))*dt).max()))


def run(args):
    dt=args.dt
    pf.DT=dt
    root=args.ports/f'dev_{dt}_ref'
    ref=np.load(str(root)+'.npy',mmap_mode='r')
    meta=json.loads(Path(str(root)+'.json').read_text())
    from hashlib import sha256
    assert sha256(ref).hexdigest()==meta['traces_sha256']
    assert ref.shape==(1+round(120/dt),25,62)
    assert meta['labels'][7:58]==['aa117']+[f'pf{10+k*20}' for k in range(50)]
    obj=dict(dt=dt,tau=pf.TAU.tolist(),lag=indices('quad',dt)[0].tolist(),windows=WINDOWS,
        train_sha256=meta['traces_sha256'],input_sha256=meta['input_sha256'],
        script_sha256=pf.digest(Path(__file__)),variants=[])
    for k in K:
        v=ref[:,:,7+k].copy()
        g=pf.geometry(k)[0]
        target=g*(v[1:]-ref[1:,:,8+k])
        x=history(v,dt)
        _,D=pf.passive(v[:1],k)
        r=target-D*np.diff(v,axis=0)
        for name in CASES:
            law=fit(x,r,name,dt)
            print(k,name,round(law['train_rmse_pA'],5),round(law['train_max_charge_error_fC'],3),flush=True)
            obj['variants'].append(dict(name=f'{name}_{k}',kind=name,keep=k,direct=D,**law))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(obj,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dt',type=float,default=.025)
    p.add_argument('--ports',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
