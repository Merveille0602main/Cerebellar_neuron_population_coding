"""Read-only PF13 port diagnostics on the first experiment, using NumPy.

All candidates share the recorded PF13 voltage, direct feedthrough, reset,
training split and original ridge penalty unless explicitly marked OLS.
The challenge bank was seen in earlier project diagnostics. It is not a
new or blinded validation. No prediction is fed back to any cell.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
from itertools import combinations_with_replacement
import json
from pathlib import Path
import numpy as np
import pf_load_screen as pf

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/pf13_information'
LAGS=[1,2,4,8,16,32]
MODEL_SPECS=[('original',False,2,False),('unpenalized',False,2,True),
             ('cubic',False,3,False),('delays',True,2,False),('matched',False,2,False)]


def inputs(f,name):
    # Matched parameter count: replace only the 3 fastest exponentials by
    # raw delays of 1, 4 and 16 grid steps before the previous sample.
    return f[:,:,[0,7,9,11,4,5,6]] if name=='matched' else f


def features(v):
    base=pf.history(v)
    extra=np.zeros((*base.shape[:2],len(LAGS)))
    for j,lag in enumerate(LAGS):
        extra[lag:,:,j]=base[:-lag,:,0]
    return np.concatenate((base,extra),axis=2)


def design(features,delays,order):
    x=features if delays else features[:,:,:7]
    x=x.reshape(-1,x.shape[-1])
    z=pf.terms(x,True)
    if order==2:return z
    a,b,c=np.array(list(combinations_with_replacement(range(x.shape[1]),3))).T
    return np.concatenate((z,x[:,a]*x[:,b]*x[:,c]),axis=1)


def regress(x,y,ols):
    mean=x.mean(0)
    scale=x.std(0)
    z=(x-mean)/scale
    if ols:
        beta,_,rank,_=np.linalg.lstsq(z,y-y.mean(),rcond=None)
        if rank!=x.shape[1]:raise ValueError('Rank deficient')
    else:
        beta=np.linalg.solve(z.T@z/len(z)+pf.RIDGE*np.eye(z.shape[1]),
                             z.T@(y-y.mean())/len(z))
    w=beta/scale
    return (float(y.mean()-mean@w),w)


def predict(x,law,delays,order):
    out=np.empty(x.shape[:2])
    for j in range(0,x.shape[1],4):
        part=slice(j,j+4)
        out[:,part]=(law[0]+design(x[:,part],delays,order)@law[1]).reshape(out[:,part].shape)
    return out


def bank(key):
    cases,v,i=pf.load(key)
    assert pf.KEEPS[-1]==13
    v,i=[np.ascontiguousarray(a[:,:,-1]) for a in (v,i)]
    return cases,v,i,features(v)


def evaluate(key,cases,v,i,f,p,law,delays,order,name):
    f=inputs(f,name)
    y=p*np.diff(v,axis=0)+predict(f,law,delays,order)
    if key=='dev':
        prefix=inputs(features(v[:1601,:1]),name)
        yp=p*np.diff(v[:1601,:1],axis=0)+predict(prefix,law,delays,order)
        np.testing.assert_allclose(yp,y[:1600,:1],rtol=1.e-8,atol=1.e-8)
    mask,_=pf.mask_spikes(v)
    out={}
    for name,ix in pf.groups(key,cases).items():
        out[name]=pf.metrics(y[:,ix],i[1:,ix],mask[:,ix])
    out['per_case_rmse_pA']=dict(zip(cases,np.sqrt(((y-i[1:])**2).mean(axis=0)).tolist()))
    if key=='dev':
        t=np.arange(1,len(v))*pf.DT
        j=cases.index('step10')
        out['step10_window_bias_pA']={str((a,b)):float((y[:,j]-i[1:,j])[(t>a)&(t<=b)].mean())
                                      for a,b in [(10,29),(32,62),(68,98)]}
    return out


def main():
    frozen=json.loads((pf.OUT/'fits.json').read_text(encoding='utf8'))['port']['13']['quadratic']
    p=frozen['direct_nS']
    train=bank('dev')
    cases,v,i,f=train
    target=(i[1:]-p*np.diff(v,axis=0)).ravel()
    models={}
    report=dict(scope='Exploratory offline ablation. Fixed PF13 input from reset. No closed-loop claims.',
                dt_ms=pf.DT,direct_nS=p,taus_ms=pf.TAU.tolist(),ridge=pf.RIDGE,
                extra_lags_before_previous_sample=LAGS,early_lag_padding_mV=pf.V0,
                fit_cases=25,challenge_cases=60,models={},
                sources={path.name:pf.digest(path) for path in (Path(__file__),Path(pf.__file__),
                   pf.REF/'dev.npz',pf.REF/'challenge.npz',pf.OUT/'fits.json')})
    for name,delays,order,ols in MODEL_SPECS:
        x=design(inputs(f,name),delays,order)
        model=regress(x,target,ols)
        if name=='original':
            earlier=pf.evaluate(v,f[:,:,:7],frozen)
            np.testing.assert_allclose(earlier,p*np.diff(v,axis=0)+predict(f,model,False,2),atol=1.e-6,rtol=1.e-7)
        row=dict(parameters_including_bias=int(1+x.shape[1]),degree=order,extra_delays=delays,ols=ols)
        del x
        row['memory']='lags 1,4,16 plus slowest three exponentials' if name=='matched' else (
            'six exponentials plus six delays' if delays else 'six exponentials')
        row['dev']=evaluate('dev',*train,p,model,delays,order,name)
        report['models'][name]=row
        models[name]=model
    test=bank('challenge')
    for name,delays,order,ols in MODEL_SPECS:
        row=report['models'][name]
        row['challenge']=evaluate('challenge',*test,p,models[name],delays,order,name)
        base=report['models']['original']['challenge']['per_case_rmse_pA']
        row['improved_challenge_cases']=sum(x<base[k] for k,x in row['challenge']['per_case_rmse_pA'].items())
        print(name,row['parameters_including_bias'],row['dev']['all']['rmse_pA'],
              row['challenge']['all']['rmse_pA'],row['improved_challenge_cases'],
              row['challenge']['all']['event_window_rmse_pA'],row['challenge']['all']['max_abs_error_pA'],
              row['dev']['step10_window_bias_pA'],flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
