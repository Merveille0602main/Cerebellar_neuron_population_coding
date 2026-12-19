"""Time scale diagnostics for the independent 4 Hz experiment.

Use a contiguous prefix of complete 500 ms intervals for monitoring. The
primary 4 s outcomes remain behind analyze.py's completed-session checks.
A silent cell always has rate zero. No pseudo-replication across time bins.
"""
from pathlib import Path
from argparse import ArgumentParser
import json
import numpy as np
from streams import read_rest_prefix,read_author,read_model,summary,write_result,rates
from protocol import MF,GOC,GRC,REST_BG,REST_END,SIM
HERE=Path(__file__).resolve().parent
REF=SIM/'runs/bsb_reference/events'


def describe(events,n):
    if n<1 or n>8:raise ValueError('Use one through eight half-second bins')
    end=REST_BG+500*n
    e=events.window(REST_BG,end)
    idx=((e.ms-REST_BG)//500).astype(int)
    cells=np.bincount(e.ix*n+idx,minlength=e.n*n).reshape(e.n,n)
    np.testing.assert_array_equal(cells.sum(1),e.counts())
    hz=cells*2.
    y=hz.mean(axis=1)
    windows=[]
    for i,values in enumerate(hz.T):
        windows.append(dict(**summary(values),start_ms=REST_BG+500*i,total=int(cells[:,i].sum()),
                            silent=int((values==0).sum())))
    average=dict(**summary(y),total=int(cells.sum()),silent=int((y==0).sum()))
    row=dict(window=windows,whole=average,mean_half_second_SD=float(hz.std(0).mean()))
    if n==8:
        # Orthogonal decomposition of the empirical cell x time-bin table.
        # Changes in group mean over time are kept separate from cell effects.
        cell_variance=float(y.var())
        time_variance=float(hz.mean(axis=0).var())
        residual=float(np.mean((hz-y[:,None]-hz.mean(axis=0)+hz.mean())**2))
        np.testing.assert_allclose(float(hz.var()),cell_variance+time_variance+residual,
                                   rtol=1.e-12,atol=1.e-12)
        early=hz[:,:4].mean(1)
        late=hz[:,4:].mean(1)
        corr=None
        if np.ptp(early)>0 and np.ptp(late)>0:corr=float(np.corrcoef(early,late)[0,1])
        row.update(first_second_half_correlation=corr,early2s=summary(early),late2s=summary(late),
                   active_both_halves=int(np.sum((early>0)&(late>0))),
                   active_only_one_half=int(np.sum((early>0)^(late>0))),
                   empirical_variance_Hz2={'cell_mean':cell_variance,'time_mean':time_variance,
                                          'residual':residual,'total':float(hz.var())})
    return row,cells


def analyze(events,n):
    out={}
    arrays={}
    verification=rates(events,REST_BG,REST_BG+500*n)
    for k in [MF,GRC,GOC]:
        out[k],arrays[k]=describe(events[k],n)
        for item in ['mean','SD','n','total','silent']:
            np.testing.assert_allclose(out[k]['whole'][item],verification[k][item],rtol=1.e-12,atol=1.e-12)
    return out,arrays


def run(arm,root=None,prefix=False):
    if arm not in ('control','no_gap'):raise ValueError(arm)
    filename='rest_windows_'+arm
    if root:
        path=root/arm
        d=json.loads((path/'summary.json').read_text())
        if d['arm']!=arm or d['sessions']['rest']['seed']!=318:raise ValueError('Unexpected input')
        session=d['sessions']['rest']
        k=(session['done_ms']-REST_BG)//500
        if k<1:raise ValueError('No complete 500 ms background interval')
        if not prefix and not session.get('complete'):raise ValueError('Full rest not ready')
        events=read_rest_prefix(path/'rest') if prefix else read_model(path/'rest',verify_trace=True)
        out=HERE/'results'/('interim/rest' if prefix else 'full-v2')
        meta=dict(hashes=d['hashes'],jobs=d.get('prior_jobs',[])+[d['job']],mf_hash=session['mf_hash'])
    else:
        suffix='' if arm=='control' else '_noGap'
        events,d=read_author(REF/('oscillations_4Hz'+suffix+'.npz'))
        if not d['whole_hash_verified']:raise ValueError('Missing original file verification')
        meta=dict(source=d['file'],source_md5=d['published_checksum'])
        k=8
        out=HERE/'results/archive'
    values,grid=analyze(events,k)
    result={'arm':arm,'interim':prefix,'time_ms':[REST_BG,REST_BG+500*k],'provenance':meta,
            'bin_ms':500,'by_population':values}
    out.mkdir(parents=True,exist_ok=True)
    if prefix:filename+='_'+str(k)
    write_result(out/(filename+'.json'),result)
    np.savez_compressed(out/(filename+'.npz'),**grid)
    for p in values:
        v=values[p]
        print(arm,p,k,round(v['whole']['mean'],5),round(v['whole']['SD'],5),
              v.get('first_second_half_correlation'),flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path)
    p.add_argument('--prefix',action='store_true')
    p.add_argument('--arm',choices=['control','no_gap'])
    a=p.parse_args()
    if a.prefix and not a.root:p.error('--prefix requires --root')
    for arm in ([a.arm] if a.arm else ['control','no_gap']):run(arm,a.root,a.prefix)
