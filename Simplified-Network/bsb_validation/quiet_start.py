"""Paired voltage and spike comparisons *before* the first external input."""
from pathlib import Path
import argparse,json
import numpy as np
from protocol import SIM,MF,GRC,GOC,ids_for,REST_INIT
from streams import read_author,read_model,summary,write_result

OUT=Path(__file__).resolve().parent/'results/mechanism'
REF=SIM/'runs/bsb_reference/events'


def measure(root,group,save_to):
    arm=root.name
    e=read_model(root/'quiet')
    archive,meta=read_author(REF/(group+'.npz'))
    if not meta['whole_hash_verified']:raise ValueError('Incomplete archive')
    cfg=next(iter(meta['config']['simulations'].values()))
    if min(cfg['devices'][k]['parameters']['start'] for k in ('initial','initial_mf','background'))<REST_INIT:
        raise ValueError('Non-quiet archive')
    if ('gap_goc' in cfg['connection_models'])!=(arm=='control'):
        raise ValueError('Coupling mismatch')
    wave=np.load(REF/'waveforms'/(group+'_volt.npz'))
    result={'arm':arm,'archive':meta['file'],'start_ms':0,'stop_ms':REST_INIT,'sample_period_ms':1,
            'timestamps':'1 to 200 ms inclusive, resampled at the right endpoint',
            'job':json.loads((root/'summary.json').read_text())['job']}
    traces={}
    with np.load(root/'members.npz') as members:probes=members['probes']
    for pop,key in [(GOC,'go'),(GRC,'gr')]:
        ids=wave[pop+'_ids']
        all_ids=ids_for(pop)
        local=all_ids[probes] if pop==GRC else all_ids
        j=np.searchsorted(local,ids)
        np.testing.assert_array_equal(local[j],ids)
        series=[]
        for t in (0,100):
            with np.load(root/f'quiet/block_{t:05d}.npz') as z:
                if int(z['every'])!=40:raise ValueError('Resampling')
                series.append(z[key+'_mV'][:,j])
        sim=np.concatenate(series,axis=0)
        ref=wave[pop+'_quiet_mV']
        if sim.shape!=ref.shape or len(sim)!=200:raise ValueError('Length mismatch')
        refsp=archive[pop].window(0.,REST_INIT)
        brain=e[pop].window(0.,REST_INIT)
        x=refsp.first(0.)
        y=brain.first(0.)
        both=np.isfinite(x)&np.isfinite(y)
        metrics=dict(neurons=len(all_ids),trace_ids=ids,spikes_archive=len(refsp.ms),spikes_model=len(brain.ms),
            active_archive=int((refsp.counts()>0).sum()),active_model=int((brain.counts()>0).sum()),
            identical_counts=int((refsp.counts()==brain.counts()).sum()),
            first_spike_ms_archive=summary(x[np.isfinite(x)]),first_spike_ms_model=summary(y[np.isfinite(y)]),
            first_spike_abs_error_ms=summary(abs(x[both]-y[both])),
            first_spike_same_cell_within_1ms=int((abs(x[both]-y[both])<=1.).sum()),
            mae_mV=float(abs(sim-ref).mean()),rmse_mV=float(np.sqrt(((sim-ref)**2).mean())),
            signed_bias_mV=float((sim-ref).mean()),trace_windows={})
        for a,b in [(0,10),(10,25),(25,50),(50,100),(100,200)]:
            va,vb=ref[a:b],sim[a:b]
            metrics['trace_windows'][f'{a}_{b}']=dict(archive_mV=summary(va.ravel()),
                 model_mV=summary(vb.ravel()),mae_mV=float(abs(vb-va).mean()))
        result[pop]=metrics
        traces.update({key+'_archive':ref,key+'_model':sim,key+'_ids':ids,key+'_archive_first':x,key+'_model_first':y})
        print(arm,pop,'events',len(refsp.ms),len(brain.ms),'MAE mV',metrics['mae_mV'],'first ms',metrics['first_spike_abs_error_ms'])
    save_to.mkdir(parents=True,exist_ok=True)
    write_result(save_to/f'quiet_{arm}.json',result)
    np.savez_compressed(save_to/f'quiet_{arm}.npz',**traces)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,default=OUT)
    a=p.parse_args()
    measure(a.root,{'control':'oscillations_4Hz','no_gap':'oscillations_4Hz_noGap'}[a.root.name],a.out)
