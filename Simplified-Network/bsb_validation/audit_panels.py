"""Distinguish Fig. 4c's published code from scientifically matched comparisons."""
from pathlib import Path
import numpy as np
from analyze import REF,REPORT,save
from streams import read_author,summary
from protocol import GOC
from rhythm import graph,coincidence,uniform_control
from sensory import goc_summary


def get(name):
    data,meta=read_author(REF/(name+'_go.npz'))
    config=next(iter(meta['config']['simulations'].values()))
    assert np.max(data[GOC].ms)<=float(config['duration'])+.025
    return data[GOC],config,meta


def coincidences():
    _,near,direct,_,_=graph()
    out,series={},{}
    for name,tag in [('golgi_spike_example','standard'),('results_gap_knockout','disabled'),('results_gapx2.5','increased')]:
        ev,cfg,meta=get(name)
        crop=[t[((t>5500)&(t<6000))|(t>6500)] for t in ev.tracks()]
        if cfg['duration']!=8000:raise ValueError('Check Figure 4c interval')
        out[tag]=dict(source=meta['file'],spikes=sum(map(len,crop)),
                      targets=cfg['devices']['mossy_fiber_sensory_burst']['targets'],
                      whole_file_verified=meta['whole_hash_verified'])
        for order,inds in [('by_cell_id',range(len(crop))),('lexical',sorted(range(len(crop)),key=str))]:
            t=[crop[i] for i in inds]
            stats,data=coincidence(t,near)
            sub=out[tag][order]={'all_neighbors':stats,'direct_only':coincidence(t,direct)[0]}
            k=tag+'_'+order
            series[k]=data['weighted']
            series['half_width_ms']=data['windows']
            sub['nonzero_lags']=int(np.sum(np.isfinite(data['weighted'])))
            if tag=='standard':
                # The KO series in goc_nsync.py uses the control tracks again
                # with the diagonal included. Record the error separately.
                den=stats['weighted_denominator']
                self_count=sum(map(len,t))
                curve=(data['weighted']*den+self_count)/(den+self_count)
                sub['control_including_self_code_KO']=float(curve[-1])
                series[k+'_script_KO']=curve
                uniform=uniform_control(t,2000,706)
                sub['uniform'],s=coincidence(uniform,near)
                series[k+'_uniform']=s['weighted']
            print(k,stats['ordered_pairs'],round(stats['weighted_fraction'],6),
                  round(stats['mean_fraction'],6),sub.get('control_including_self_code_KO'),flush=True)
    save(REPORT/'archive','sync_estimator_audit',out,series)


def peaks():
    out,series={},{}
    for name in ('golgi_spike_example','sensory_burst_gabazine','sensory_burst_gabazine_nogap'):
        ev,cfg,meta=get(name)
        peak,pause,count=goc_summary(ev)
        shortest=np.array([1000./np.diff(t).min() if len(t)>=2 else np.nan for t in ev.tracks()])
        sub=out[name]=dict(source=meta['file'],md5=meta['published_checksum'],
            verified_whole_file=meta['whole_hash_verified'],duration=cfg['duration'],
            target=cfg['devices']['mossy_fiber_sensory_burst'],
            peak40_Hz=summary(peak[np.isfinite(peak)]),count40=summary(count),max40=int(count.max()),
            postburst_ISI_ms=summary(pause[np.isfinite(pause)]),
            whole_recording_cell_peaks_Hz=summary(shortest[np.isfinite(shortest)]),
            max_over_file_Hz=float(np.nanmax(shortest)),
            connections={k:v for k,v in cfg.get('connection_models',{}).items() if 'golgi' in k or 'gap' in k})
        series[name+'_peaks']=peak
        series[name+'_counts']=count
        series[name+'_pause']=pause
        print(name,sub['peak40_Hz'],sub['max40'],sub['max_over_file_Hz'],flush=True)
    save(REPORT/'archive','goc_example_peaks',out,series)


if __name__=='__main__':
    coincidences()
    peaks()
