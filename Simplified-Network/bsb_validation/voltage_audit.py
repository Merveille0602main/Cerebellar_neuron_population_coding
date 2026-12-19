"""Verify the detection threshold and collect matched quiet-start voltage traces."""
from pathlib import Path
import argparse,hashlib
import h5py
import numpy as np
from protocol import SIM,MF,GRC,GOC,DT,STEPS,ids_for,anatomy,INIT_IDS
from streams import read_author,write_result,summary
from author_data import data_for

HERE=Path(__file__).resolve().parent
REF=SIM/'runs/bsb_reference/events'
THRESHOLDS=(-20,-10,0,10)
START,END=5000,6200


def align(trace,times,params):
    t=np.rint(times/DT).astype(int)
    if np.any((t<=0)|(t>=len(trace))):raise ValueError('Out of range')
    if len(t):
        params['time_grid_max_error_ms']=max(params['time_grid_max_error_ms'],float(np.max(abs(t*DT-times))))
        lower=np.max(trace[t-1])
        upper=np.min(trace[t])
        params['largest_pre_crossing_mV']=max(params['largest_pre_crossing_mV'],float(lower))
        params['smallest_post_crossing_mV']=min(params['smallest_post_crossing_mV'],float(upper))
    params['spikes']+=len(t)
    for h in THRESHOLDS:
        hits=np.flatnonzero((trace[:-1]<h)&(trace[1:]>=h))+1
        common=len(np.intersect1d(hits,t,assume_unique=True))
        metrics=params['on_grid'][h]
        metrics['n']+=len(hits)
        metrics['coincident']+=common
        metrics['cells_exact']+=int(np.array_equal(hits,t))


def one(file,records):
    ev,meta=read_author(records/(file.stem+'.npz'))
    if not meta['whole_hash_verified']:raise ValueError('Need complete HDF5')
    with file.open('rb') as fp:
        if 'md5:'+hashlib.file_digest(fp,'md5').hexdigest()!=meta['published_checksum']:
            raise ValueError('Corrupted input')
    cfg=next(iter(meta['config']['simulations'].values()))
    dev=cfg['devices']['granule_recorder']
    if dev['section_types']!=['soma'] or cfg['resolution']!=DT:
        raise ValueError('Unexpected recorder')
    nsteps=int(cfg['duration']*STEPS)+1
    report={'file':file.name,'checksum':meta['published_checksum'],'dt_ms':DT}
    data={}
    with h5py.File(file,'r') as f:
        rec=f['recorders']
        for pop,folder,ids in [(GOC,'soma_voltages',ids_for(GOC)),
                               (GRC,'granules',np.sort(dev['targets']))]:
            allids=ids_for(pop)
            tracks=ev[pop].tracks()
            col={int(k.split('.')[0]):k for k in rec[folder]}
            v0=[]
            v1=[]
            params=dict(n_cells=len(ids),spikes=0,largest_pre_crossing_mV=-1.e6,
                        smallest_post_crossing_mV=1.e6,time_grid_max_error_ms=0.,
                        on_grid={h:dict(n=0,coincident=0,cells_exact=0) for h in THRESHOLDS})
            for i in ids:
                ds=rec[folder][col[int(i)]]
                if int(ds.attrs['cell_id'])!=i:raise ValueError('Incorrect cell')
                v=np.asarray(ds[:])
                if v.shape!=(nsteps,) or not np.isfinite(v).all():raise ValueError('Invalid soma trace')
                j=np.searchsorted(allids,i)
                assert allids[j]==i
                align(v,tracks[j],params)
                v0.append(v[STEPS:201*STEPS:STEPS])
                if pop==GRC:v1.append(v[START*STEPS:END*STEPS+1])
            if not params['spikes']:
                params['largest_pre_crossing_mV']=params['smallest_post_crossing_mV']=None
            report[pop]=params
            data[pop+'_quiet_mV']=np.stack(v0,axis=1)
            data[pop+'_ids']=ids
            if pop==GRC:
                data['grc_recording_mV']=np.stack(v1,axis=1)
                report['grc_ids']=ids
                report['grc_drive']=anatomy()[1][np.searchsorted(allids,ids)]
        for i in INIT_IDS:
            data['initial_mf_'+str(i)]=data_for(rec['input/initial_mf'],i,MF)
        for i in ids_for(GOC):
            data['initial_go_'+str(i)]=data_for(rec['input/initial'],int(i),MF)
    for pop in (GRC,GOC):
        report[pop]['quiet_all_population_events']=len(ev[pop].window(0.,200.).ms)
        print(file.stem[:27],pop,report[pop]['spikes'],report[pop]['on_grid'][-20],flush=True)
    return report,data


def main(cache,records,names,out):
    info=[]
    waveforms=records/'waveforms'
    waveforms.mkdir(exist_ok=True)
    for name in names:
        file=cache/(name+'.hdf5')
        report,data=one(file,records)
        np.savez_compressed(waveforms/(name+'_volt.npz'),**data)
        info.append(report)
    write_result(out,info)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--records',type=Path,default=REF)
    p.add_argument('--out',type=Path,default=HERE/'results/archive/voltage_audit.json')
    p.add_argument('names',nargs='+')
    a=p.parse_args()
    main(a.cache,a.records,a.names,a.out)
