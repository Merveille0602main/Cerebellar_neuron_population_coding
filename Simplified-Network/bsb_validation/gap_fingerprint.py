"""Check which archives share the same pre-stimulus first discharge.

Before the first axonal output only intrinsic dynamics and gap contacts
can change the soma. Similar spike timings are necessary but insufficient
evidence of an identical model and wiring diagram.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from protocol import DT,GOC,SIM
from streams import read_author,write_result

BASE=Path(__file__).resolve().parent
ROOT=SIM/'runs/bsb_reference/events'
OUT=BASE/'results/archive'
STANDARD='oscillations_4Hz'
RECORDS=['oscillations_4Hz','oscillations_4Hz_noGap','golgi_spike_example_go',
         'results_gapx2.5_go','results_gap_knockout_go','sensory_burst_gabazine_go',
         'sensory_burst_gabazine_nogap_go']


def run():
    names=RECORDS+[f.stem for f in sorted(ROOT.glob('results_sensory_burst_*.npz'))]
    samples={}
    results={}
    for name in names:
        ev,meta=read_author(ROOT/(name+'.npz'))
        cfg=meta['config']
        sim=next(iter(cfg['simulations'].values()))
        t=ev[GOC].first(0)
        assert np.isfinite(t).all() and t.max()<35 and sim['resolution']==DT
        ticks=np.rint(t/DT).astype(int)
        assert np.max(abs(t-ticks*DT))<1.e-5
        samples[name]=ticks
        start=min(d['parameters']['start'] for d in sim['devices'].values()
                  if 'start' in d.get('parameters',{}))
        if start<t.max():raise ValueError('Earlier input')
        gap_config=json.dumps(cfg['connection_types']['gap_goc'],sort_keys=True)
        s=samples[STANDARD]
        r=np.corrcoef(s,ticks)[0,1] if np.ptp(ticks)>0 else None
        results[name]=dict(file=meta['file'],zenodo=meta['zenodo'],whole_file=meta['whole_hash_verified'],
            gap='gap_goc' in sim['connection_models'],chemical='golgi_to_golgi' in sim['connection_models'],
            reference_config_gap_sha256=hashlib.sha256(gap_config.encode()).hexdigest(),
            first_device_ms=start,temperature_C=sim['temperature'],step_ms=sim['resolution'],
            n=len(ticks),first_mean_ms=ticks.mean()*DT,first_SD_ms=ticks.std()*DT,
            first_min_ms=ticks.min()*DT,first_max_ms=ticks.max()*DT,
            exact_vs_standard=int((ticks==s).sum()),corr_vs_standard=r,
            exact_event_grid_sha256=hashlib.sha256(ticks.astype('<i4').tobytes()).hexdigest())
    write_result(OUT/'gap_first.json',results)
    np.savez_compressed(OUT/'gap_first.npz',**samples)
    for name in RECORDS:
        a=results[name]
        print(name,a['first_mean_ms'],a['first_SD_ms'],a['exact_vs_standard'],a['corr_vs_standard'])


def extract_voltage(cache,dest):
    from author_data import descriptor,Ranges
    import h5py
    bank={}
    for name in ('results_gap_knockout_go','results_gapx2.5_go'):
        ev,m=read_author(ROOT/(name+'.npz'))
        d=descriptor(m['zenodo'],m['file'])
        assert m['published_checksum']==d['checksum']
        if m['whole_hash_verified'] and (cache/d['key']).is_file():
            r=cache/d['key']
            with r.open('rb') as fp:
                if 'md5:'+hashlib.file_digest(fp,'md5').hexdigest()!=d['checksum']:
                    raise ValueError('Corrupt voltage archive')
        else:r=Ranges(d,cache,1,115)
        with h5py.File(r,'r') as h:
            rec=h['recorders']
            print(m['file'],list(rec),flush=True)
            soma=rec['soma_voltages']
            for idx in [0,14,28,42,56,69]:
                ds=soma[str(idx)]
                if int(ds.attrs['cell_id'])!=idx:raise ValueError('Mismatched cell ID')
                y=np.asarray(ds[:1401]).reshape(-1)
                first=(np.flatnonzero((y[:-1]<-20.)&(y[1:]>=-20.))[0]+1)*DT
                if abs(first-ev[GOC].first(0)[idx])>1.e-5:raise ValueError('Event timing')
                bank[name+'_'+str(idx)]=y
                print(idx,first,'V20',round(float(y[800]),7),flush=True)
        bank[name+'_blocks']=np.array(sorted(getattr(r,'got',set())),dtype=np.int64)
        bank[name+'_whole_file']=np.bool_(isinstance(r,Path))
        np.savez_compressed(dest,**bank)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path)
    a=p.parse_args()
    run()
    if a.cache:
        extract_voltage(a.cache,OUT/'gap_first_voltage.npz')
