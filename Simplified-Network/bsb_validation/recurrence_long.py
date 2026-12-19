"""Read matched IDs and spikes in a period before any external input.

Only use complete external NEURON records and checked BrainCell event blocks.
The two author episodes used for these comparisons must be event-identical
before the initialization. Identical episodes are not statistical replicates.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from protocol import GOC,GRC,MF,WARM,STEPS,SIM,DT
from streams import read_author,read_model,_read_model,summary,write_result
from quiet_extension import nearby,window,train_ticks
from quiet_extension import END

HERE=Path(__file__).resolve().parent
REF=SIM/'runs/bsb_reference/events'
OUT=HERE/'results/mechanism/solo'


def check_source():
    ids=[]
    trains=[]
    for k in ['sensory_burst_control','sensory_burst_gabazine']:
        ev,m=read_author(REF/(k+'.npz'))
        if not m['whole_hash_verified'] or m['zenodo']!=7235095:raise ValueError('Reference source')
        if ev[MF].window(0,WARM).ms.size or ev[GRC].window(0,WARM).ms.size:
            raise ValueError('Unexpected excitation')
        cfg=next(iter(m['config']['simulations'].values()))
        if min(q['parameters']['start'] for q in cfg['devices'].values()
               if 'start' in q.get('parameters',{}))<WARM:raise ValueError('Unexpected prelude')
        ids.append(m['published_checksum'])
        trains.append(ev[GOC].window(0,WARM).tracks())
    for a,b in zip(*trains,strict=True):
        np.testing.assert_array_equal(a,b)
        np.testing.assert_allclose(a*STEPS,np.rint(a*STEPS),rtol=0,atol=1.e-3)
    return ids,[np.rint(x*STEPS).astype(int) for x in trains[0]]


def model_trains(root):
    arm=root/'no_grc_gaba'
    d=json.loads((arm/'summary.json').read_text())
    if d['arm']!=arm.name or d['sessions']['warm']['done_ms']<END:raise ValueError('Need warm blocks')
    a=read_model(arm/'quiet',verify_trace=True)
    b=_read_model(arm/'warm',-20,True,True)
    if any(e[k].ms.size for k in (MF,GRC) for e in (a,b)):raise ValueError('Unexpected upstream drive')
    return d['hashes'],[np.rint(np.r_[x,y]*STEPS).astype(int)
                        for x,y in zip(a[GOC].tracks(),b[GOC].tracks(),strict=True)]


def describe(tracks,archive,start,end):
    def section(e):return [x[(x>start*STEPS)&(x<=end*STEPS)] for x in e]
    x,y=section(tracks),section(archive)
    m,n=[np.array(list(map(len,t))) for t in (x,y)]
    if len(m)!=70 or len(n)!=70:raise ValueError('Wrong cohort')
    matched={str(ms):int(sum(nearby(a,b,round(ms*STEPS)) for a,b in zip(x,y,strict=True)))
             for ms in (0,.025,.1,.25,1,5)}
    return dict(n=int(m.sum()),silent=int(np.sum(m==0)),cell_Hz=summary(m*1000./(end-start)),
                cells_equal_counts=int(np.sum(m==n)),count_abs_error_per_cell=float(np.mean(abs(m-n))),
                matches=matched,f1_at_1ms=2*matched['1']/int(m.sum()+n.sum()),counts=m.tolist())


def run(root,folder,out,both):
    ids,target=check_source()
    hashes,v2=model_trains(root)
    variants={'archive':target,'full_v2':v2}
    common=None
    reports={}
    for filename in ['long_recurrence']+(['long_gmax_3200'] if both else []):
        f=folder/filename
        data=json.loads(f.with_suffix('.json').read_text())
        if (data['md5']!=ids[0] or data['n_cells']!=70 or data['dt_ms']!=DT or data['temperature_C']!=32.
            or data['chemical_contacts']!=181476 or data.get('gmaxA1_pS',918.807)!=(
                3200. if filename=='long_gmax_3200' else 918.807)):raise ValueError('Mismatched test')
        identity={k:v for k,v in data['sha256'].items() if k!='quiet_contrast.py'}
        if common and common!=identity:raise ValueError('Different base implementations')
        common=identity
        path=f.with_suffix('.npz')
        with np.load(path) as z:
            model,reference=z['model'],z['reference']
        if model.shape!=reference.shape or model.shape!=(70,END*STEPS+1):raise ValueError('Truncated record')
        for a,b in zip(train_ticks(reference),target,strict=True):np.testing.assert_array_equal(a,b[b<=END*STEPS])
        variants[filename]=train_ticks(model)
        for label,record in data['windows'].items():
            i,j=map(int,label.split('_'))
            fresh=window(model,reference,i,j)
            if fresh['matches_ms']!=record['matches_ms']:raise ValueError('Event counts changed')
            for k in ('MAE_mV','max_mV','q99_mV'):np.testing.assert_allclose(record[k],fresh[k],rtol=1.e-10)
        data['waveform_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        reports[filename]=data
    windows={}
    for a,b in [(0,200),(200,1200)]+[(i,i+200) for i in range(200,END,200)]:
        rows=windows[f'{a}_{b}']={k:describe(t,target,a,b) for k,t in variants.items()}
        for name,info in reports.items():
            r=info['windows'][f'{a}_{b}']
            if r['cell_counts']!=[rows[name]['counts'],rows['archive']['counts']]:
                raise ValueError('ID alignment changed')
        print(a,b,[(k,v['n'],v['silent'],v['matches']['0'],v['matches']['1']) for k,v in rows.items()])
    for name,data in reports.items():write_result(out/(name+'.json'),data)
    write_result(out/'recurrence_long.json',dict(md5_archive=ids,identical_GoC_events_before_5200_ms=True,
        hash_cloud=hashes,arm='no_grc_gaba',windows=windows,complete_gmax_contrast=both,
        interval='left open right closed',no_upstream_spikes=True,primary_period_ms=[200,1200]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--folder',type=Path,default=SIM/'runs/bsb_checks')
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--both',action='store_true')
    a=p.parse_args()
    run(a.root,a.folder,a.out,a.both)
