"""GoC heterogeneity before and during MF drive in the fixed BSB graph.

The unit for a rank correlation is one ID. No inferential p value is
assigned to the 70 interacting cells. Read only complete fixed windows.
Separate initialization and unforced episodes from the primary rest window.
"""
from pathlib import Path
import argparse,csv,json
import numpy as np
from protocol import GOC,GRC,MF,REST_BG,REST_END,WARM,ARMS,SIM,pairs,ids_for
from streams import read_author,read_rest_prefix,read_model,_read_model,write_result,summary

HERE=Path(__file__).resolve().parent
REF=SIM/'runs/bsb_reference/events'
ARCHIVE={'rest':dict(control='oscillations_4Hz',no_gap='oscillations_4Hz_noGap'),
         'warm':dict(control='sensory_burst_control',no_grc_gaba='sensory_burst_gabazine',
                     no_goc_inhibition='sensory_burst_gabazine_nogap')}
WINDOWS={'rest':[(300,2300),(300,REST_BG),(3500,REST_BG),(REST_BG,REST_END)],
         'warm':[(200,1200),(200,2300),(200,WARM),(4700,WARM)]}


def features():
    ids=ids_for(GOC)
    def matrix(key):
        e=pairs(key)
        m=np.searchsorted(ids,e)
        np.testing.assert_array_equal(ids[m],e)
        return np.bincount(m[:,0]*len(ids)+m[:,1],minlength=len(ids)**2).reshape(len(ids),len(ids))
    chem=matrix('golgi_to_golgi')
    gap=matrix('gap_goc')
    if chem.sum()!=181476 or gap.sum()!=2082:raise ValueError('Wrong wiring')
    np.testing.assert_array_equal(gap,gap.T)
    self_count=chem.diagonal().copy()
    np.fill_diagonal(chem,0)
    np.fill_diagonal(gap,0)
    a=dict(nonself_gaba_contacts=chem.sum(0),self_gaba_contacts=self_count,
           nonself_presynaptic_goc=(chem>0).sum(0),gap_contacts=gap.sum(0),
           gap_partners=(gap>0).sum(0))
    for route in ['glomerulus_to_golgi','ascending_axon_to_golgi','parallel_fiber_to_golgi']:
        v=pairs(route)[:,1]
        ix=np.searchsorted(ids,v)
        np.testing.assert_array_equal(ids[ix],v)
        a[route]=np.bincount(ix,minlength=len(ids))
    return a


def midrank(x):
    _,i,n=np.unique(np.asarray(x),return_inverse=True,return_counts=True)
    return (np.cumsum(n)-(n-1)*.5)[i]


def rho(x,y):
    if not np.ptp(x) or not np.ptp(y):return None
    return float(np.corrcoef(midrank(x),midrank(y))[0,1])


def describe(c,secs,anatomy):
    hz=c/secs
    groups=np.array_split(np.argsort(anatomy['nonself_gaba_contacts'],kind='stable'),5)
    return dict(**summary(hz),events=int(c.sum()),silent=int((c==0).sum()),
                cell_counts=c,rank_corr={k:rho(x,hz) for k,x in anatomy.items()},
                mean_Hz_by_contact_quintile=[float(hz[i].mean()) for i in groups],
                silent_by_contact_quintile=[int(np.sum(c[i]==0)) for i in groups])


def characterize(arch,model,x,y,anatomy):
    for stream in (arch,model):
        if x<REST_BG or (x>=4700 and y==WARM):
            # 300..4000 ms follows the brief initialization. The separate
            # sensory timeline receives no initialization before 5200 ms.
            if stream[GRC].window(x,y).ms.size or stream[MF].window(x,y).ms.size:
                raise ValueError('Unexpected drive')
    a,b=[s[GOC].window(x,y).counts() for s in (arch,model)]
    secs=(y-x)/1000.
    return dict(start_ms=x,stop_ms=y,reference=describe(a,secs,anatomy),model=describe(b,secs,anatomy),
                mean_delta_Hz=(b-a).mean()/secs,MAE_by_cell_Hz=abs(a-b).mean()/secs,
                sorted_Wasserstein_Hz=abs(np.sort(a)-np.sort(b)).mean()/secs,ID_rank_correlation=rho(a,b),
                silent_both=int(np.sum((a==0)&(b==0))),silent_model_only=int(np.sum((a>0)&(b==0))),
                silent_archive_only=int(np.sum((a==0)&(b>0))))


def run(root,out):
    info=features()
    keys=ids_for(GOC)
    results={}
    table=[]
    shared=None
    for phase,arms in ARCHIVE.items():
        for arm,file in arms.items():
            base=root/arm
            s=json.loads((base/'summary.json').read_text())
            if s['arm']!=arm or s['hashes'].get('startup')!='baseline':raise ValueError('Wrong arm')
            if shared is not None and shared!=s['hashes']:raise ValueError('Mixed campaign')
            shared=s['hashes']
            rec=s['sessions'].get(phase)
            if not rec:continue
            stop=rec['done_ms']
            intervals=[(a,b) for a,b in WINDOWS[phase] if b<=stop and (b<rec['to'] or rec.get('complete'))]
            if not intervals:continue
            e,meta=read_author(REF/(file+'.npz'))
            cfg=next(iter(meta['config']['simulations'].values()))
            if not meta['whole_hash_verified']:raise ValueError('Whole-file verification required')
            routes=cfg['connection_models']
            gap,muted=ARMS[arm]
            if gap!=('gap_goc' in routes):raise ValueError('Gap setting')
            for r in ('golgi_to_golgi','golgi_to_granule'):
                if (r in routes)==(r in muted):raise ValueError('Chemical setting')
            m=read_model(base/phase,verify_trace=True) if rec.get('complete') else (
                read_rest_prefix(base/phase) if phase=='rest' else _read_model(base/phase,-20,True,True))
            k=phase+'_'+arm
            result=dict(archive=file,md5=meta['published_checksum'],source_events=meta['output_sha256'],
                        through_ms=stop,windows={})
            for x,y in intervals:
                name=f'{x}_{y}'
                v=characterize(e,m,x,y,info)
                result['windows'][name]=v
                for i,cid in enumerate(keys):
                    table.append(dict(phase=phase,arm=arm,start_ms=x,stop_ms=y,cell=cid,
                        full_v2=v['model']['cell_counts'][i],bsb=v['reference']['cell_counts'][i],
                        **{label:a[i] for label,a in info.items()}))
                print(k,name,*[(a['events'],a['silent']) for a in [v['reference'],v['model']]],
                      round(v['ID_rank_correlation'],3) if v['ID_rank_correlation'] is not None else None)
            results[k]=result
    if not table:raise ValueError('No observation')
    write_result(out.with_suffix('.json'),dict(hashes=shared,ids=keys,anatomy=info,conditions=results))
    with out.with_suffix('.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,default=HERE/'results/mechanism/goc_profiles')
    args=p.parse_args()
    run(args.root,args.out)
