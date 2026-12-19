"""Functional contrast in the pre-drive interval, outside every rate window."""
import argparse
from pathlib import Path
import numpy as np
import json
from protocol import GOC,GRC,SIM,ARMS,DT
from streams import read_author,read_model,summary,write_result

FILES={'control':'oscillations_4Hz','no_gap':'oscillations_4Hz_noGap',
       'no_grc_gaba':'sensory_burst_gabazine','no_goc_inhibition':'sensory_burst_gabazine_nogap'}


def pack(e):
    ev=e[GOC].window(0.,200.)
    n=ev.counts()
    if len(n)!=70 or np.any(n<1):raise ValueError('Unexpected GoC count')
    quiet=e[GRC].window(0.,200.).ms.size if GRC in e else None
    return dict(events=len(ev.ms),grc_events=quiet,counts=n,first_ms=ev.first(0.),first=summary(ev.first(0.)),
                count_histogram={int(k):int((n==k).sum()) for k in np.unique(n)},
                cell0=ev.tracks()[0],spikes=[[round(t/DT) for t in tr] for tr in ev.tracks()])


def run(root,folder):
    base=SIM/'runs/bsb_reference/events'
    data={}
    verify=[]
    for arm,name in FILES.items():
        p=base/(name+'.npz')
        if not p.exists():p=base/(name+'_go.npz')
        ev,meta=read_author(p)
        cfg=next(iter(meta['config']['simulations'].values()))
        assert min(x['parameters']['start'] for x in cfg['devices'].values()
                   if 'start' in x.get('parameters',{}))>=200.
        gap,muted=ARMS[arm]
        con=cfg['connection_models']
        assert ('gap_goc' in con)==gap
        assert all((route not in con)==(route in muted) for route in ['golgi_to_granule','golgi_to_golgi'])
        r=json.loads((root/arm/'summary.json').read_text())
        verify.append(r['hashes'])
        a,b=pack(ev),pack(read_model(root/arm/'quiet'))
        error=b['first_ms']-a['first_ms']
        data[arm]=dict(file=meta['file'],whole_input_hash=meta['whole_hash_verified'],
            job=(r['prior_jobs']+[r['job']])[0],author=a,full_v2=b,first_bias_ms=summary(error),
            same_counts=int((a['counts']==b['counts']).sum()),
            same_first_tick=int((np.rint(a['first_ms']/DT)==np.rint(b['first_ms']/DT)).sum()))
        print(arm,a['events'],b['events'],data[arm]['same_counts'],round(float(error.mean()),6),flush=True)
    if any(z!=verify[0] for z in verify):raise ValueError('Mixed versions')
    contrasts={}
    for test,ref in [('no_grc_gaba','control'),('no_gap','control'),('no_goc_inhibition','no_gap')]:
        info={}
        for k in ['author','full_v2']:
            x,y=[data[arm][k] for arm in (test,ref)]
            z=x['counts']-y['counts']
            info[k]=dict(total_change=int(z.sum()),per_cell_change=summary(z),
               all_id_events_match=x['spikes']==y['spikes'],
               first_tick_identical=int(sum(a[0]==b[0] for a,b in zip(x['spikes'],y['spikes']))))
        contrasts[test+'_minus_'+ref]=info
    write_result(folder,dict(window_ms=[0,200],hashes=verify[0],conditions=data,contrasts=contrasts))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'results/mechanism/quiet_arms.json')
    a=p.parse_args()
    run(a.root,a.out)
