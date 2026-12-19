"""Per-intervention prelude validation against the same uncompressed arm.

This observer runs outside the frozen solver directory. It records no
neuronal state, changes no currents and stops the job on mismatch. It lets
three interventions use individual scheduling windows without each one
waiting for a different biological condition to be allocated a GPU.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from compare_full import compare,check_snapshots

PHASE={'no_gap':'rest','no_grc_gaba':'warm','no_goc_inhibition':'warm'}


def check(reference,candidate,arm,checkpoints=True,until=300):
    if until<300 or until%100:raise ValueError('Require continuous 100 ms blocks')
    phase=PHASE[arm]
    r,c=[json.loads((p/'summary.json').read_text()) for p in (reference,candidate)]
    for name in ('arm','device','dt_ms','bits','chunk_ms','solver','jax','braincell','event_bits_mV',
                 'seed_list','background_ms'):
        if r[name]!=c[name]:raise ValueError('Different '+name)
    if r['arm']!=arm or r['bits']!=64 or r['dt_ms']!=.025 or c['hashes'].get('startup')!='baseline':
        raise ValueError('Invalid experiment')
    for field in ('model','hashes'):
        if any(k not in c[field] or c[field][k]!=v for k,v in r[field].items()):
            raise ValueError('Changed '+field)
    if r['model']['receptor_rows']!=623575 or c['hashes']['kinetics']!='compact':
        raise ValueError('Unexpected model size or solver')
    for m in (r,c):
        if not m['sessions']['quiet']['complete'] or m['sessions'][phase]['done_ms']<until:
            raise ValueError('Incomplete prelude')
    with np.load(reference/'members.npz') as x,np.load(candidate/'members.npz') as y:
        if sorted(x.files)!=sorted(y.files):raise AssertionError('Missing IDs')
        for k in x.files:np.testing.assert_array_equal(x[k],y[k])
    if phase=='rest':
        if (reference/'rest/input.json').read_bytes()!=(candidate/'rest/input.json').read_bytes():
            raise ValueError('Different stimuli')
    else:
        # Warm runs do not fire external sources before 5200 ms.
        if any(m['sessions']['warm']['to']!=5200 or m['sessions']['warm']['seed'] is not None
               or m['sessions']['warm']['stimulated'] for m in (r,c)):
            raise ValueError('Different warm protocol')
    out=dict(arm=arm,phase=phase,until_ms=until,version=r['hashes'],candidate_version=c['hashes'],
             observer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             jobs=[m['prior_jobs']+[m['job']] for m in (r,c)],device=c['device'],all_events_exact=True,
             peak_GiB=[m['allocator_peak_GiB'] for m in (r,c)],blocks={})
    times=[]
    maximum=0.
    for t in range(0,until,100):
        section='quiet' if t<200 else phase
        idx=t//100 if t<200 else (t-200)//100
        elapsed=[m['sessions'][section]['times_s'][idx] for m in (r,c)]
        if t>0:times.append(elapsed)
        row={'wall_s':elapsed}
        f=f'{section}/block_{t:05d}.npz'
        with np.load(reference/f) as a,np.load(candidate/f) as b:
            for k in ('a','b','every'):np.testing.assert_array_equal(a[k],b[k])
            if int(a['a'])!=t or int(a['b'])!=t+100:raise ValueError('Block timing')
            for cell in ('go','gr'):
                match=all(np.array_equal(a[cell+'_'+k],b[cell+'_'+k]) for k in ('ix','at','mask'))
                v=compare(a[cell+'_mV'],b[cell+'_mV'])
                maximum=max(maximum,v['max_abs'])
                out['all_events_exact'] &= match
                row[cell]=dict(all_threshold_events_exact=match,voltage_mV=v,
                    events_m20=[int(np.count_nonzero(m[cell+'_mask']&2)) for m in (a,b)])
        out['blocks'][str(t)]=row
    out['max_mV']=maximum
    out['steady_s_per_100ms']=np.mean(times,axis=0).tolist()
    out['speed_ratio']=out['steady_s_per_100ms'][0]/out['steady_s_per_100ms'][1]
    ok=out['all_events_exact'] and maximum<1.e-3
    if checkpoints:
        out['at_200ms']=check_snapshots(reference,candidate)
        ok &= all(v['max_abs']<(1.e-5 if k.endswith('/V') else 1.e-8)
                  for k,v in out['at_200ms'].items())
    out['short_prelude_check']=ok
    return out


def main(args):
    import launch
    simulate=launch.simulate
    reference=args.comparator
    phase=PHASE[args.arm]
    write=simulate.save_json
    proof=args.out/'prelude_check.json'
    verified=False
    def observe(path,d):
        nonlocal verified
        write(path,d)
        if path.name!='summary.json' or verified:return
        if d['phase']!=phase or d['sessions'][phase]['done_ms']<300:return
        result=check(reference,args.out,args.arm)
        write(proof,result)
        print('checked first 300 ms',args.arm,result['all_events_exact'],result['max_mV'],
              result['steady_s_per_100ms'],flush=True)
        if not result['short_prelude_check']:raise RuntimeError('Numerical validation failed')
        verified=True
    simulate.save_json=observe
    args.profile='baseline'
    args.kinetics='compact'
    args.reference=None
    args.trials=10
    args.stage_ms=0
    if args.gates:
        import launch_hh
        launch_hh.run(args)
    else:launch.run(args)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arm',choices=list(PHASE),required=True)
    p.add_argument('--comparator',type=Path,required=True)
    p.add_argument('--gates',action='store_true')
    p.add_argument('--resume',action='store_true')
    main(p.parse_args())
