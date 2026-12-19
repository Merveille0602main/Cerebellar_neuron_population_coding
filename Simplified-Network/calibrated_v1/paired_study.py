"""End-of-arm and across-arm comparisons, always relative to the same complete inputs."""
from pathlib import Path
from argparse import ArgumentParser
import hashlib,json
import numpy as np
from paired_report import compare_arm,events,write_result,meta
from protocol import GOC,GRC,SEEDS,ARMS,REST_BG,REST_END,STEPS,STIM
from rhythm import rest_suite
from excess_sync import measures
from sensory import sensory_suite

def bootstrap(delta):
    a=np.asarray(delta,float)
    if a.shape!=(len(SEEDS),) or not np.isfinite(a).all():raise ValueError('Ten matched trials required')
    sample=np.random.default_rng(12182026).integers(0,len(a),size=(10000,len(a)))
    return dict(mean_delta=float(np.mean(a)),sd_delta=float(np.std(a,ddof=1)),by_seed=a.tolist(),
                input_bootstrap_95=np.percentile(a[sample].mean(axis=1),[2.5,97.5]).tolist())


def suite(root,arm):
    report={}
    if arm in ('control','no_gap'):
        ev=events(root,'rest')
        report['rest'],_=rest_suite(ev,REST_BG)
        trains=ev[GOC].window(REST_BG,REST_END).tracks()
        report['coincidence'],_=measures(trains,[(REST_BG,REST_END)])
    bursts=[]
    calcium=[]
    for s in SEEDS:
        stage='burst_'+str(s)
        bursts.append(events(root,stage))
        with np.load(root/stage/'calcium.npz') as z:
            if int(z['steps'])!=500*STEPS:raise ValueError('Incomplete calcium window')
            calcium.append(z['mean_uM'])
    report['sensory'],_=sensory_suite(bursts,calcium=calcium,compute_mi=False)
    return report


def paired(analysis):
    total={}
    for pop in (GRC,GOC):
        total[pop]={}
        for k in ('delta_active','delta_spikes','mean_paired_latency_delta_ms'):
            entries=[analysis['trials']['burst_'+str(s)][pop][k] for s in SEEDS]
            total[pop][k]=bootstrap(entries) if None not in entries else dict(by_seed=entries,missing=True)
    return total


def finish(base,new,arm):
    original=base/arm
    candidate=new/arm
    report=compare_arm(original,candidate)
    write_result(candidate/'paired.json',report)
    if not report['complete']:
        print('Awaiting both complete records',arm,report['runs'],flush=True)
        return False
    report['paired_effects']=paired(report)
    for label,root in [('baseline',original),('calibrated',candidate)]:
        report[label+'_suite']=suite(root,arm)
    report['seeds']=list(SEEDS)
    report['unit']='Repeated input realizations on one fixed graph. No inference across animals.'
    write_result(candidate/'validated.json',report)
    return True


def isolation(records):
    """Same input contrasts. Positive means more activity after the indicated removal."""
    contrasts={}
    for label,keep,off in [('chemical_at_gap_off','no_gap','no_goc_inhibition'),
                           ('gap_at_chemical_on','control','no_gap'),
                           ('goc_to_grc','control','no_grc_gaba')]:
        paired_results={}
        for i,version in enumerate(('baseline','calibrated')):
            active,suppressed=records[keep],records[off]
            warm_a,warm_b=[x['warm_200_2300'][i] for x in (active,suppressed)]
            section={'warm_GoC_200_2300ms':{k:warm_b[k]-warm_a[k] for k in ('spikes','silent')}}
            for pop in (GRC,GOC):
                section[pop]={}
                for stat in ('active','spikes'):
                    a,b=[[x['trials']['burst_'+str(s)][version][pop][stat] for s in SEEDS]
                         for x in (active,suppressed)]
                    section[pop][stat]=bootstrap(np.subtract(b,a))
            paired_results[version]=section
        paired_results['change_in_effect']={pop:{k:bootstrap(np.subtract(
            paired_results['calibrated'][pop][k]['by_seed'],paired_results['baseline'][pop][k]['by_seed']))
            for k in ('active','spikes')} for pop in (GRC,GOC)}
        contrasts[label]=paired_results
    return contrasts


def combine(new):
    # Final arm can finish on any worker. The per-arm files are atomically published.
    import fcntl
    with (new/'aggregate.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        files={a:new/a/'validated.json' for a in ARMS}
        if not all(f.is_file() for f in files.values()):return False
        r={a:json.loads(f.read_text()) for a,f in files.items()}
        std=r['control']
        for a,v in r.items():
            if v['arm']!=a or not v['complete'] or v['seeds']!=list(SEEDS):raise ValueError('Bad arm')
            for k in ('baseline_hashes','calibrated_hashes'):
                if v[k]!=std[k]:raise ValueError('Mixed versions')
            for session,h in v['input_sha256'].items():
                if h!=std['input_sha256'][session]:raise ValueError('Unpaired ablations')
        out={'paired_complete':True,'seeds':list(SEEDS),'reference':'full-v2',
             'calibration':std['calibrated_hashes']['calibration'],
             'unit':'ten input seeds with one connectome, 10000 paired bootstrap resamples',
             'per_arm_sha256':{a:hashlib.sha256(f.read_bytes()).hexdigest() for a,f in files.items()},
             'effects':{a:v['paired_effects'] for a,v in r.items()},'difference_in_differences':{}}
        for a in ARMS:
            if a=='control':continue
            out['difference_in_differences'][a]={}
            for pop in (GRC,GOC):
                out['difference_in_differences'][a][pop]={}
                for k in ('delta_active','delta_spikes'):
                    x,y=[np.array(v['paired_effects'][pop][k]['by_seed']) for v in (r[a],std)]
                    out['difference_in_differences'][a][pop][k]=bootstrap(x-y)
        out['isolated_route_removal_effects']=isolation(r)
        out['electrical_coupling']={}
        for label in ('baseline_suite','calibrated_suite'):
            values={}
            for a in ['control','no_gap']:
                data=r[a][label]
                values[a]={'oscillations':data['rest']['oscillations'],
                           'rates':data['rest']['rate'],'coincidence_50ms':data['coincidence']['width_ms']['50']}
            out['electrical_coupling'][label]=values
        write_result(new/'paired_study.json',out)
        return True


def guard(base,new):
    # The pilot must have finished the first driven block, with a restartable snapshot.
    x=new/'control'
    leg=meta(x)
    if leg['phase'] not in ('paused','complete') or leg['sessions']['rest']['done_ms']<300:
        raise RuntimeError('Preflight is not complete')
    if not (x/'quiet.zip').is_file():raise RuntimeError('Missing persistent state')
    if not (x/'recent.zip').is_file():raise RuntimeError('Missing rolling snapshot')
    if (base/'control/rest/input.json').read_bytes()!=(x/'rest/input.json').read_bytes():
        raise ValueError('Unmatched pilot input')
    scores=json.loads((x/'early.json').read_text())
    if scores['calibrated']['first_matched']!=70 or scores['calibrated']['first_mae_ms']>=scores['baseline']['first_mae_ms']:
        raise ValueError('Calibration did not improve GoC onset in full network')
    if scores['calibrated']['same_count']<scores['baseline']['same_count']:
        raise ValueError('Worse count agreement in full network')
    with np.load(x/'rest/block_00200.npz') as z:
        if int(z['a'])!=200 or int(z['b'])!=300:raise ValueError('Pilot window')
        for k in ('go','gr'):
            if not np.isfinite(z[k+'_mV']).all():raise ValueError('Invalid driven trace')
    print('Verified paired full-scale prelude',scores,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('base',type=Path)
    p.add_argument('new',type=Path)
    p.add_argument('--check',action='store_true')
    p.add_argument('--arm',choices=ARMS)
    a=p.parse_args()
    if a.check:
        guard(a.base,a.new)
    else:
        for choice in ([a.arm] if a.arm else ARMS):
            if finish(a.base,a.new,choice):print('Arm report complete',choice)
        if combine(a.new):print('All four pairs, all trials complete')
