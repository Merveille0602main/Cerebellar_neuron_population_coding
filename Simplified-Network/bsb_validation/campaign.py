"""Summarize a synchronized campaign without claiming incomplete physiology.

Phase and durations are read from the simulator. Time spent waiting for the
scheduler is not part of elapsed_s. Identifiers of hosts, users, credentials
and the source installation are omitted from the exported summary.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from protocol import ARMS,DT,REST_BG,REST_END,WARM,SENSORY_END,SEEDS
from streams import write_result

HERE=Path(__file__).resolve().parent
FROZEN=['low_memory.py','network.py','protocol.py','record.py','simulate.py',
        'snapshot.py','sparse_kinetics.py']
FAST=['build.sh','cable.py','compare_full.py','equal_inputs.py','launch.py','painted.py','tree_kernel.cu']


def digest(files,base):
    return {name:hashlib.sha256((base/name).read_bytes()).hexdigest() for name in files}


def report(root):
    data={}
    shared=None
    for arm in ARMS:
        src=root/('src-'+arm)
        path=root/arm/'summary.json'
        if not path.exists():continue
        d=json.loads(path.read_text())
        if arm!=d['arm'] or d['bits']!=64 or d['dt_ms']!=DT:
            raise ValueError('Numerical settings')
        if not d['device'].endswith('RTX 5090'):raise ValueError('Unexpected hardware')
        if tuple(d['seed_list'])!=SEEDS:raise ValueError('Wrong seed list')
        source=digest(FROZEN,src)
        if source!=digest(FROZEN,HERE):
            raise ValueError('The local and cloud core sources differ')
        if d['hashes'].get('kinetics')=='compact':
            files=FAST+(['launch_hh.py','painted_hh.py'] if 'gate_support' in d['hashes'] else [])
            opt=digest(files,src/'acceleration')
            if opt!=digest(files,HERE/'acceleration'):raise ValueError('The optimized build differs')
            source.update({'acceleration/'+k:v for k,v in opt.items()})
        identity={'source_sha256':source,'simulator':d['hashes'],'device':d['device'],
                  'precision':d['bits'],'dt_ms':d['dt_ms'],'jax':d['jax'],'braincell':d['braincell']}
        if shared is not None and shared!=identity:raise ValueError('Mixed campaign')
        shared=identity
        total_ms=REST_END+WARM-200 if arm in ('control','no_gap') else WARM
        total_ms+=len(SEEDS)*(SENSORY_END-WARM)
        bio=0
        times=[]
        stable=[]
        stages={}
        for label,part in d['sessions'].items():
            sec=np.array(part['times_s'])
            ms=part['done_ms']-part['from']
            if len(sec)*100!=ms:raise ValueError('Unexpected block size')
            if not np.isfinite(sec).all() or np.any(sec<=0):raise ValueError('Invalid time')
            if part.get('complete') and part['done_ms']!=part['to']:raise ValueError('Truncated session')
            bio+=ms
            stages[label]=dict(integrated_ms=ms,complete=bool(part.get('complete')),block_time_s=sec.sum())
            times.extend(sec)
            stable.extend(sec[int(label=='quiet'):])
        rest=d['sessions'].get('rest',{})
        if d['phase']=='complete' and (bio!=total_ms or any(not s['complete'] for s in stages.values())):
            raise ValueError('Incomplete final experimental sequence')
        data[arm]=dict(phase=d['phase'],jobs=d['prior_jobs']+[d['job']],elapsed_s=d['elapsed_s'],
            allocator_peak_GiB=d['allocator_peak_GiB'],current_job_build_s=d.get('build_s'),
            current_job_prepare_s=d.get('prepare_s'),measured_block_time_s=sum(times),
            other_elapsed_s=d['elapsed_s']-sum(times),median_block_s_excluding_first=float(np.median(stable)) if stable else None,
            first_quiet_chunks_s=d['sessions'].get('quiet',{}).get('first_chunks_s'),
            integrated_ms=bio,planned_ms=total_ms,rest_complete=bool(rest.get('complete')),
            rest_background_ms=max(0,rest.get('done_ms',REST_BG)-REST_BG),
            complete_trials=sum(int(s['complete']) for k,s in stages.items() if k.startswith('burst_')),
            stages=stages)
    if not data:raise ValueError('No synchronized job metadata')
    return dict(identity=shared,conditions=data)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    r=report(args.root)
    write_result(args.out,r)
    for k,s in r['conditions'].items():
        print(k,s['phase'],s['integrated_ms'],s['planned_ms'],s['median_block_s_excluding_first'],
              s['rest_background_ms'],s['complete_trials'])
