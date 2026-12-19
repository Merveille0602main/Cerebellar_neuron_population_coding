"""Same GPU, seed table, dt, folds and export as the frozen campaign."""
from pathlib import Path
import argparse, json, hashlib, os
import numpy as np
import simulate
import network,model_v1,intrinsic_v1
from protocol import ARMS,SEEDS,DT,MF,GL,GRC,GOC,STEPS,pairs,BURST_IDS
from streams import write_result

HERE=Path(__file__).resolve().parent
CORE=Path(simulate.__file__).resolve().parent
ACC=CORE/'acceleration'


def digest(files):
    return hashlib.sha256(b''.join(x.read_bytes() for x in files)).hexdigest()


def install(args):
    intrinsic_v1.install()
    # Import after installing the GoC-specific gate update so the GrC accelerator
    # delegates all other targets to it. Independent process per arm.
    import cable,equal_inputs,painted,painted_hh
    base=simulate.version()
    base['accelerator']=digest([ACC/x for x in ('launch.py','tree_kernel.cu','cable.py','build.sh',
                                                'compare_full.py','equal_inputs.py','painted.py')])
    base['gate_support']=digest([ACC/x for x in ('launch_hh.py','painted_hh.py')])
    base.update(startup='baseline',kinetics='compact')
    from paired_report import meta
    ref=meta(args.baseline)
    if ref['hashes']!=base or ref['arm']!=args.arm or ref['bits']!=64 or ref['dt_ms']!=DT or ref['seed_list']!=list(SEEDS):
        raise ValueError(f'Baseline identity mismatch: {base}')
    cal=digest([HERE/x for x in ('run_calibrated.py','model_v1.py','intrinsic_v1.py')]+
        [Path(mod.__file__) for mod in (model_v1.history,model_v1.dbbs,__import__('lagged_gap'))]+[CORE/'initial_sites.json'])
    simulate.version=lambda:dict(base,calibration=cal,startup='apical_receiver_mask')
    print('Base and calibrated',simulate.version(),flush=True)
    cable.install()
    equal_inputs.instrument()
    painted.instrument()
    painted_hh.instrument()
    trace=simulate.record.recording
    def record(net,*a,**kw):
        scan=trace(net,*a,**kw)
        layout=dict(hh=net._gate_layout,markov=net._painted_layout,synapses=net._source_layouts)
        path=args.out/'support.json'
        if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(layout)):
            raise ValueError('Changed accelerator layout')
        simulate.save_json(path,layout)
        print('Support',layout,flush=True)
        return scan
    simulate.record.recording=record
    return ref


def run(args):
    if args.baseline.resolve()==args.out.resolve():raise ValueError('Never overwrite baseline')
    ref=install(args)
    with model_v1.profile() as (make,load):
        def checked(arm):
            net,ids,m=make(arm)
            for k in ('neurons','n_cv','receptor_rows','contacts','muted','startup_branches'):
                if m[k]!=ref['model'][k]:raise ValueError(f'Changed {k}')
            with np.load(args.baseline/'members.npz') as z:
                for k in (MF,GL,GRC,GOC):np.testing.assert_array_equal(ids[k],z[k])
            mfgl=pairs('mossy_to_glomerulus')
            targets=mfgl[np.isin(mfgl[:,0],BURST_IDS),1]
            extra=2*sum(int(np.isin(pairs('glomerulus_to_'+k)[:,0],targets).sum()) for k in ('granule','golgi'))
            expected=623575+36+extra
            if len(targets)!=87 or extra!=m['extra_stimulus_receivers'] or net.connections.n_rows!=expected:
                raise ValueError(f'Bad stimulated subset: {len(targets)}, {m}, {net.connections.n_rows}')
            m.update(startup_policy='apical_receiver_mask',all_device_rows=expected,
                     gap_update='parallel_previous_peer' if ARMS[arm][0] else 'off',
                     kinetics='clipped facilitation, archived GoC HH rates, split MF burst')
            return net,ids,m
        simulate.make=checked
        simulate.load_input=load
        save=simulate.save_json
        def guard(file,data):
            if file.name=='input.json':
                old=args.baseline/file.parent.name/file.name
                if old.exists() and json.loads(old.read_text())!=data:raise ValueError('Unpaired input')
            save(file,data)
            if file.name=='summary.json' and data['sessions'].get('quiet',{}).get('complete') and not (args.out/'early.json').exists():
                from paired_report import early
                early(args.baseline,args.out,HERE/'target.npz')
        simulate.save_json=guard
        args.solver='extended'
        args.bits=64
        args.snapshots=True
        args.chunk=10
        args.trials=len(SEEDS)
        simulate.run(args)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arm',choices=ARMS,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--stage-ms',type=int,default=0)
    a=p.parse_args()
    run(a)
