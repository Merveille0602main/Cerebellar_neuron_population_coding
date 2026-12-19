"""Entry point for isolated, versioned inference jobs with cable FFI."""
import argparse,hashlib,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import numpy as np
import simulate,network
from protocol import ARMS,GOC
import cable


def run(args):
    # Stage selection is an explicit command-line option. Never change a
    # running trial's startup policy when migrating from a previous segment.
    cable.install()
    if args.kinetics in ('shared','compact'):
        import equal_inputs
        equal_inputs.instrument()
    if args.kinetics=='compact':
        import painted
        painted.instrument()
    original=simulate.record.recording
    def trace(net,*a,**kw):
        scan=original(net,*a,**kw)
        settings=dict(method=args.kinetics,histories=getattr(net,'_source_layouts',{}),
                      channels=getattr(net,'_painted_layout',[]))
        destination=args.out/'optimizer.json'
        if destination.exists() and settings!=json.loads(destination.read_text()):
            raise ValueError('Changed kinetic support')
        simulate.save_json(destination,settings)
        return scan
    simulate.record.recording=trace
    if args.profile=='apical':
        sites=json.loads((HERE.parent/'initial_sites.json').read_text())
        true_direct=network.direct_input
        def eligible(seed,ids,*other,**kw):
            np.testing.assert_array_equal(ids,sites['ids'])
            d=true_direct(seed,ids,*other,**kw)
            for k in sites['basal_draw_ids']:d[k]=np.empty(0,dtype=np.int32)
            return d
        network.direct_input=eligible
    ref_version=simulate.version
    def version():
        h=ref_version()
        files=[HERE/x for x in ('launch.py','tree_kernel.cu','cable.py','build.sh','compare_full.py')]
        if args.kinetics in ('shared','compact'):files.append(HERE/'equal_inputs.py')
        if args.kinetics=='compact':files.append(HERE/'painted.py')
        if args.profile=='apical':files.append(HERE.parent/'initial_sites.json')
        h['accelerator']=hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()
        h['startup']=args.profile
        h['kinetics']=args.kinetics
        return h
    simulate.version=version
    base=simulate.make
    def make(*a,**kw):
        net,ids,meta=base(*a,**kw)
        meta['startup_policy']=args.profile
        meta['cable_solver']='FP64 Hines CUDA, one thread per GrC and one warp per GoC'
        if args.profile=='apical':
            np.testing.assert_array_equal(meta['startup_branches'],sites['drawn'])
            meta['startup_enabled_ids']=sites['eligible_ids']
        return net,ids,meta
    simulate.make=make
    if args.reference and args.arm=='control':
        from compare_full import run as check
        if args.profile!='baseline':raise ValueError('Cannot compare different startup conditions')
        write=simulate.save_json
        check_file=args.out/'prelude_check.json'
        def validate(file,data):
            write(file,data)
            if file.name!='summary.json' or data.get('phase')!='rest':return
            done=data['sessions']['rest']['done_ms']
            if done<300:return
            if done==300 or not check_file.exists():
                result=check(args.reference,args.out,checkpoints=True)
                write(check_file,result)
                print('compared first 300 ms',result['all_events_exact'],result['max_mV'],
                      result['steady_s_per_100ms'],flush=True)
                if not result['short_prelude_check']:raise RuntimeError('Short prelude failed')
        simulate.save_json=validate
    args.bits=64
    args.solver='extended'
    args.snapshots=True
    args.chunk=10
    print('profile',args.profile,version(),flush=True)
    simulate.run(args)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',required=True,choices=list(ARMS))
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--profile',choices=['baseline','apical'],default='baseline')
    p.add_argument('--kinetics',choices=['dense','shared','compact'],default='compact')
    p.add_argument('--reference',type=Path)
    p.add_argument('--trials',type=int,default=10,choices=range(11))
    p.add_argument('--resume',action='store_true')
    p.add_argument('--stage-ms',type=int,default=0)
    run(p.parse_args())
