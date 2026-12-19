"""Add an HH support restriction to the unchanged compact reference launcher."""
from pathlib import Path
import argparse,hashlib,json
import launch,painted,painted_hh

HERE=Path(__file__).resolve().parent


def run(args):
    if args.kinetics!='compact' or args.profile!='baseline':raise ValueError('Expected a frozen full-v2')
    simulate=launch.simulate
    base=simulate.version
    def version():
        report=base()
        report['gate_support']=hashlib.sha256(b''.join((HERE/x).read_bytes()
            for x in ['launch_hh.py','painted_hh.py'])).hexdigest()
        return report
    simulate.version=version
    markov=painted.instrument
    def install():
        markov()
        painted_hh.instrument()
        existing=simulate.record.recording
        def wrap(net,*a,**kw):
            scan=existing(net,*a,**kw)
            layout=json.loads(json.dumps(net._gate_layout))
            target=args.out/'gate_support.json'
            if target.exists() and json.loads(target.read_text())!=layout:
                raise ValueError('Changed gate locations')
            simulate.save_json(target,layout)
            print('support metadata saved',len(layout),flush=True)
            return scan
        simulate.record.recording=wrap
    painted.instrument=install
    launch.run(args)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',required=True,choices=list(launch.ARMS))
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--profile',choices=['baseline'],default='baseline')
    p.add_argument('--kinetics',choices=['compact'],default='compact')
    p.add_argument('--reference',type=Path)
    p.add_argument('--trials',type=int,default=10,choices=range(11))
    p.add_argument('--resume',action='store_true')
    p.add_argument('--stage-ms',type=int,default=0)
    run(p.parse_args())
