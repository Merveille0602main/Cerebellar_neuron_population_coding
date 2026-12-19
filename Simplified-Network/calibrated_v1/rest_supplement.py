"""Run only the missing quiet and resting stages, with the frozen integrator.

The source digest pins the exact frozen module used in the original campaign.
Only the list of stages in run() changes, in memory in this process. The
integrator, checkpoint code, devices, channels, input and solvers are unchanged.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path

EXPECTED = 'f8917c944c881d7ebd5c1401735a3cfd0a142cf59c63a3f270fac0c784ba8212'
ARMS = ('no_grc_gaba', 'no_goc_inhibition')
RUN = 'rest-v1-1218a'


def schedule(source):
    if hashlib.sha256(source).hexdigest() != EXPECTED:
        raise ValueError('Unknown integration source')
    fn, = (f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef) and f.name == 'run')
    # Keep initialization and all nested functions verbatim. Use the same
    # continuous trajectory to 8 s as in the control, with no later branches.
    quiet, = (i for i, f in enumerate(fn.body) if ast.unparse(f).startswith("integrate('quiet'"))
    branch = fn.body[quiet + 1]
    assert isinstance(branch, ast.If)
    rest, = (f for f in branch.body if ast.unparse(f) == "integrate('rest', REST_INIT, REST_END, SEED)")
    assert ast.unparse(fn.body[-3]) == "rep['phase'] = 'complete'"
    fn.body = fn.body[:quiet+1] + [rest] + fn.body[-3:]
    assert 'warm' not in ast.unparse(fn.body[-4])
    return ast.Module(body=[fn], type_ignores=[])


def compare_quiet(left, right):
    import numpy as np
    for name in ('members.npz','quiet/block_00000.npz','quiet/block_00100.npz'):
        with np.load(left/name) as x, np.load(right/name) as y:
            if set(x.files) != set(y.files):
                raise ValueError('Different quiet record layout')
            for k in x.files:
                np.testing.assert_array_equal(x[k],y[k],err_msg=f'{name}/{k}')


def run(args):
    import simulate
    from paired_report import meta
    from streams import read_model
    from protocol import SEED, REST_INIT, REST_END
    results = Path.cwd()/'results'
    ref = results / ('bsb-2006764' if args.version=='baseline' else 'calibrated-v1-1218a')
    args.out = results/RUN/args.version/args.arm
    args.baseline = results/'bsb-2006764'/args.arm
    args.profile = 'baseline'
    args.kinetics = 'compact'
    args.reference = None
    args.trials = 0
    args.stage_ms = 0
    expected = meta(ref/args.arm)
    manifest = {'protocol':'independent_rest_0_8000','frozen_simulator':EXPECTED,
                'driver':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'version':args.version,'seed':SEED,'source_arm':args.arm}
    if args.resume:
        prior = meta(args.out)
        if prior['phase']!='paused' or prior['supplement']!=manifest:
            raise ValueError('Only clean stops of this supplement can be continued')
    elif args.out.exists():
        raise FileExistsError(args.out)
    src = Path(simulate.__file__)
    program = schedule(src.read_bytes())
    # Reuse the original globals so that each frozen launcher still installs
    # its own model, input loader, solver and recording checks as usual.
    exec(compile(program, str(src), 'exec'),vars(simulate))
    save = simulate.save_json
    verified = False

    def checked(path, data):
        nonlocal verified
        if path.name=='summary.json':
            for key in ('hashes','arm','dt_ms','solver','chunk_ms','bits','device','seed_list'):
                if data[key]!=expected[key]:
                    raise ValueError('Version mismatch '+key)
            data['supplement'] = manifest
            if data['sessions'].get('quiet',{}).get('complete') and not verified:
                compare_quiet(ref/args.arm, args.out)
                print('Verified exact quiet events, masks, probe voltages and population IDs',flush=True)
                verified = True
        if path.name=='input.json':
            control = ref/'control/rest/input.json'
            if json.loads(control.read_text())!=data:
                raise ValueError('Mismatch with the standard resting input')
        save(path,data)

    simulate.save_json = checked
    if args.version == 'baseline':
        import launch_hh
        launch_hh.run(args)
    else:
        import run_calibrated
        run_calibrated.run(args)
    result = meta(args.out)
    assert verified and result['phase']=='complete' and set(result['sessions'])=={'quiet','rest'}
    r = result['sessions']['rest']
    assert r['complete'] and (r['from'],r['done_ms'],r['seed'])==(REST_INIT,REST_END,SEED)
    read_model(args.out/'rest',verify_trace=True)
    print('Verified entire resting trace',args.arm,args.version,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--version',choices=('baseline','calibrated'),required=True)
    parser.add_argument('--arm',choices=ARMS,required=True)
    parser.add_argument('--resume',action='store_true')
    run(parser.parse_args())
