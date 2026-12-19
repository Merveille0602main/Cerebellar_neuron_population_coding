"""Short, paired active-feedback test. Run one isolated process per condition.

Full nonlinear port versus the frozen, recorded 3063-GrC / 70-GoC stress run.
Then test rate candidates on the 128 sending GrCs only. The remaining 2935
readouts stay intact to expose changes passed through recurrent inhibition.
"""
from pathlib import Path
import argparse,json
from types import SimpleNamespace
from unittest.mock import patch
from hashlib import sha256
import numpy as np
import pf_split_run as p
from pf_split_run import model_v1,bs,bc,jax,DT,GRC,GOC
from packed import Forward,digest
from compact import Compact
from boundary import Port,HistoryPort
from plan_pf_replay import edges,PF,AA
from free_run import configure
import variants
import cable,painted,painted_hh

HERE=Path(__file__).resolve().parent


def endpoint(ids,core):
    pairs,seg=edges(PF)
    assert np.all((13<=seg[:,0])&(seg[:,0]<=112))
    active=np.isin(pairs[:,0],ids)
    source=np.searchsorted(ids,pairs[active,0])
    np.testing.assert_array_equal(ids[source],pairs[active,0])
    k=np.zeros(len(ids),np.int32)
    np.maximum.at(k,source,(seg[active,0]-13)%50+1)
    send=np.isin(ids,core)
    assert not np.any(k[~send]) and k.max()<=13 and np.sum(send)==128
    aff=np.union1d(pairs[:,0],edges(AA)[0][:,0])
    np.testing.assert_array_equal(send,np.isin(ids,aff))
    return send,k


def expanded(a):
    f=a.out/'laws14.json'
    orig=json.loads(a.frozen.read_text())
    fixed={r['keep']:r for r in orig['variants'] if r['kind']=='quad'}
    assert set(fixed)=={0,3,6,9,13} and orig['dt']==DT
    missing=sorted(set(range(14))-set(fixed))
    with patch.object(variants,'K',missing),patch.object(variants,'CASES',('quad',)):
        variants.run(SimpleNamespace(dt=DT,ports=a.raw,out=f))
    d=json.loads(f.read_text())
    for key in ('dt','input_sha256','train_sha256','tau'):assert orig[key]==d[key]
    d['variants']=sorted(list(fixed.values())+d['variants'],key=lambda r:r['keep'])
    assert [q['keep'] for q in d['variants']]==list(range(14))
    f.write_text(json.dumps(d,allow_nan=False)+'\n')
    return d


def run(a):
    configure()
    cable.install()
    a.work.mkdir(exist_ok=True,parents=True)
    a.out.mkdir(exist_ok=True,parents=True)
    fit=expanded(a) if a.mode=='quad' else None
    ids,core,readout=p.groups(False)
    members=np.union1d(core,readout)
    send,k=endpoint(members,core)
    control=np.load(a.control,allow_pickle=False)
    np.testing.assert_array_equal(members,control['grc'])
    np.testing.assert_array_equal(core,control['core'])
    assert str(control['sha'])==digest(p.__file__) and float(control['dt'])==DT
    assert str(control['braincell'])==bc.__version__ and str(control['jax'])==jax.__version__
    assert str(control['device'])==jax.devices()[0].device_kind
    control.close()
    base=bc.Network.prepare_run
    installed=[]
    def prepare(net,*args,**kw):
        if GRC not in net.populations or GOC not in net.populations:
            return base(net,*args,**kw)
        gr=net.populations[GRC].cell
        if fit is None:
            port=Port(a.root/'port.so',k,DT)
        else:
            port=HistoryPort(a.root/'port.so',gr,DT,fit,np.where(send,k+1,0),k)
        Solver=Forward if fit is None else Compact
        runner=Solver(a.root/'bin25',DT,port).attach(gr)
        result=base(net,*args,**kw)
        installed.append((runner,runner.reset(gr)))
        return result
    p.note(a.mode,'counts by last PF',np.bincount(k[send],minlength=14))
    with model_v1.profile():
        # The original runner would also build unused per-channel compact copies
        # for these same GrCs. No change to GoCs, receptors or delivery.
        with (patch.object(bc.Network,'prepare_run',prepare),
              patch.object(painted,'install',lambda net:[]),
              patch.object(painted_hh,'configure',lambda ch:None)):
            net,info,taps=p.build('paired',a.work,False)
        assert len(installed)==1
        np.testing.assert_array_equal(info['grc'],members)
        info.update(dt=DT,ms=p.MS,braincell=bc.__version__,jax=jax.__version__,
            device=jax.devices()[0].device_kind,sha=digest(p.__file__),port_runner=digest(__file__),
            cut=k,send=send,mode=a.mode)
        p.integrate(net,info,taps,a.work,a.mode)
    d=dict(test=a.mode,scope='40-ms stress circuit. Fixed original wiring subset. No warmup.',
        control_sha256=digest(a.control),candidate_sha256=digest(a.work/f'{a.mode}.npz'),
        sources={f:digest(HERE/f) for f in ['packed.py','boundary.py','port.cu','circuit.py','compact.py','compact.cu']},
        legacy_runner=digest(p.__file__),support=installed[0][1],count_by_pf=np.bincount(k[send],minlength=14).tolist(),
        fixed_laws=digest(a.out/'laws14.json') if fit else None)
    (a.out/(a.mode+'_run.json')).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('work','raw','root','out','control','frozen'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--mode',choices=['exact','quad'],required=True)
    run(ap.parse_args())
