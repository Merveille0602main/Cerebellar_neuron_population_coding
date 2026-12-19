"""Compare the optimized mixed port with a previously verified physical control on the quiet-lead stress input."""
from pathlib import Path
from unittest.mock import patch
import argparse,json
import numpy as np
import jax.numpy as jnp
from quiet_loop import (p,configure,cable,painted,painted_hh,model_v1,bc,jax,GRC,GOC,DT,
    endpoint,digest,grade,hits,ROUTES,IDENTITY,schedule,schedule_hash)
from optimized import MixedRecording
import quiet_loop

def main(a):
    configure()
    cable.install()
    a.work.mkdir(exist_ok=True,parents=True)
    a.out.mkdir(exist_ok=True,parents=True)
    control=a.work/'quiet_port.npz'
    old=json.loads((a.out/'quiet_port.json').read_text())
    ids,core,out=p.groups(False)
    members=np.union1d(core,out)
    send,k=endpoint(members,core)
    assert p.N==1600 and p.MS==40 and p.BLOCK==400
    assert old['drive']==schedule_hash(ids) and old['script']==digest(quiet_loop.__file__)
    assert old['raw']==digest(control)
    base=bc.Network.prepare_run
    installed=[]
    def prepare(net,*args,**kwargs):
        if GRC not in net.populations or GOC not in net.populations:return base(net,*args,**kwargs)
        handle=MixedRecording(net,a.root,a.bin,a.laws,DT,k)
        result=base(net,*args,**kwargs)
        installed.append((handle,handle.after_prepare()))
        return result

    key='quiet_fast'
    with model_v1.profile():
        with (patch.object(bc.Network,'prepare_run',prepare),patch.object(p,'drive',schedule),
              patch.object(painted,'install',lambda net:[]),patch.object(painted_hh,'configure',lambda ch:None)):
            net,info,taps=p.build('paired',a.work,False)
        assert len(installed)==1
        handle,support=installed[0]
        np.testing.assert_array_equal(info['grc'],members)
        info.update(dt=DT,ms=p.MS,braincell=bc.__version__,jax=jax.__version__,device=jax.devices()[0].device_kind,
                    sha=digest(p.__file__),port_runner=digest(__file__),cut=k,send=send,mode=key,drive_sha=old['drive'])
        taps['invalid']=lambda:~jnp.all(jnp.isfinite(handle.kernel.x.value))
        taps['skip']=lambda:handle.port.skip.value.astype(jnp.uint8)
        taps['axial_max']=lambda:jnp.max(jnp.abs(handle.port.axial.value))
        oldscan=p.bs.transform.scan
        traces=[]
        def loop(fn,*args,**kwargs):
            if fn.__module__==p.__name__ and fn.__name__=='advance':
                kwargs['unroll']=3
                traces.append(True)
            return oldscan(fn,*args,**kwargs)
        # Change only the tracing of the outer 400-step blocks, preserving the original split-test function.
        with patch.object(p.bs.transform,'scan',loop):
            p.integrate(net,info,taps,a.work,key)
        assert traces
    raw=a.work/(key+'.npz')
    target=a.out/(key+'.npz')
    data={}
    with np.load(raw,allow_pickle=False) as z:
        assert not z['invalid'].any() and z['axial_max'].max()<1e-6
        for r in ROUTES+IDENTITY+('send','cut','skip'):data[r]=z[r]
        for r in ('soma','golgi'):
            for h in (-20,0):data[r+'_'+str(h)]=hits(z[r],h).astype(np.uint8)
    np.savez_compressed(target,**data)
    result=grade(control,raw)
    used=data['skip'].astype(bool)
    event=data['soma_-20'][:,send].astype(bool)
    after=event&~used[:,send]&(np.cumsum(used[:,send],axis=0)>0)
    did=used[:,send].any(axis=0)
    lead=13*p.STEPS
    with np.load(a.out/'quiet_hybrid.npz',allow_pickle=False) as baseline:
        using_same_decisions=bool(np.array_equal(data['skip'],baseline['skip']))
    summary=dict(arm=key,drive=old['drive'],raw=digest(raw),dt=DT,duration=p.MS,script=old['script'],control=digest(control),
        code=digest(__file__),solver=support,unroll_trace_count=len(traces),events_sha256=digest(target),comparison=result,
        any_sender_prediction=int(did.sum()),predicted_then_spiked=int(after.any(axis=0).sum()),
        usage_senders=float(used[:,send].mean()),usage_pre=float(used[:lead,send].mean()),
        usage_after=float(used[lead:,send].mean()),usage_readouts=float(used[:,~send].mean()),
        same_trigger_history=using_same_decisions)
    print('fast closed',result['all_counts_equal'],result['all_ticks_equal'],'switched then spiked',
        summary['predicted_then_spiked'],'identical decisions',using_same_decisions,flush=True)
    (a.out/(key+'.json')).write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('work','bin','root','out','laws'):ap.add_argument('--'+k,type=Path,required=True)
    main(ap.parse_args())
