"""Fresh, independently initialized networks with a quiet lead-in to the same topology.

Both arms share the generated arrival schedule and the native GoC models.
The reference uses the fully explicit physical port. The mixed arm permits
skipping only in eligible GrC tails, including eligible presynaptic cells.
"""
from pathlib import Path
from unittest.mock import patch
import argparse,hashlib,json
import numpy as np
import jax.numpy as jnp
from loop_check import (p,configure,cable,painted,painted_hh,model_v1,bc,jax,GRC,GOC,DT,
    endpoint,digest,grade,hits,ROUTES,IDENTITY,attach,fit_laws)
from forward_only import FixedRecording
SEED=514256
def schedule(ids):
    rng=np.random.default_rng(SEED)
    bg={}
    # Four Hz independent Poisson trains, two broad volleys after the quiet period.
    for i in ids[p.MF]:
        steps=[]
        t=0.
        while True:
            t+=rng.exponential(250.)
            if t>=p.MS:break
            steps.append(int(t/DT))
        bg[i]=np.unique(np.r_[np.array(steps,dtype=int),np.array([13,18])*p.STEPS+rng.integers(0,9,size=2)])
    return bg,np.array([19,23,27,31,35])*p.STEPS

def schedule_hash(ids):
    bg,burst=schedule(ids)
    a=hashlib.sha256()
    for i in sorted(bg):
        a.update(np.r_[i,len(bg[i]),bg[i]].astype('<i8').tobytes())
    a.update(burst.astype('<i8').tobytes())
    return a.hexdigest()

def run(a):
    a.out.mkdir(exist_ok=True,parents=True)
    a.work.mkdir(exist_ok=True,parents=True)
    configure()
    cable.install()
    fit,hashes=fit_laws(a.laws,DT)
    config=json.loads(a.frozen.read_text())
    assert config['solver_sha256']==digest(Path(__file__).with_name('hybrid.py'))
    policy=next(iter(config['policies'].values()))
    ids,core,out=p.groups(False)
    members=np.union1d(core,out)
    send,k=endpoint(members,core)
    assert p.N==1600 and p.MS==40
    inp=schedule_hash(ids)
    base=bc.Network.prepare_run
    installed=[]
    def prepare(net,*args,**kw):
        if GRC not in net.populations or GOC not in net.populations:return base(net,*args,**kw)
        if a.arm=='hybrid':
            gr=net.populations[GRC].cell
            runner,port=attach(a.root,a.bin,fit,gr,k,np.tile(policy,(len(k),1)))
        else:
            wrapper=FixedRecording(net,a.root,DT,last_pf=k)
            runner,port=wrapper.solver,None
        result=base(net,*args,**kw)
        support=runner.reset(gr) if a.arm=='hybrid' else wrapper.after_prepare()
        installed.append((runner,port,support))
        return result
    key='quiet_'+a.arm
    with model_v1.profile():
        with (patch.object(bc.Network,'prepare_run',prepare),patch.object(p,'drive',schedule),
              patch.object(painted,'install',lambda net:[]),patch.object(painted_hh,'configure',lambda ch:None)):
            net,info,taps=p.build('paired',a.work,False)
        assert len(installed)==1
        runner,port,support=installed[0]
        np.testing.assert_array_equal(info['grc'],members)
        info.update(dt=DT,ms=p.MS,braincell=bc.__version__,jax=jax.__version__,device=jax.devices()[0].device_kind,
                    sha=digest(p.__file__),port_runner=digest(__file__),cut=k,send=send,mode=key,drive_sha=inp)
        taps['invalid']=lambda:~jnp.all(jnp.isfinite(runner.x.value))
        if port is not None:
            taps['skip']=lambda:port.skip.value.astype(jnp.uint8)
            taps['axial_max']=lambda:jnp.max(jnp.abs(port.axial.value))
        p.integrate(net,info,taps,a.work,key)
    raw=a.work/(key+'.npz')
    output=a.out/(key+'.npz')
    data={}
    with np.load(raw,allow_pickle=False) as z:
        assert not z['invalid'].any()
        for r in ROUTES+IDENTITY+('send','cut'):data[r]=z[r]
        for r in ('soma','golgi'):
            for h in (-20,0):data[r+'_'+str(h)]=hits(z[r],h).astype(np.uint8)
        if port is not None:
            assert z['axial_max'].max()<1e-6
            data['skip']=z['skip']
    np.savez_compressed(output,**data)
    summary=dict(arm=a.arm,drive=inp,raw=digest(raw),seed=SEED,two_volleys_ms=[13,18],burst_ms=[19,23,27,31,35],
        dt=DT,duration=p.MS,solver=support,script=digest(__file__),events_sha256=digest(output),frozen=digest(a.frozen))
    if a.arm=='hybrid':
        orig=a.work/'quiet_port.npz'
        prev=json.loads((a.out/'quiet_port.json').read_text())
        assert prev['drive']==inp and prev['script']==summary['script'] and prev['raw']==digest(orig)
        result=grade(orig,raw)
        used=data['skip'].astype(bool)
        did=used[:,send].any(axis=0)
        event=data['soma_-20'][:,send].astype(bool)
        lead=13*p.STEPS
        both=used[:lead,send].any(axis=0)&event[lead:].any(axis=0)
        # Count sources that actually returned to the explicit solve before later firing.
        later_explicit=event&~used[:,send]&(np.cumsum(used[:,send],axis=0)>0)
        summary.update(comparison=result,any_sender_prediction=int(did.sum()),
            predicted_then_spiked=int(later_explicit.any(axis=0).sum()),
            predicted_before_13_then_spiked=int(both.sum()),usage_senders=float(used[:,send].mean()),
            usage_pre=float(used[:lead,send].mean()),usage_after=float(used[lead:,send].mean()),
            usage_readouts=float(used[:,~send].mean()))
        print('closed',result['all_counts_equal'],result['all_ticks_equal'],'switched then fired',
              summary['predicted_then_spiked'],'of',send.sum(),'usage',summary['usage_senders'],flush=True)
    (a.out/(key+'.json')).write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('work','bin','root','out','laws','frozen'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--arm',choices=['port','hybrid'],required=True)
    run(ap.parse_args())
