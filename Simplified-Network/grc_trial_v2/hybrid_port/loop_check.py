"""Use the original 40 ms feedback test with a dynamic port on all GrCs or on senders."""
import argparse,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import jax.numpy as jnp
from circuit import p,configure,cable,painted,painted_hh,model_v1,bc,jax,GRC,GOC,DT,endpoint,digest
from score_circuit import grade,hits
from save_circuit import ROUTES,IDENTITY
from hybrid import attach,fit_laws,configuration

def run(a):
    configure()
    cable.install()
    a.work.mkdir(exist_ok=True,parents=True)
    a.out.mkdir(exist_ok=True,parents=True)
    fit,hashes=fit_laws(a.laws,DT)
    policies=json.loads(a.frozen.read_text())['policies']
    assert len(policies)==1
    key,policy=next(iter(policies.items()))
    ids,core,readout=p.groups(False)
    members=np.union1d(core,readout)
    send,k=endpoint(members,core)
    mode='hybrid_'+key+('_send' if a.send_only else '_all')
    choices=np.tile(np.array(policy),(len(members),1))
    if a.send_only:choices[~send]=configuration(skips=0)
    with np.load(a.control,allow_pickle=False) as control:
        np.testing.assert_array_equal(members,control['grc'])
        np.testing.assert_array_equal(core,control['core'])
        assert str(control['sha'])==digest(p.__file__) and float(control['dt'])==DT
        assert str(control['braincell'])==bc.__version__ and str(control['jax'])==jax.__version__
        assert str(control['device'])==jax.devices()[0].device_kind
    base=bc.Network.prepare_run
    installed=[]
    def prepare(net,*args,**kw):
        if GRC not in net.populations or GOC not in net.populations:return base(net,*args,**kw)
        gr=net.populations[GRC].cell
        kernel,port=attach(a.root,a.bin,fit,gr,k,choices)
        result=base(net,*args,**kw)
        installed.append((kernel,port,kernel.reset(gr)))
        return result
    with model_v1.profile():
        with (patch.object(bc.Network,'prepare_run',prepare),
              patch.object(painted,'install',lambda net:[]),
              patch.object(painted_hh,'configure',lambda ch:None)):
            net,info,taps=p.build('paired',a.work,False)
        assert len(installed)==1
        runner,port,metadata=installed[0]
        np.testing.assert_array_equal(info['grc'],members)
        info.update(dt=DT,ms=p.MS,braincell=bc.__version__,jax=jax.__version__,
            device=jax.devices()[0].device_kind,sha=digest(p.__file__),port_runner=digest(__file__),
            cut=k,send=send,mode=mode)
        taps['skip']=lambda:port.skip.value.astype(jnp.uint8)
        taps['state_invalid']=lambda:~jnp.all(jnp.isfinite(runner.x.value))
        taps['axial_max']=lambda:jnp.max(jnp.abs(port.axial.value))
        p.integrate(net,info,taps,a.work,mode)
    raw=a.work/f'{mode}.npz'
    summary=grade(a.control,raw)
    data={}
    with np.load(raw,allow_pickle=False) as x:
        assert not x['state_invalid'].any() and x['axial_max'].max()<1e-6
        for r in ROUTES+IDENTITY+('send','skip','cut'):data[r]=x[r]
        for r in ('soma','golgi'):
            for h in (-20,0):data[r+'_'+str(h)]=hits(x[r],h).astype(np.uint8)
        used=x['skip']
        summary.update(usage_senders=float(used[:,send].mean()),usage_readouts=float(used[:,~send].mean()),
            any_sender_prediction=int(np.any(used[:,send],axis=0).sum()),
            active_channels_saved_fraction=float((used*(50-k)).sum()/(used.size*50)),
            axial_error_max_pA=float(x['axial_max'].max()))
    out=a.out/(mode+'.npz')
    np.savez_compressed(out,**data)
    summary.update(raw=digest(raw),control=digest(a.control),events_sha256=digest(out),code=digest(__file__),
        criterion=digest(a.frozen),policy=policy,kernel=metadata,fits=hashes)
    print(mode,summary['all_counts_equal'],summary['all_ticks_equal'],
          summary['usage_senders'],summary['usage_readouts'],summary['continuous_diagnostics'],flush=True)
    (a.out/(mode+'.json')).write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('work','bin','root','out','control','laws','frozen'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--send-only',action='store_true')
    run(ap.parse_args())
