"""Use the available local current and conductance as causal gate summaries."""
import argparse,json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import rates
from free_run import configure
from packed import bs,u,np,jnp,digest
from boundary import HistoryPort,Port
from compact import Compact
from profile_check import check


class LocalPort(HistoryPort):
    def __init__(self,path,gr,dt,fit,model_index,keep,monitor=False):
        Port.__init__(self,path,keep,dt,monitor=monitor)
        assert fit['dt']==dt
        self.gr=gr
        self.index=np.asarray(model_index,np.int32)
        models=[{}]+fit['variants']
        assert np.array_equal([models[i]['keep'] for i in self.index if i],self.keep[self.index!=0])
        self.use=jnp.asarray(self.index!=0,jnp.float64)
        self.sensors=np.array(fit['filters'],float)[:,0].astype(np.int32)
        self.decay=jnp.exp(-dt/jnp.maximum(1.e-8,jnp.asarray(fit['tau'])))
        self.history=bs.ShortTermState(jnp.zeros((len(self.index),len(self.sensors)),jnp.float64))
        def field(key,init=0.):
            return jnp.asarray([x.get(key,init) for x in models])[self.index]
        self.inputs=field('baseline',[-65.,0.,0.])
        self.limit=field('amplitude_limit_pA')
        self.terms=np.array(models[1]['pairs'],np.int32).T
        if any(x['pairs']!=models[1]['pairs'] for x in models[1:]):raise ValueError('Inconsistent features')
        self.coef=field('coef',[0.]*self.terms.shape[1])
        self.direct=field('direct')
        self.bias=field('bias')

    def parameters(self,src,shape):
        n=len(self.keep)
        ix=np.arange(n)
        cv=13+self.keep
        row=src.dynamic_rows_np[cv]
        cap=(src.row_capacitance_uF*u.uF).to_decimal(u.pF)
        scale=self.dt/jnp.broadcast_to(cap,shape)[ix,row]
        old=self.gr.V.value.to_decimal(u.mV)[ix,cv]
        slope=self.owner.a.value[cv,ix]
        rate=slope*old+self.owner.b.value[cv,ix]
        z=(jnp.stack([old,slope,rate],axis=1)-self.inputs)/jnp.array([100.,10.,500.])
        mem=self.decay*self.history.value+(1.-self.decay)*z[:,self.sensors]
        self.history.value=mem
        x=jnp.concatenate((mem,jnp.ones((n,1))),axis=1)
        a,b=self.terms
        correction=self.bias+jnp.sum(self.coef*(x[:,a]*x[:,b]),axis=1)
        correction=jnp.clip(correction,-self.limit,self.limit)
        return jnp.stack([self.use,scale*self.direct,scale*(correction-self.direct*old)])


class Solver(Compact):
    def attach(self,gr):
        self.boundary.owner=self
        return super().attach(gr)

    def reset(self,gr):
        print('profile fields',check(gr),flush=True)
        return super().reset(gr)


def run(a):
    dt=a.dt
    info=json.loads(a.frozen.read_text())
    labels=a.models
    assert set(labels)<=set(r['kind'] for r in info['variants'])
    info['variants']=[r for r in info['variants'] if r['kind'] in labels and r['keep'] in a.keep]
    assert len(info['variants'])==len(labels)*len(a.keep)
    a.out.mkdir(exist_ok=True,parents=True)
    a.endpoints=[r['keep'] for r in info['variants']]
    configure()
    with (patch.object(rates,'HistoryPort',LocalPort),patch.object(rates,'Forward',Solver),
          patch.object(rates,'get_laws',lambda *args:(info,digest(a.frozen)))):
        rates.run(a,dt)
    m=a.out/f'{a.law}_{dt}.json'
    d=json.loads(m.read_text())
    d['coefficients']='Local ionic rate, current derivative and voltage. No observation beyond the last retained site. Fitted on dev only.'
    d['scripts'].update({k:digest(Path(__file__).with_name(k)) for k in ('compact.py','compact.cu','local_port.py','learn_local.py','profile_check.py')})
    m.write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','out','frozen'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--dt',type=float,default=.025)
    p.add_argument('--keep',type=int,nargs='+',default=[0,3,6,9,13])
    p.add_argument('--models',nargs='+',default=['linear','bilinear','charge','light'])
    p.add_argument('--banks',nargs='+',default=['dev'])
    p.add_argument('--law',default='localdev')
    run(p.parse_args())
