"""Batched development screen only. Always confirm on the actual shortened graph.

For each row the runtime length scales cable area and half-edge resistance.
A high-resistance extra CV isolates unused columns. This trick is confined to
screening; it is not used for timing or acceptance of the reduced morphology.
"""
import argparse
from pathlib import Path
import validate_gpu as gpu
from reduced import resistance
from compare import crossings
from validate_gpu import (np,jnp,jax,bs,sparse_kinetics,cable,low_memory,painted_hh,
                         st,model_v1,setup,bank,layout,PROBES,LABELS,time,json)
from simulate_trial import integrate,sha
from compare import compare
from network import u

MODELS=['ref','cut21','cut29','cut37','cut44',
        'taper13x6','taper13x12','taper17x8','taper18x12','taper21x8','taper21x12',
        'taper23x7','taper23x11','taper25x6','taper25x10','taper27x8','taper27x12',
        'taper29x7','taper29x11','taper31x7','taper31x11','taper33x5','taper33x9',
        'taper35x5','taper35x9','taper37x5','taper37x9','taper39x5','taper41x4',
        'taper43x4','taper45x3']


def adjust(gr,n):
    gpu.active_support(gr)
    geom=gr._runtime.geometry
    lengths=geom['length']
    ra=geom['Ra']
    scale=np.ones(lengths.value.shape)
    assert scale.shape==(len(MODELS)*n,64)
    isolation=np.ones_like(scale)
    for i,m in enumerate(MODELS):
        w=layout(m)
        a=slice(i*n,i*n+n)
        scale[a,14:14+len(w)]=w
        isolation[a,14:14+len(w)]=resistance(m)
        if len(w)<50:
            isolation[a,14+len(w)]=1.e12
    lengths.value=lengths.value*jnp.asarray(scale)
    ra.value=ra.value*jnp.asarray(isolation)
    gr._runtime.dhs_source=None
    gr._runtime.dhs_static_cache=None
    test=gr._runtime.current_cable().area.to_decimal(u.um**2)
    np.testing.assert_allclose(np.array(test)/np.asarray(test)[0],scale,atol=1.e-10)
    print('prepared padded screen',n,len(MODELS),flush=True)


def run(path,subset=False):
    start=time.perf_counter()
    dt=.025
    rows,duration=bank('dev')
    if subset:
        rows=[rows[i] for i in (0,2,3,4,7,21)]
    n=len(rows)
    print('dev only',n*len(MODELS),flush=True)
    with model_v1.profile():
        net,cell=setup('ref',rows*len(MODELS),dt,duration)
        prepare=net.prepare_run
        def wrap(*a,**kw):
            prepare(*a,**kw)
            adjust(cell,n)
        net.prepare_run=wrap
        print('built',time.perf_counter()-start,flush=True)
        data,secs=integrate(net,cell,dt,duration,round(10./dt))
    path.mkdir(exist_ok=True,parents=True)
    print('simulated',time.perf_counter()-start,flush=True)
    x=data[:,:n]
    base=dict(cases=rows,dt_ms=dt,duration_ms=duration,labels=LABELS+['ca'+str(i) for i in range(4)],
        input_sha256=sha(json.dumps(rows,sort_keys=True).encode()),device=jax.devices()[0].device_kind,
        braincell=__import__('braincell').__version__,
        jax=jax.__version__,receptor_rows=int(net.connections.n_rows),sources={},scan_seconds=secs)
    summary={}
    for i,m in enumerate(MODELS):
        y=data[:,i*n:(i+1)*n]
        info=dict(base,model=m,n_cv=14+len(layout(m)),traces_sha256=sha(np.ascontiguousarray(y)))
        if i==0:ref=info
        if m in ('ref','cut21','taper13x6'):
            np.save(path/f'check_{m}.npy',y)
        r=compare(ref,info,x,y,m,path)
        j=next(i for i,row in enumerate(rows) if row['name']=='step10')
        r['step10_pf250_ms']=crossings(y[:,j,[20]],dt,-20.)[0][1].tolist()
        for field in ('reference_warm_block_s','trial_warm_block_s','warm_ratio'):
            r.pop(field)
        summary[m]=r
    (path/'screen.json').write_text(json.dumps(dict(scope='Padded cable, development only',
            models=summary),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--variant',choices=['grid','impedance','final'],default='grid')
    p.add_argument('--models',nargs='*')
    a=p.parse_args()
    bs.environ.set(precision=64)
    sparse_kinetics.install(extended=True)
    low_memory.install()
    painted_hh.cell_module.ind_exp_euler_step=painted_hh.step
    cable.register()
    st._solve_dhs_voltage_system=gpu.thin
    if a.variant=='impedance':
        families=['19x12','23x11','25x10','27x12','31x11','35x9','37x9','41x6','45x4','48x1']
        factors=[5000,6500,7500,8000,8500,9000,9250,9500,9750,9900,10000,
                 10100,10250,10500,10750,11000,11500,12000,13000,14500,17000]
        MODELS=['ref']+[f'taper{km}R{r}' for km in families for r in factors]
    if a.models:MODELS=['ref']+a.models
    run(a.out,subset=a.variant=='impedance')
