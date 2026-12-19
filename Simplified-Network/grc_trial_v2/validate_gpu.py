"""Run all three banks in one scan per model/time step on a local NVIDIA GPU.

Set BSB_CABLE_LIBRARY to the compiled bsb_validation/acceleration/tree_kernel.cu.
Works in its own process. No change to the installed runtime or to calibrated_v1.
"""
from simulate_trial import (argparse, Path, HERE, SIM, np, jax, jnp, bs, u,
    time, json, bank, sparse_kinetics, low_memory, model_v1, setup,
    PROBES, LABELS, sha, layout, ROOT)
import cable
import painted
import painted_hh
import intrinsic_v1
from braincell.quad import _staggered as st


def active_support(gr):
    groups=[]
    gates=[]
    for _,wrap in gr._family_channel_nodes():
        node=getattr(wrap,'_channel',wrap)
        if type(node) in painted.ALLOWED:
            groups.append(painted.restrict(node))
        elif isinstance(node,painted_hh.HH):
            gates.append(painted_hh.configure(node))
    if sorted(map(len,groups))!=sorted([1,1,4,7,gr.n_cv-14]):
        raise ValueError('Unexpected support')
    if not gates:raise ValueError('Missing HH gates')
    return dict(markov=groups,hh=gates)


def thin(source,numeric,target_shape,*,rhs=None):
    # Only installed in this isolated GrC scan. No GoC goes through this path.
    n=source.n_point+1
    if numeric.lowers.size!=n or numeric.uppers.size!=n:
        # A vectorized clamp can produce one set of coefficients per row.
        # Preserve all rows through the calibrated general Hines solver.
        return cable.cable(source,numeric,target_shape,rhs=rhs)
    pack=cable.pack_thin(source.edges_np,source.level_offsets_np,n)
    b=numeric.solves if rhs is None else rhs
    v=cable.thin(u.get_mantissa(numeric.diags),b.to_decimal(u.mV),
                 u.get_mantissa(numeric.lowers),u.get_mantissa(numeric.uppers),pack)
    return st._restore_point_voltage(v*u.mV,point_id_to_row=source.point_id_to_row_np,
                                     target_shape=target_shape)


def run(m,dt,work,banks):
    begin=time.perf_counter()
    groups={k:bank(k) for k in banks}
    cs=sum((rows for rows,_ in groups.values()),[])
    duration=max(end for _,end in groups.values())
    block=round(10./dt)
    print(m,dt,'batch',len(cs),flush=True)
    with model_v1.profile():
        net,gr=setup(m,cs,dt,duration)
        print('built',time.perf_counter()-begin,flush=True)
        net.prepare_run(dt=dt*u.ms)
        support=active_support(gr)
        ca=dict(gr._family_ion_nodes())[('ion_channels','ca')]
        ix=np.array(PROBES)
        def read():
            return jnp.concatenate([gr.V.value.to_decimal(u.mV)[:,ix],
                                    ca.Ci.value.to_decimal(u.mM)[:,1:5]],axis=-1)

        @bs.transform.jit
        def stepper(ts):
            def tick(c,t):
                gr._set_current_time(t*u.ms)
                net.update()
                invalid=~(jnp.all(jnp.isfinite(gr.V.value.to_decimal(u.mV))) &
                          jnp.all(jnp.isfinite(ca.Ci.value.to_decimal(u.mM))))
                return c,(read(),invalid)
            return bs.transform.scan(tick,(),ts)
        print('prepared',time.perf_counter()-begin,flush=True)
        offsets={}
        arrays={}
        start=0
        for k,(rows,end) in groups.items():
            offsets[k]=slice(start,start+len(rows))
            arr=np.lib.format.open_memmap(work/f'{k}_{dt}_{m}.npy',mode='w+',dtype=np.float64,
                    shape=(round(end/dt)+1,len(rows),len(LABELS)+4))
            arr[0]=np.asarray(read())[offsets[k]]
            arrays[k]=arr
            start+=len(rows)
        times=[]
        for t in range(0,round(duration/dt),block):
            grid=jnp.asarray((np.arange(block)+t)*dt,dtype=jnp.float64)
            tic=time.perf_counter()
            _,(v,invalid)=jax.block_until_ready(stepper(grid))
            times.append(time.perf_counter()-tic)
            if v.dtype!=jnp.float64 or bool(np.asarray(invalid).any()):
                raise ValueError('Invalid state')
            vv=np.asarray(v)
            for k,arr in arrays.items():
                if t+1 < len(arr):
                    arr[t+1:t+block+1]=vv[:,offsets[k]]
            if t<2*block or (t//block+1)%5==0:
                print(m,dt,'through',(t+block)*dt,'last block s',round(times[-1],4),flush=True)
        assert abs(float(gr.current_time.to_decimal(u.ms))-duration)<1.e-5
        wall=time.perf_counter()-begin
        for k,arr in arrays.items():
            arr.flush()
            rows,end=groups[k]
            info=dict(model=m,cases=rows,labels=LABELS+['ca'+str(j) for j in range(4)],
                n_cv=int(gr.n_cv),width_units=layout(m).tolist(),duration_ms=end,dt_ms=dt,
                block_steps=block,receptor_rows=int(net.connections.n_rows),scan_seconds=times,
                wall_seconds=wall,device=jax.devices()[0].device_kind,braincell=__import__('braincell').__version__,
                jax=jax.__version__,input_sha256=sha(json.dumps(rows,sort_keys=True).encode()),
                traces_sha256=sha(arr),joint_banks=banks,total_cases=len(cs),gate_support=support,
                timing_note='Scan times, runtime and receptor rows are for the joint batch. Omit first two blocks.',
                sources={p.name:sha(p.read_bytes()) for p in (Path(__file__), HERE/'simulate_trial.py',
                    HERE/'reduced.py',HERE/'archive_cases.py',HERE/'challenges.py',
                    SIM/'bsb_validation/dbbs_candidate.py',SIM/'calibrated_v1/model_v1.py',
                    SIM/'bsb_validation/acceleration/tree_kernel.cu',
                    ROOT/'src/cerebellar_reproduction/paper_granule_cell.py',
                    ROOT/'src/cerebellar_reproduction/paper_synapses.py')})
            (work/f'{k}_{dt}_{m}.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print('finished',m,dt,round(wall,2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--models',nargs='+',required=True)
    p.add_argument('--dt',type=float,nargs='+',default=[.025,.0125])
    p.add_argument('--banks',nargs='+',default=['dev','challenge','archive'])
    p.add_argument('--work',type=Path,required=True)
    a=p.parse_args()
    a.work.mkdir(exist_ok=True,parents=True)
    bs.environ.set(precision=64)
    assert jax.default_backend()=='gpu'
    sparse_kinetics.install(extended=True)
    low_memory.install()
    intrinsic_v1.install()
    painted_hh.step_dense=painted_hh.cell_module.ind_exp_euler_step
    painted_hh.cell_module.ind_exp_euler_step=painted_hh.step
    cable.register()
    st._solve_dhs_voltage_system=thin
    for dt in a.dt:
        for m in a.models:
            run(m,dt,a.work,a.banks)
            import gc
            gc.collect()
