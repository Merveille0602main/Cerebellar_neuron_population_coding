"""Short memory and timing probe, excluded from biological statistics."""
from network import make
from protocol import DT,STEPS,probe_members
import record, low_memory, sparse_kinetics
import brainstate as bs
import jax
import jax.numpy as jnp
import time, argparse
import numpy as np

if __name__=='__main__':
    import faulthandler
    faulthandler.dump_traceback_later(150,repeat=True)
    p=argparse.ArgumentParser()
    p.add_argument('--bits',type=int,choices=(32,64),default=64)
    p.add_argument('--arm',default='control')
    p.add_argument('--ms',default=1,type=int)
    p.add_argument('--loops',default=3,type=int)
    p.add_argument('--require-5090',action='store_true')
    args=p.parse_args()
    bs.environ.set(precision=args.bits)
    start=time.perf_counter()
    device=jax.devices()[0]
    def log(label):
        stats=device.memory_stats() or {}
        print(label,'time',round(time.perf_counter()-start,3),'GPU bytes',
              stats.get('bytes_in_use'),stats.get('peak_bytes_in_use'),flush=True)
    print(device.device_kind,args.bits,flush=True)
    assert device.platform=='gpu'
    if args.require_5090 and not device.device_kind.endswith('RTX 5090'):
        raise RuntimeError(device.device_kind)
    sparse_kinetics.install(extended=True)
    low_memory.install()
    log('begin')
    net,ids,meta=make(args.arm)
    log('built')
    print(meta['neurons'],meta['receptor_rows'],flush=True)
    n=args.ms*STEPS
    scan=record.recording(net,DT,n,probe_members())
    log('initialized')
    for k in range(args.loops):
        t=time.perf_counter()
        ca,result=scan(jnp.int32(k*n))
        if not np.isfinite(np.asarray(ca)).all() or any(np.any(np.asarray(b)) for m,v,b in result):
            raise ValueError('non-finite state')
        log('scan')
        print('ms/step',1e3*(time.perf_counter()-t)/n,flush=True)
