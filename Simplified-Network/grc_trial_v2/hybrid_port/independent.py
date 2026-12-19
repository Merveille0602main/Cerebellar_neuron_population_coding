"""Fixed, out-of-archive schedules for falsification, independent of fit and development.
Each paired stimulus uses exactly the same excitatory schedule.
"""
from pathlib import Path
from unittest.mock import patch
import numpy as np
import argparse

SEEDS={'novel':79643215,'long':16498653,'reserve':17863611}
DT=.025
def bank(which):
    rng=np.random.default_rng(SEEDS[which])
    duration=1200. if which=='long' else 300.
    n={'novel':32,'long':8,'reserve':40}[which]
    def times(hz):
        r=[]
        u=0.
        while u<duration:
            u+=rng.exponential(1000./hz)
            k=round(u/DT)
            if 0<k<round(duration/DT):r.append(k)
        return (np.unique(r)*DT).tolist()
    def add(name,kind,exc=(),inh=(),burst=(),clamp=()):
        cs.append(dict(name=name,kind=kind,exc=exc,inh=inh,burst=burst,clamp=clamp))
    cs=[]
    add(which+'_blank','control')
    # Staggered sustained drive, rheobase region, and an interrupted train.
    amps=[5.35,6.15,6.85,8.2,10.7,15.5,24.5,42.75] if which!='long' else [6.8,12.]
    for j,amp in enumerate(amps):
        add(f'{which}_step_{j}','step',clamp=[(45.,duration-95.,amp),(duration*.5,12.,-amp)])
    offsets=np.asarray([104.,108.,112.,118.,124.])
    for i in range(n):
        exc=[times([4.,8.,16.,4.][(i//4)%4]) for _ in range(4)]
        inh=[times(7.+(i//4)%3*6.) for _ in range(4)]
        burst=[[] for _ in range(4)]
        for offset in range(0,int(duration-145),200):
            for claw in rng.permutation(4)[:1+i%4]:
                arr=offset+offsets+rng.uniform(-1.5,1.5,len(offsets))
                burst[claw].extend((np.rint(arr/DT)*DT).tolist())
            for claw in range(4):
                arr=offset+np.array([105.,115.,125.])+[-6.,-2.,.5,4.][(i//4)%4]+rng.uniform(-2.,2.,3)
                inh[claw]=sorted(set(inh[claw]+(np.rint(arr/DT)*DT).tolist()))
        for g in [0,1]:
            add(f'{which}_pair{i:02d}_{g}','paired',exc,inh if g else [],burst)
    return cs,duration

def reference(out,banks,dt):
    from free_run import configure
    import validate_gpu as gpu
    import gc
    configure()
    gpu.st._solve_dhs_voltage_system=gpu.thin
    out.mkdir(parents=True,exist_ok=True)
    with patch.object(gpu,'bank',bank):
        for label in banks:
            for step in dt:
                gpu.run('ref',step,out,[label])
                gc.collect()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--banks',nargs='+',choices=SEEDS,default=['novel'])
    p.add_argument('--dt',nargs='+',type=float,default=[.025,.0125])
    a=p.parse_args()
    reference(a.out,a.banks,a.dt)
