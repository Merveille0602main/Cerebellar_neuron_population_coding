"""Fixed stress bank. No model output or archive is used to select inputs."""
import numpy as np
SEED = 571826

def cases():
    bank=[]
    def put(name,kind,clamp=(),exc=(),inh=(),burst=()):
        bank.append(dict(name=name,kind=kind,clamp=clamp,exc=exc,inh=inh,burst=burst))
    put("unstimulated","control")
    for p in (-5,2,4,5,6,7,8,9,10,11,12,13,14,16,18,25,35,50,65):
        put(f"long{p}","step",[(35,175,p)])
    rng=np.random.default_rng(SEED)
    for i in range(20):
        # Identical background and excitation in both members of each pair.
        # Times are arrival times, quantized once for BOTH integration grids.
        def events(hz):
            gaps = rng.exponential(1000./hz,64)
            ts = np.cumsum(gaps)
            return np.unique(np.rint(ts[ts<235.]*40.)/40.).tolist()
        background = [events(4.+(i%3)*6.) for _ in range(4)]
        on = rng.permutation(4)[:1+i%4]
        pattern = [[] for _ in range(4)]
        for claw in on:
            jitter = rng.uniform(-1.2,1.2,5)
            pattern[claw] = (np.rint((np.array([105.,109.,113.,119.,125.])+jitter)*40.)/40.).tolist()
        gaba = [sorted(set(events(12.)+[float(t+(-6,-2,0,2,6)[i//4]) for t in (105,115,125)]))
                for _ in range(4)]
        for enabled in (False,True):
            put(f"input{i:02d}_{int(enabled)}","paired",exc=background,
                burst=pattern,inh=gaba if enabled else [])
    return bank
