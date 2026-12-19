"""Disambiguate gap-junction time discretizations using two isolated capacitors.

Requires the 8.0.2 NEURON interpreter and the exact parallel junction MOD.
One compartment per side, a constant current into side A, no other density
mechanisms. All diagnostic runs start from the same isopotential condition.
"""
from pathlib import Path
import hashlib
import numpy as np
from streams import write_result

HERE=Path(__file__).resolve().parent


def predict(v0,dt_ms,capacity_pf,input_pa,g_ns,n,kind):
    x=np.zeros((n+1,2))
    x[0]=v0
    ratio=dt_ms*g_ns/capacity_pf
    for i in range(n):
        free=x[i]+dt_ms*input_pa/capacity_pf
        if kind=='simultaneous':
            x[i+1]=np.linalg.solve(np.diag(1+ratio)-np.diag(ratio)[:,::-1],free)
        elif kind=='previous_peer':
            x[i+1]=(free+ratio*x[i,::-1])/(1+ratio)
        elif kind=='explicit':
            x[i+1]=free+ratio*(x[i,::-1]-x[i])
        else:raise ValueError(kind)
    return x


def measure():
    import neuron
    from neuron import h
    from go_recurrent import GAP
    mod,=Path('mod').glob('*gap_junction__parallel.mod')
    pc=h.ParallelContext()
    assert pc.nhost()==1
    cells=[h.Section(name='side'+str(i)) for i in range(2)]
    for i,sec in enumerate(cells):
        sec.nseg=1
        sec.cm=1.
        sec.diam=10.
        sec.L=(1000.+500*i)/(np.pi*sec.diam)
        pc.source_var(sec(.5)._ref_v,i,sec=sec)
    links=[getattr(h,GAP)(sec(.5)) for sec in cells]
    for i,m in enumerate(links):
        if m.g!=1000.:raise ValueError('Unexpected default')
        pc.target_var(m,m._ref_vgap,1-i)
    pc.setup_transfer()
    pc.set_maxstep(1.)
    cap=np.array([h.area(.5,sec=s)*s.cm*.01 for s in cells])
    np.testing.assert_allclose(cap,[10.,15.],atol=1.e-9,rtol=0.)
    clamp=h.IClamp(cells[0](.5))
    clamp.delay=0.
    clamp.dur=2.
    clamp.amp=.12
    amps=np.array([clamp.amp*1000,0.])
    h.celsius=32.
    h.secondorder=0
    result={'neuron':neuron.__version__,'capacitance_pF':cap,'injected_pA':amps,'g_nS':1.,
            'mod_sha256':hashlib.sha256(mod.read_bytes()).hexdigest(),'cases':[]}
    for dt in [.025,.0125,.00625]:
        h.dt=dt
        h.finitialize(-65.)
        actual=[]
        mismatch=[]
        for i in range(round(1./dt)+1):
            v=[s(.5).v for s in cells]
            actual.append(v)
            mismatch.extend(abs(m.vgap-v[1-j]) for j,m in enumerate(links))
            if i<round(1./dt):h.fadvance()
        x=np.array(actual)
        tests={}
        for key in ('previous_peer','simultaneous','explicit'):
            y=predict(-65.,dt,cap,amps,1.,len(x)-1,key)
            tests[key]={'max_mV':float(np.max(abs(x-y))),'first_step_mV':y[1],'last_step_mV':y[-1]}
        result['cases'].append(dict(dt_ms=dt,measured_first_mV=x[1],measured_last_mV=x[-1],
              peak_transfer_error_mV=float(max(mismatch)),predictions=tests))
        print(dt,[(k,d['max_mV']) for k,d in tests.items()],flush=True)
    write_result(HERE/'results/mechanism/gap_step.json',result)


if __name__=='__main__':measure()
