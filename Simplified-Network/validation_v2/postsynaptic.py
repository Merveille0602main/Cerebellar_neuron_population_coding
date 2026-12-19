"""Somatic responses to matched synaptic arrivals on isolated GrC templates."""
import json
from pathlib import Path
import sys

import numpy as np
from trial import SIM
sys.path.append(str(SIM/"assets/braincell"))
import braincell as bc
import brainstate as bs
import brainunit as u
from braincell.filter import LocsetMask
from cerebellar_reproduction.granular_layer import _folded_mapping
from cerebellar_reproduction.paper_granule_cell import PaperGranuleCell

# Each target is a copy with four independent receptor sites on its four claws.
# A source here is an arrival at the synapse. No presynaptic delay or failure.
T0, DT, TEND = 100., .025, 160.
DESIGN = {"quiet": (0,0,0), "single_E": (1,0,0), "single_I": (0,1,0),
          "two_E": (2,0,0), "three_E": (3,0,0), "four_E": (4,0,0),
          "four_I": (0,4,0)}
for e in (1,2,3,4):
    for offset in (-5,0,2,5):
        DESIGN[f"{e}E_I{offset:+}"] = (e,1,offset)


def measure():
    net=bc.Network("clamps_off")
    model=PaperGranuleCell(temperature_celsius=32.,v_init_mV=-65.,pop_size=(len(DESIGN),),
                           name="granule_cell",fold_pf=True).build()
    cell=model.cell
    mapping=_folded_mapping(SIM/"data/morphologies.hdf5",model.morpho)
    kinds=[("E",121,["GrCAMPA2020","GrCNMDA2020"]),("I",120,["GrCGABA2020"])]
    for tag,segment,names in kinds:
        locs=[mapping.location(segment+9*i) for i in range(4)]
        mask=LocsetMask.from_columns([s.branch_id for s in locs],[s.x for s in locs])
        cell.place(mask,*(bc.mech.Synapse(name,name=name,temperature_celsius=32.) for name in names))
    cell.soma.record("soma",bc.observe.state("v"))
    post=net.add_population("grc",cell)
    for tag,_,names in kinds:
        rows=[]
        for ne,ni,offset in DESIGN.values():
            count,t=(ne,T0) if tag=="E" else (ni,T0+offset)
            rows.extend(np.array([t] if j<count else [],dtype=float)*u.ms for j in range(4))
        pre=net.add_population(tag,bc.EventSequence.from_times(rows))
        for name in names:
            receptors=post.synapses[name]
            np.testing.assert_array_equal(receptors.population_index,np.repeat(np.arange(len(DESIGN)),4))
            net.connect("arrive_"+name,source=pre.event_outputs["event"],synapse=receptors,delay=0.*u.ms)
    result=net.run(dt=DT*u.ms,duration=TEND*u.ms)
    t=np.asarray(result.time.to_decimal(u.ms))
    v=np.asarray(result.samples["grc"]["soma"].values.to_decimal(u.mV)).reshape(len(t),len(DESIGN))
    assert v.dtype==np.float64 and np.isfinite(v).all()
    np.testing.assert_allclose(t,np.arange(len(t))*DT,atol=1e-8,rtol=0)
    np.testing.assert_allclose(v[t<T0-5]-v[t<T0-5,:1],0,atol=1e-7,rtol=0)
    rows={}
    for j,(name,(ne,ni,offset)) in enumerate(DESIGN.items()):
        start=T0+min(0,offset)
        y=v[:,j]
        crossing=t[1:][(y[:-1]<0)&(y[1:]>=0)]
        if np.any(crossing<start):
            raise ValueError("Pre-stimulation spike")
        region=t>=T0
        d=y[region]-v[region,0]
        record=dict(excited_claws=ne,inhibited_claws=ni,inhibitory_offset_ms=offset if ni else None,
                    baseline_mV=float(y[round(start/DT)]),spikes=len(crossing),
                    first_crossing_ms_from_excitation=float(crossing[0]-T0) if len(crossing) else None)
        if not len(crossing):
            record.update(max_delta_mV=float(d.max()),min_delta_mV=float(d.min()),
                          t_max_ms=float(DT*d.argmax()),t_min_ms=float(DT*d.argmin()))
        rows[name]=record
    out=dict(braincell=bc.__version__,temperature_C=32,dt_ms=DT,fold_pf=True,
             scope="Matched isolated GrCs. Direct synaptic arrivals, no tonic current, current injection or failures. "
                   "Subtract quiet template point-by-point in the 60 ms following nominal excitation. "
                   "Inhibition starts on first claw, E and I share it in paired trials. "
                   "Spike times use first sample at or above 0 mV. Do not count action potentials as EPSPs.",
             arrivals_ms=T0,responses=rows)
    np.savez_compressed(Path(__file__).with_suffix(".npz"),time_ms=t,soma_mV=v,conditions=list(DESIGN))
    Path(__file__).with_suffix(".json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(rows["single_E"],rows["single_I"],flush=True)


if __name__=="__main__":
    with bs.environ.context(precision=64):
        measure()
