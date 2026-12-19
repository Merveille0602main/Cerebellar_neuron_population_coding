"""Rebuild the GoC network during the first 200 ms of the oscillation runs.

There is no external stimulation or granule discharge in that window.
Neither the GABA release times nor the membrane potential are replayed.
Only 70 original Golgi cells are required. Parallel gap variables are wired
to their actual partners, using NEURON's fixed-step transfer machinery.
"""
from pathlib import Path
from collections import Counter
import argparse,hashlib,time
import numpy as np
import neuron
from neuron import h
from go_volley import GABA,PARAMS,DELAY,cell
from historical_goc import DT
from streams import write_result
from go_trace import compare

GAP='glia__dbbs_mod_collection__gap_junction__parallel'


def inhibition(cells,chem):
    pre,post=chem['links'].T
    groups=Counter(zip(pre,chem['axon'],post,chem['dend']))
    assert sum(groups.values())==181476
    receptors=[]
    for (i,a,j,d),count in groups.items():
        receptor=getattr(h,GABA)(cells[j].dend[d](.5))
        for k,v in PARAMS.items():setattr(receptor,k,v)
        assert receptor.gmaxA1==918.807
        receptor.gmax_factor=count
        src=cells[i].axon[a]
        n=h.NetCon(src(.5)._ref_v,receptor,sec=src)
        n.delay=DELAY
        n.threshold=-20.
        n.weight[0]=1.
        receptors.append((receptor,n))
    return receptors


def couple(pc,cells,physical,kind):
    if kind=='none':return [],0
    src={}
    recv=[]
    for cells_id,ds,xx in zip(physical['members'],physical['gap_dend'],physical['gap_x']):
        for i in [0,1]:
            ends=[]
            for k in [i,1-i]:
                sec=cells[cells_id[k]].dend[ds[k]]
                x=.5 if kind=='center' else float(xx[k])
                seg=min(int(sec.nseg*x),sec.nseg-1)
                ends.append(((int(cells_id[k]),int(ds[k]),seg),sec,sec((seg+.5)/sec.nseg)))
            (ix,sec,from_seg),(_,dest,to_seg)=ends
            if ix not in src:
                src[ix]=len(src)+1
                pc.source_var(from_seg._ref_v,src[ix],sec=sec)
            g=getattr(h,GAP)(to_seg)
            assert g.g==1000.
            pc.target_var(g,g._ref_vgap,src[ix])
            recv.append((g,from_seg))
    if len(recv)!=2082:raise ValueError(len(recv))
    pc.setup_transfer()
    return recv,len(src)


def run(root,kind,end,out):
    wall=time.monotonic()
    with np.load(root/'go_contact.npz') as d:chem=dict(d)
    with np.load(root/'go_gap.npz') as d:physical=dict(d)
    assert np.array_equal(chem['voltages'],physical['no_gap'][:,:3601])
    reference=physical['no_gap' if kind=='none' else 'control'][:,:end*40+1]
    pc=h.ParallelContext()
    if pc.nhost()!=1:raise ValueError('Use one independent host per test')
    cells=[cell(root) for _ in range(70)]
    assert len(list(h.allsec()))==70*227
    print('constructed',len(cells),'cells',round(time.monotonic()-wall,2),flush=True)
    syns=inhibition(cells,chem)
    gaps,ng=couple(pc,cells,physical,kind)
    print('chemical groups',len(syns),'gap endpoints',len(gaps),'sources',ng,flush=True)
    soma=[h.Vector().record(m.soma[0](.5)._ref_v) for m in cells]
    pc.set_maxstep(1.)
    h.finitialize(-65.)
    if gaps:
        assert all(abs(g.vgap+65.)<1.e-8 for g,src in gaps)
    for ms in range(1,end+1):
        for _ in range(40):h.fadvance()
        if ms in (1,20,28,30,35,60,90,100,150,end):
            now=np.array([v[-1] for v in soma])
            if gaps:
                max_transfer=max(abs(g.vgap-src.v) for g,src in gaps)
                if max_transfer>1.e-8:raise RuntimeError(('voltage transfer',max_transfer))
            print(ms,'ms   MAE',float(abs(now-reference[:,ms*40]).mean()),'elapsed',round(time.monotonic()-wall,2),flush=True)
    v=np.array([np.array(a).copy() for a in soma])
    record=dict(neuron=neuron.__version__,method='closed_loop',gap_location=kind,dt_ms=DT,temperature_C=32.,
                end_ms=end,n_cells=70,segments_per_cell=317,chemical_contacts=181476,chemical_groups=len(syns),
                transmitter='axonal_section_center',threshold_mV=-20.,delay_ms=DELAY,postsynaptic='dendrite_section_center',
                gmax_pS=918.807,gap_pS=1000. if gaps else 0.,gap_endpoints=len(gaps),gap_sources=ng,
                wall_s=time.monotonic()-wall,
                source_sha256={k:hashlib.sha256((root/k).read_bytes()).hexdigest() for k in ['go_gap.npz','go_contact.npz']},
                **compare(v,reference))
    print('Events',record['same_tick'],record['model_events'],record['reference_events'],flush=True)
    write_result(out.with_suffix('.json'),record)
    np.savez_compressed(out.with_suffix('.npz'),model=v,author=reference)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--gap',choices=['none','center','arc'],required=True)
    p.add_argument('--end',type=int,choices=[35,90,200],default=200)
    a=p.parse_args()
    run(a.root,a.gap,a.end,a.out)
