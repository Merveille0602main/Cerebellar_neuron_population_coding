"""Integration checks for every paired external schedule and a real subset of stimulus contacts."""
from pathlib import Path
import numpy as np
import json
import network, model_v1
import brainstate as bs
from protocol import MF,GL,GRC,GOC,SEEDS,SEED,BURST_IDS,BURST_MS,DT,STEPS,plan,token,pairs,ids_for
from network import layer

def main():
    bs.environ.set(precision=64)
    old=layer._pilot_populations
    def sample(contacts):
        ids=old(contacts)
        a,b=contacts['mossy_to_glomerulus'].cells.T
        target=b[np.isin(a,BURST_IDS)]
        gl,gr=contacts['glomerulus_to_granule'].cells.T
        selected=np.unique(gr[np.isin(gl,target)])[:5]
        ids[GRC]=np.union1d(ids[GRC],selected)
        ids[GOC]=ids_for(GOC)
        ids[GL]=np.union1d(ids[GL],gl[np.isin(gr,selected)])
        ids[MF]=np.union1d(ids[MF],a[np.isin(b,ids[GL])])
        return ids
    layer._pilot_populations=sample
    try:
        with model_v1.profile() as (make,load):
            net,ids,meta=make('no_gap',mini=True)
            expected=meta['receptor_rows']+meta['extra_stimulus_receivers']+36
            assert net.connections.n_rows==expected
            print('Induced subset',meta['neurons'],'all rows',expected,flush=True)
            delays={}
            for r in layer.ROUTES:
                for m in r.mechanisms:
                    suffix='nmda' if 'NMDA' in m.__name__ else 'gaba' if 'GABA' in m.__name__ else 'ampa'
                    key=r.name+'_'+suffix
                    delay=np.array(net.connections[(r.post,key)].delay.to_decimal(network.u.ms))
                    steps=np.rint(delay/DT)
                    np.testing.assert_allclose(delay,steps*DT,atol=1.e-12,rtol=0.)
                    want=0 if r.pre==GL else (41 if r.name=='golgi_to_golgi' else 40)
                    if not np.all(steps==want):raise ValueError((key,np.unique(steps),want))
                    delays[key]=want
            print('Delivery ticks',delays,flush=True)
            if not meta['extra_stimulus_receivers']:raise ValueError('No stimulation')
            sequences=[(SEED,False)]+[(i,True) for i in SEEDS]
            for seed,stim in sequences:
                m,d,info=load(net,ids,seed,stim,archived_rest=not stim)
                if info['mf_hash']!=token(plan(seed,stim,ids[MF],archived_rest=not stim)):raise ValueError('MF mismatch')
                print('matched',seed,stim,info['mf_hash'][:10],flush=True)
            assert len(net.populations[GOC].cell.synapses['initializer_ampa_pf'])==36
            output=dict(members=meta['neurons'],rows=expected,delivery_ticks=delays,
                        active_initialization_sites=36,schedules_checked=len(sequences))
            stored=json.loads((Path(__file__).parent/'results'/'input_check.json').read_bytes())
            if stored != json.loads(json.dumps(output)):
                raise ValueError('New circuit differs from the archived input check')
    finally:
        layer._pilot_populations=old


if __name__=='__main__':main()
