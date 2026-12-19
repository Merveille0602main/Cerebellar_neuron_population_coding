"""Figure 5 uses the inner, directly innervated GrCs, with unmodified source IDs."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
sys.path.insert(0,str(ROOT/'bsb_validation'))
import protocol as pr
BASE=ROOT/'runs/paired-verification-1218/calibrated-v1-1218a'
REF=ROOT/'runs/bsb_reference'
PAIR=OUT.parent/'paired'
EX=np.array([3074,3114,3851,6002])
ALL=pr.ids_for(pr.GRC)
GLOM,DRIVE,INNER=pr.anatomy()
IN=np.flatnonzero(INNER & (DRIVE>0))
IDS=ALL[IN]
D=DRIVE[IN]
PROBE=np.searchsorted(IDS,EX)
np.testing.assert_array_equal(IDS[PROBE],EX)
np.testing.assert_array_equal(D[PROBE],[1,2,3,4])
np.testing.assert_array_equal(np.bincount(DRIVE[INNER]),[21068,2361,892,164,6])
assert len(GLOM)==87
DT=pr.DT
SEEDS=pr.SEEDS
PULSES=np.array(pr.BURST_MS)-pr.BG

def sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def schedule(seed):
    files=[BASE/arm/f'burst_{seed}/input.json' for arm in ['control','no_grc_gaba']]
    assert files[0].read_bytes()==files[1].read_bytes()
    x=json.loads(files[0].read_text())
    s={int(k):np.asarray(v,np.int32) for k,v in x['mf_ticks'].items()}
    assert pr.token(s)==x['mf_hash']==pr.token(pr.plan(seed,True))
    assert all(np.all((v>=pr.WARM*40)&(v<6500*40)) for v in s.values())
    return s

def connections():
    with np.load(pr.SPEC/'connectivity/glomerulus_to_granule.npz') as z:
        g=z['cell_pairs']
        np.testing.assert_array_equal(g[:,1],np.repeat(ALL,4))
        gl=g[:,0].reshape(-1,4)[IN]
        ends=z['compartment_pairs'][:,1].reshape(-1,4)[IN]
    parent=dict(pr.pairs('mossy_to_glomerulus')[:,::-1])
    mf=np.array([[parent[b] for b in row] for row in gl])
    np.testing.assert_array_equal(np.isin(mf,pr.BURST_IDS).sum(1),D)
    assert np.all(np.sort(ends,axis=1)==[121,130,139,148])
    return mf,ends

def model_trace(arm,seed=318):
    a=BASE/arm
    with np.load(a/'members.npz') as z:
        np.testing.assert_array_equal(z[pr.GRC],ALL)
        obs=ALL[z['probes']]
        cols=[np.flatnonzero(obs==i).item() for i in EX]
    v=[]
    for start in range(5400,6500,100):
        with np.load(a/f'burst_{seed}/block_{start:05d}.npz') as z:
            assert int(z['a'])==start and int(z['every'])==1
            v.append(z['gr_mV'][:,cols])
    return np.concatenate(v)[3999:-1]

def metrics(t,i,n):
    rel=t-6000.
    keep=(rel>0)&(rel<40)
    count=np.bincount(i[keep],minlength=n)
    first=np.full(n,np.inf)
    keep=keep&(rel<20)
    np.minimum.at(first,i[keep],rel[keep])
    first[~np.isfinite(first)]=np.nan
    return count,first
