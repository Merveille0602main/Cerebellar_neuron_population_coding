"""Read only verified public BSB archive excerpts. The HDF5 inputs stay intact."""
from pathlib import Path
from cohort import *
import h5py,sys
data=Path(sys.argv[1]) if len(sys.argv)>1 else Path('../bsb-experimental-data')
res=dict(ids=EX,display_ms=np.linspace(5500.,6500.,40000)-5500,actual_ms=np.arange(40000)/40)
for arm in ['control','gabazine']:
    name='sensory_burst_'+arm
    file=data/(name+'.hdf5')
    meta=json.loads((REF/'events'/(name+'.json')).read_text())
    assert meta['whole_hash_verified']
    with open(file,'rb') as f:
        digest=hashlib.file_digest(f,'md5').hexdigest()
        assert meta['published_checksum']=='md5:'+digest
    with h5py.File(file,'r') as h:
        ds={int(q.attrs['cell_id']):q for q in h['recorders/granules'].values()}
        assert all(ds[n].shape==(320001,) for n in EX)
        v=np.stack([ds[n][220000:260000] for n in EX],axis=1)
    with np.load(REF/'events'/(name+'.npz')) as z:
        times=z['granule_cell_ms']
        ids=z['granule_cell_ids'][z['granule_cell_index']]
        errors=[]
        for i,num in enumerate(EX):
            ev=np.sort(times[(ids==num)&(times>5500)&(times<6500)])-5500
            crosses=(np.flatnonzero((v[1:,i]>=-20)&(v[:-1,i]<-20))+1)/40
            print(arm,num,'events',ev.round(4),'voltage',crosses,flush=True)
            if len(ev)==len(crosses):
                errors.append(np.max(np.abs(ev-crosses),initial=0.))
        assert len(errors)==4 and max(errors)<.051
    res[arm+'_mV']=v
    res[arm+'_md5']=digest
np.savez_compressed(OUT/'bsb_voltage.npz',**res)
