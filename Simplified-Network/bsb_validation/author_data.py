"""Extract only numerical observables from De Schepper et al. public HDF5 files.

Consume an MD5-verified local file where possible. Large author archives can
also be opened read-only via checked HTTP byte ranges. These are explicitly
identified as partial, without claiming the whole-file hash was verified.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import time
import urllib.request
from urllib.parse import quote
import h5py
import numpy as np
from protocol import SIM,GOC,GRC,MF,ids_for

META=SIM/'runs/bsb_reference'
DEST=SIM/'runs/bsb_reference/events'


def descriptor(index,name=None):
    p=META/f'{index}.json'
    if not p.exists():
        with urllib.request.urlopen(f'https://zenodo.org/api/records/{int(index)}',timeout=35) as r:
            m=json.load(r)
    else:
        m=json.loads(p.read_text())
    files=sorted(m['files'],key=lambda f:f['key'])
    if name is None or name.isdigit():
        return files[int(name or '0')]
    return next(f for f in files if f['key']==name)


def download_url(meta,attempt=0):
    """Use only the two official Zenodo endpoints for the same named file."""
    base=meta['links']['self']
    prefix='https://zenodo.org/api/records/'
    if not base.startswith(prefix):raise ValueError('Unexpected archive service')
    record=base[len(prefix):].split('/')[0]
    if not record.isdigit() or Path(meta['key']).name!=meta['key']:
        raise ValueError('Invalid record or file')
    if attempt%2:
        return 'https://zenodo.org/records/'+record+'/files/'+quote(meta['key'],safe='')+'?download=1'
    return base


class Ranges(io.RawIOBase):
    """Bounded HDF5 reads, with locally cached blocks and retry/backoff."""
    def __init__(self,meta,base,mb,limit):
        self.urls=[download_url(meta,i) for i in (0,1)]
        self.total=int(meta['size'])
        self.root=base/'blocks'/meta['checksum'].split(':')[-1]
        self.root.mkdir(exist_ok=True,parents=True)
        self.pos=0
        self.block=mb*1024*1024
        self.got=set()
        self.limit=limit
        self.last=(None,None)

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self,offset,whence=0):
        self.pos=int(offset)+(0,self.pos,self.total)[whence]
        if self.pos<0:
            raise ValueError('Negative file offset')
        return self.pos

    def tell(self):
        return self.pos

    def fetch(self,i):
        if self.last[0]==i:
            return self.last[1]
        start=i*self.block
        stop=min(start+self.block,self.total)
        target=self.root/f'{start}-{stop}'
        self.got.add(i)
        if len(self.got)>self.limit:
            raise IOError('Read limit reached')
        if target.exists() and target.stat().st_size==stop-start:
            data=target.read_bytes()
        else:
            for j in range(7):
                try:
                    req=urllib.request.Request(self.urls[j%2],headers={'Range':f'bytes={start}-{stop-1}'})
                    with urllib.request.urlopen(req,timeout=80) as r:
                        if r.status!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{stop-1}/{self.total}':
                            raise IOError(f'Range mismatch {r.status} {r.headers.get("Content-Range")}')
                        data=r.read(stop-start+1)
                        if len(data)!=stop-start:
                            raise IOError('Truncated data')
                    print(self.root.name[:8],len(self.got),start,stop,flush=True)
                    tmp=target.with_suffix('.tmp')
                    tmp.write_bytes(data)
                    tmp.replace(target)
                    break
                except OSError as e:
                    print(f'attempt {j} failed',e,flush=True)
                    if j==6:
                        raise
                    time.sleep(3*(j+1))
        self.last=(i,data)
        return data

    def readinto(self,b):
        n=min(len(b),self.total-self.pos)
        dest=memoryview(b).cast('B')
        offset=0
        while offset<n:
            i,k=divmod(self.pos,self.block)
            m=min(n-offset,self.block-k)
            dest[offset:offset+m]=self.fetch(i)[k:k+m]
            self.pos+=m
            offset+=m
        return max(0,n)


def data_for(group,i,kind):
    key=str(i)
    if kind==MF and key not in group:
        key=str(float(i))
    ds=group[key]
    if kind!=MF:
        label=ds.attrs['label']
        if isinstance(label,bytes): label=label.decode()
        if int(ds.attrs['cell_id'])!=i or label!=kind:
            raise ValueError(f'Mismatched recorded ID {ds.name}')
    x=np.asarray(ds[()])
    if x.size==0:
        return np.empty(0)
    if x.ndim==2:
        if x.shape[1]!=2 and x.shape[0]==2:
            x=x.T
        if x.shape[1]!=2:
            raise ValueError(f'Unknown layout {x.shape}')
        x=x[:,1]
    if not np.isfinite(x).all() or x.ndim!=1 or np.any(np.diff(x)<0):
        raise ValueError(f'Invalid time sequence in {ds.name}')
    return x.astype(float)


def process(h,mode):
    sp=h['recorders/soma_spikes']
    print('HDF5',list(h),list(h.attrs),list(h['recorders']),flush=True)
    save={}
    cfg={}
    for key,x in h.attrs.items():
        if isinstance(x,(bytes,str)):
            try:
                y=json.loads(x)
            except ValueError:
                continue
            if isinstance(y,dict) and 'simulations' in y:
                cfg=y
    for pop in ((GOC,) if mode=='go' else (GOC,MF,GRC)):
        records=h['recorders/input/background'] if pop==MF else sp
        ids=ids_for(pop)
        trains=[data_for(records,int(i),pop) for i in ids]
        save[pop+'_ms']=np.concatenate(trains)
        save[pop+'_index']=np.repeat(np.arange(len(ids),dtype=np.int32),[len(t) for t in trains])
        save[pop+'_ids']=ids
        print(pop,len(trains),len(save[pop+'_ms']),flush=True)
    return cfg,save


def extract(index,name,mode,cache,mb=1,limit=140):
    d=descriptor(index,name)
    folder=DEST
    folder.mkdir(exist_ok=True,parents=True)
    src=cache/d['key']
    out=folder/(src.stem+('_go' if mode=='go' else ''))
    print(d['key'],flush=True)
    if src.is_file():
        with src.open('rb') as fp:
            if src.stat().st_size!=d['size'] or 'md5:'+hashlib.file_digest(fp,'md5').hexdigest()!=d['checksum']:
                raise ValueError('Author archive hash mismatch')
        path=src
    else:
        path=Ranges(d,cache,mb,limit)
    with h5py.File(path,'r') as h:
        cfg,arrays=process(h,mode)
    meta={'zenodo':index,'file':d['key'],'published_checksum':d['checksum'],
          'whole_hash_verified':path==src,'config':cfg}
    if path!=src:
        meta['block_bytes']=path.block
        meta['used_blocks']=sorted(path.got)
    np.savez_compressed(str(out)+'.npz',**arrays)
    with open(str(out)+'.npz','rb') as fp:
        meta['output_sha256']=hashlib.file_digest(fp,'sha256').hexdigest()
    Path(str(out)+'.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('Saved',out,len(cfg),meta['output_sha256'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('index',type=int)
    p.add_argument('name',nargs='?')
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--mode',choices=['go','all'],default='all')
    p.add_argument('--mb',type=int,default=1)
    p.add_argument('--limit',type=int,default=320)
    a=p.parse_args()
    extract(a.index,a.name,a.mode,a.cache,a.mb,a.limit)
