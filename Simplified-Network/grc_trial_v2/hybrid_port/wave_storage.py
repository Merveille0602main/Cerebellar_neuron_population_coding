"""Lossless per-cut scratch archives. Floating-point values are never rounded.

Store byte-shuffled XORs of the little-endian FP64 bits and a matching baseline.
The original baseline is required for recovery. A full verification decodes the
archive and hashes exactly the restored byte order used by the scorer.
"""
import argparse,hashlib,json,os,sys,zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

def read(p):return json.loads(Path(p).read_text())
def hashfile(path):
    h=hashlib.sha256()
    with path.open('rb') as fp:
        for z in iter(lambda:fp.read(1024*1024),b''):h.update(z)
    return h.hexdigest()
def discard(fp):
    if hasattr(os,'posix_fadvise'):
        os.posix_fadvise(fp.fileno(),0,0,os.POSIX_FADV_DONTNEED)
def clean_cache(path):
    with Path(path).open('rb') as f:discard(f)
def header(p):
    a=np.load(p,allow_pickle=False,mmap_mode='r')
    if a.dtype!=np.dtype('<f8') or not a.flags.c_contiguous or a.offset+a.nbytes!=p.stat().st_size:
        raise ValueError(('Expected contiguous FP64',p))
    return a.shape,a.offset

def locate(d,base):
    lab=d['bank']
    key=f"{lab}_{d['dt_ms']}_ref"
    path=base/(key+'.npy')
    if read(base/(key+'.json'))['traces_sha256']!=d['reference']:raise ValueError('Reference changed')
    return path

def pieces(raw,ref,offset,shape,repeats,block):
    rs,ro=header(ref)
    if len(shape)!=3 or (rs[0],rs[1]*repeats,rs[2])!=tuple(shape):raise ValueError('Incompatible repeats')
    nr=int(np.prod(rs[1:]))
    h=hashlib.sha256()
    with ref.open('rb') as fp:
        fraw=None if raw is None else raw.open('rb')
        try:
            if fraw:fraw.seek(offset)
            fp.seek(ro)
            for start in range(0,shape[0],block):
                n=min(block,shape[0]-start)
                a=np.fromfile(fp,dtype='<u8',count=n*nr)
                if len(a)!=n*nr:raise IOError('Truncated baseline')
                h.update(a)
                x=a.reshape(n,1,nr)
                if fraw:
                    b=np.fromfile(fraw,dtype='<u8',count=n*nr*repeats).reshape(n,repeats,nr)
                    yield start,x,b
                else:yield start,x,None
                if start%(block*8)==0:
                    discard(fp)
                    if fraw:discard(fraw)
        finally:
            if fraw:fraw.close()
    return h.hexdigest()

def encode(raw,ref,offset,out,info):
    shape=info['shape']
    block=max(1,4*1024**2//(shape[1]*shape[2]*8))
    info=dict(info,block=block,layout='fp64-le xor reference, bytes transposed to 8 rows')
    h=hashlib.sha256()
    if out.exists() and (out.parent/(out.stem+'.verified.json')).exists():return
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as f:
        f.writestr('index.json',json.dumps(info))
        for j,x,b in pieces(raw,ref,offset,shape,info['repeats'],block):
            h.update(b)
            diff=np.bitwise_xor(x,b)
            plane=diff.view('u1').reshape(-1,8).T.copy()
            f.writestr(f'{j}.bin',memoryview(plane).cast('B'))
            if j%(block*8)==0:
                f.fp.flush()
                getattr(os,'fdatasync',os.fsync)(f.fp.fileno())
                discard(f.fp)
    if h.hexdigest()!=info['sha256']:raise ValueError(('Source digest mismatch',raw,info['cut']))
    clean_cache(out)
    clean_cache(raw)
    clean_cache(ref)

def decode(path,ref,save=None):
    with zipfile.ZipFile(path) as f:
        m=json.loads(f.read('index.json'))
        h=hashlib.sha256()
        shape=tuple(m['shape'])
        if save is not None:
            if save.exists():raise FileExistsError(save)
            output=np.lib.format.open_memmap(save,mode='w+',shape=shape,dtype='<f8')
        gen=pieces(None,ref,0,shape,m['repeats'],m['block'])
        while True:
            try:start,x,_=next(gen)
            except StopIteration as e:
                if e.value!=m['reference']:raise ValueError('Wrong reference bytes')
                break
            raw=np.frombuffer(f.read(f'{start}.bin'),dtype='u1')
            delta=raw.reshape(8,-1).T.copy().view('<u8').reshape(len(x),m['repeats'],-1)
            y=np.bitwise_xor(x,delta)
            h.update(y)
            if save is not None:output[start:start+len(x)]=y.view('<f8').reshape(-1,*shape[1:])
            if start%(m['block']*8)==0:discard(f.fp)
        if save is not None:output.flush()
        if h.hexdigest()!=m['sha256']:raise ValueError(('Restoration error',path))
    clean_cache(ref)
    clean_cache(path)
    return m

def process(item):
    raw,ref,offset,out,info=item
    target=out.parent/(out.stem+'.verified.json')
    if target.is_file() and out.is_file():
        old=read(target)
        if old['sha256']==info['sha256'] and old['archive_sha256']==hashfile(out):return old
        raise ValueError('Existing archive name is occupied by other data')
    encode(raw,ref,offset,out,info)
    m=decode(out,ref)
    assert m['sha256']==info['sha256']
    result=dict(m,raw_name=raw.name,raw_offset=offset,archive=out.name,
                archive_bytes=out.stat().st_size,archive_sha256=hashfile(out),original_bytes=int(np.prod(info['shape']))*8)
    target.write_text(json.dumps(result,indent=2)+'\n')
    clean_cache(out)
    return result

def tasks(a,name):
    d=read(a.results/(name+'.json'))
    if name=='pilot_dev_0.025':
        raw=a.work/'raw'/f'{name}.npy'
        shape,offset=header(raw)
        # New pilot runs use the same leading stripe dimension as the other scans.
        if len(shape)==4 and shape[0]==1:shape=shape[1:]
        r=read(a.ref/'dev_0.025_ref.json')
        assert len(shape)==3 and r['input_sha256']==d['inputs'] and shape[1]%25==0
        yield raw,a.ref/'dev_0.025_ref.npy',offset,a.out/(name+'.zip'),dict(bank='dev',dt_ms=.025,cut=None,
            shape=shape,reference=d['reference'],repeats=shape[1]//25,sha256=d['traces_sha256'])
        return
    ref=locate(d,a.ref if d['bank'] in ('dev','challenge','archive') else a.work/'reference')
    shape,_=header(ref)
    combined=a.work/'raw'/f'{name}.npy'
    if combined.exists():
        full,offset=header(combined)
        if full!=(len(d['cuts']),*shape):raise ValueError('Unexpected cut axis')
    for j,k in enumerate(d['cuts']):
        info=dict(bank=d['bank'],dt_ms=d['dt_ms'],cut=k,shape=shape,repeats=1,
                  reference=d['reference'],sha256=d['groups'][str(k)]['trace_sha256'])
        out=a.out/f'{name}_k{k:02d}.zip'
        if combined.exists():yield combined,ref,int(offset+j*np.prod(shape)*8),out,info
        else:yield a.work/'lean'/name/f'{k}.f64',ref,0,out,info

def pack(a):
    if sys.byteorder!='little':raise RuntimeError('Use a little-endian host')
    a.out.mkdir(exist_ok=True,parents=True)
    for name in a.names:
        if not name.replace('_','').replace('.','').isalnum():raise ValueError('Invalid dataset name')
        jobs=list(tasks(a,name))
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            done=list(pool.map(process,jobs))
        total=sum(r['original_bytes'] for r in done)
        kept=sum(r['archive_bytes'] for r in done)
        print(name,len(done),'decoded and verified',total,kept,round(kept/total,4),flush=True)

def main():
    p=argparse.ArgumentParser()
    subs=p.add_subparsers(dest='cmd',required=True)
    parser=subs.add_parser('pack')
    for k in ('work','ref','results','out'):parser.add_argument('--'+k,required=True,type=Path)
    parser.add_argument('--names',nargs='+',required=True)
    parser.add_argument('--workers',type=int,choices=range(1,5),default=2)
    parser=subs.add_parser('restore')
    for k in ('archive','reference','save'):parser.add_argument('--'+k,required=True,type=Path)
    a=p.parse_args()
    if a.cmd=='restore':print(decode(a.archive,a.reference,a.save))
    else:pack(a)

if __name__=='__main__':main()
