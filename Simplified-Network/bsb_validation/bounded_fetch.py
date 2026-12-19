"""Complete large public numerical BSB archives using bounded HTTPS ranges.

An interrupted ordinary download may already contain the beginning. Read only
that immutable prefix and store new extents separately. A published MD5 and
the complete byte count must both agree before exposing any complete file.
"""
from pathlib import Path
import argparse,hashlib,os,re,shutil,time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request,urlopen
from author_data import descriptor,download_url


def check_range(status,header,start,end,size):
    if status!=206 or header!=f'bytes {start}-{end-1}/{size}':
        raise IOError('Unexpected HTTP range')


def piece(d,folder,a,b,attempts=14):
    target=folder/f'{a}-{b}'
    partial=folder/f'{a}-{b}.part'
    if target.exists():
        if target.stat().st_size!=b-a:raise IOError('Wrong cached byte count')
        return target
    for attempt in range(attempts):
        start=a+(partial.stat().st_size if partial.exists() else 0)
        if not a<=start<=b:raise IOError('Invalid partial range')
        try:
            if start<b:
                req=Request(download_url(d,attempt),headers={'Range':f'bytes={start}-{b-1}',
                                                           'Accept-Encoding':'identity'})
                with urlopen(req,timeout=120) as r:
                    check_range(r.status,r.headers.get('Content-Range'),start,b,d['size'])
                    with partial.open('ab') as fp:
                        while (raw:=r.read(256*1024)):
                            if fp.tell()+len(raw)>b-a:raise IOError('Oversized range')
                            fp.write(raw)
            if partial.stat().st_size!=b-a:raise IOError('Short read')
            partial.replace(target)
            return target
        except OSError as exc:
            print('retry',start,b,attempt+1,type(exc).__name__,str(exc)[:55],flush=True)
            if attempt+1==attempts:raise
            retry=getattr(exc,'headers',{}).get('Retry-After','')
            time.sleep(max(int(retry) if retry.isdigit() else 0,min(150,6*(attempt+1))))
    raise IOError('Range unavailable')


def verify(path,d):
    if path.stat().st_size!=d['size']:raise IOError('Archive length')
    with path.open('rb') as fp:
        if 'md5:'+hashlib.file_digest(fp,'md5').hexdigest()!=d['checksum']:raise IOError('MD5 mismatch')


def assemble(d,path,prefix,n,folder,spans):
    if path.exists():
        verify(path,d)
        return
    tmp=folder/'assembled.partial'
    with tmp.open('wb') as dst:
        if n:
            with prefix.open('rb') as src:
                left=n
                while left:
                    data=src.read(min(left,2**20))
                    if not data:raise IOError('Existing prefix became shorter')
                    dst.write(data)
                    left-=len(data)
        for a,b in spans:
            if dst.tell()!=a:raise IOError('Byte gap')
            with (folder/f'{a}-{b}').open('rb') as src:shutil.copyfileobj(src,dst,2**20)
            if dst.tell()!=b:raise IOError('Byte length')
    verify(tmp,d)
    if path.exists():verify(path,d)
    else:tmp.replace(path)


def run(record,name,cache,mb,workers):
    d=descriptor(record,name)
    if not re.fullmatch(r'md5:[a-fA-F0-9]{32}',d['checksum']):raise ValueError('Unrecognized MD5')
    if Path(d['key']).name!=d['key']:raise ValueError('Invalid file path')
    dest=cache/d['key']
    if dest.exists():
        verify(dest,d)
        return
    prefix=dest.with_suffix('.incomplete')
    folder=cache/'slices'/d['checksum'].split(':')[1]
    folder.mkdir(exist_ok=True,parents=True)
    index=folder/'prefix_bytes'
    if not index.exists():index.write_text(str(prefix.stat().st_size if prefix.exists() else 0))
    n=int(index.read_text())
    if n<0 or n>d['size']:raise ValueError('Prefix length')
    if shutil.disk_usage(folder).free<2*d['size']+2**30:raise IOError('Not enough working space')
    step=mb*2**20
    spans=[(a,min(d['size'],a+step)) for a in range(n,d['size'],step)]
    print('Existing prefix',n,'new extents',len(spans),flush=True)
    # Use reverse order so the cached tail remains useful if the sequential
    # transfer is still trying the part nearest its own position.
    def grab(q):
        if dest.exists():return
        a,b=q
        if prefix.exists() and prefix.stat().st_size>=b:
            with prefix.open('rb') as src:
                src.seek(a)
                data=src.read(b-a)
                if len(data)!=b-a:raise IOError('Short prefix')
            target=folder/f'{a}-{b}'
            if not target.exists():
                tmp=folder/f'{a}-{b}.copy'
                tmp.write_bytes(data)
                tmp.replace(target)
            return
        piece(d,folder,a,b)
    with ThreadPoolExecutor(workers) as pool:
        for count,_ in enumerate(pool.map(grab,reversed(spans)),start=1):
            if count==1 or count%4==0 or count==len(spans):
                print('completed',count,'of',len(spans),flush=True)
    assemble(d,dest,prefix,n,folder,spans)
    print('verified complete',d['key'],d['size'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('record',type=int)
    p.add_argument('name')
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--mb',type=int,choices=(4,8,16,32,64),default=32)
    p.add_argument('--workers',type=int,choices=[1,2],default=2)
    a=p.parse_args()
    run(a.record,a.name,a.cache,a.mb,a.workers)
