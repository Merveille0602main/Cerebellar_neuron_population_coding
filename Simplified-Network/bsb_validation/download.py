"""Download and verify original Zenodo datasets, retaining partial files for resumption."""
from pathlib import Path
import argparse, concurrent.futures,hashlib,time
import urllib.request as ur
from author_data import descriptor,extract,download_url


def retrieve(d,cache):
    cache.mkdir(exist_ok=True,parents=True)
    path=cache/d['key']
    partial=path.with_suffix('.incomplete')
    if path.parent!=cache:
        raise ValueError('Unexpected archive path')
    for attempt in range(16):
        url=download_url(d,attempt)
        if path.exists():
            return
        try:
            start=partial.stat().st_size if partial.exists() else 0
            if start>d['size']:raise ValueError('Local partial file is larger than the published file')
            if start!=d['size']:
                print('Downloading',path.name,start,'of',d['size'],flush=True)
                req=ur.Request(url,headers={'Range':f'bytes={start}-'})
                with ur.urlopen(req,timeout=120) as r:
                    if r.status==206:
                        if r.headers.get('Content-Range')!=f'bytes {start}-{d["size"]-1}/{d["size"]}':
                            raise IOError('Incorrect content range')
                    elif r.status!=200 or start:
                        raise IOError('Unexpected response')
                    with partial.open('ab') as w:
                        while (b:=r.read(1024*1024)):
                            if w.tell()+len(b)>d['size']:raise ValueError('Response longer than the requested range')
                            w.write(b)
            if partial.stat().st_size==d['size']:
                with partial.open('rb') as fp:
                    if 'md5:'+hashlib.file_digest(fp,'md5').hexdigest()!=d['checksum']:
                        raise ValueError('MD5 mismatch')
                partial.rename(path)
                return
        except OSError as e:
            print(path.name,e,flush=True)
            time.sleep(min(120,(attempt+1)*7))
    raise IOError(f'Incomplete download: {path.name}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('record',type=int)
    p.add_argument('names',nargs='+')
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--workers',type=int,default=2,choices=[1,2,3])
    p.add_argument('--archive-only',action='store_true',
                   help='Keep original HDF5 for verification of a previous range extraction')
    a=p.parse_args()
    def run(name):
        retrieve(descriptor(a.record,name),a.cache)
        if not a.archive_only:extract(a.record,name,'all',a.cache)
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
        jobs=[pool.submit(run,name) for name in a.names]
        for j in jobs:
            j.result()


if __name__=='__main__':
    main()
