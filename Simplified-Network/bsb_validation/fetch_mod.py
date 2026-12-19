"""Obtain specific public DBBS mechanisms and check Git blob IDs before use."""
import argparse, concurrent.futures, hashlib, json, time
from pathlib import Path
from urllib.request import urlopen

HERE=Path(__file__).resolve().parent


def fetch(root,key,ref):
    url=ref['url']
    if not url.startswith('https://github.com/dbbs-lab/dbbs-mod-collection/blob/'):
        raise ValueError('Unexpected source URL')
    url=url.replace('https://github.com/', 'https://raw.githubusercontent.com/').replace('/blob/','/')
    base=url.split('/')[-1]
    out=root/base
    if out.exists():
        b=out.read_bytes()
    else:
        for j in range(5):
            try:
                with urlopen(url,timeout=35) as r:
                    b=r.read()
                break
            except OSError:
                if j==4: raise
                time.sleep(3*(j+1))
    blob=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
    if blob!=ref['git_blob'] or b'VERBATIM' in b.upper():
        raise RuntimeError(f'Unexpected NMODL source: {base}')
    out.write_bytes(b)
    return key,blob


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('directory',type=Path)
    d=a.parse_args().directory
    d.mkdir(parents=True,exist_ok=True)
    refs=json.loads((HERE/'reference_versions.json').read_text())
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        tasks=[pool.submit(fetch,d,k,x) for k,x in refs.items() if k.startswith('M')]
        for f in tasks:
            print(f.result(),flush=True)
