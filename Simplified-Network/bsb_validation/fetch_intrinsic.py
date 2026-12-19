"""Materialize verified single-cell reference files. Never import repository Python."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import io

HERE=Path(__file__).resolve().parent


def read(url,limit=20*1024*1024):
    with urlopen(url,timeout=65) as f:
        b=f.read(limit)
    if len(b)>=limit:raise ValueError('Unexpected size')
    return b


def fetch(folder):
    table=json.loads((HERE/'intrinsic_sources.json').read_text())
    (folder/'mod').mkdir(exist_ok=True,parents=True)
    for repo in ('models','dbbs-mod-collection'):
        selected=[d for d in table.values() if d['repo']==repo]
        sha,={x['ref'] for x in selected}
        archive=folder/('source-'+sha+'.zip')
        base=f'https://codeload.github.com/dbbs-lab/{repo}/zip/'
        cache=None
        for row in selected:
            name=Path(row['path']).name
            dest=folder/('mod' if name.endswith('.mod') else '.')/name
            if dest.exists():raw=dest.read_bytes()
            elif archive.exists() or repo=='dbbs-mod-collection':
                if cache is None:
                    data=archive.read_bytes() if archive.exists() else read(base+sha)
                    cache=ZipFile(io.BytesIO(data))
                raw=cache.read(repo+'-'+sha+'/'+row['path'])
            else:
                raw=read('https://raw.githubusercontent.com/dbbs-lab/'+repo+'/'+sha+'/'+row['path'])
            if hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()!=row['git_blob']:
                raise ValueError('Git blob mismatch '+name)
            if name.endswith('.mod') and b'VERBATIM' in raw.upper():raise ValueError('Unsupported MOD source')
            if not dest.exists():dest.write_bytes(raw)
    if {x.name for x in (folder/'mod').glob('*.mod')}!={Path(v['path']).name for v in table.values() if v['path'].endswith('.mod')}:
        raise ValueError('Unexpected MOD files')
    print('Matched',len(table),'Git blobs')


def compatibility(folder):
    """Resolve two duplicate declarations rejected by NEURON 9."""
    target=folder/'compat'/'mod'
    target.mkdir(exist_ok=True,parents=True)
    report={}
    for f in (folder/'mod').glob('*.mod'):
        data=f.read_bytes()
        if f.name.endswith('__HCN1__golgi.mod'):
            if data.count(b'RANGE gbar,r,g, o')!=1 or b'FUNCTION r(' not in data:
                raise ValueError('Changed HCN1')
            data=data.replace(b'RANGE gbar,r,g, o',b'RANGE gbar,g, o')
        if f.name.endswith('__cdp5__CAM_GoC.mod'):
            # cao is already READ from the extracellular pool and is not
            # referenced anywhere in the rate expressions. Supply 2 mM.
            old=b'CONSTANT { cao = 2\t(mM) }'
            if data.count(old)!=1 or data.count(b'cao')!=2:raise ValueError('Changed cao use')
            data=data.replace(old,b'').replace(b'ASSIGNED {',b'ASSIGNED {\n    cao (mM)')
        (target/f.name).write_bytes(data)
        report[f.name]=hashlib.sha256(data).hexdigest()
    if {f.name for f in target.glob('*.mod')}!=set(report):raise ValueError('Unexpected MOD files')
    (target.parent/'build_sources.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--neuron9',action='store_true')
    p.add_argument('folder',type=Path)
    a=p.parse_args()
    fetch(a.folder)
    if a.neuron9:compatibility(a.folder)
