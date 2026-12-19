"""Relate verified WSL wave archives to the portable results without copying arrays."""
import argparse,hashlib,json
from pathlib import Path
from wave_storage import header,clean_cache,hashfile,read

def verify_baseline(folder,name,expected):
    path=folder/(name+'.npy')
    shape,offset=header(path)
    h=hashlib.sha256()
    with path.open('rb') as fp:
        fp.seek(offset)
        for block in iter(lambda:fp.read(4194304),b''):h.update(block)
    clean_cache(path)
    if h.hexdigest()!=expected:raise ValueError(('Wrong baseline',path))
    return dict(file=str(path),shape=shape,sha256=expected)

def main(a):
    refs={}
    groups={}
    for key in a.names:
        if not key.replace('_','').replace('.','').isalnum():raise ValueError('Invalid results key')
        summary=read(a.results/(key+'.json'))
        name=summary['bank']
        dt=summary['dt_ms']
        original=f'{name}_{dt}_ref'
        if original not in refs:
            refs[original]=verify_baseline(a.ref if name in ('dev','challenge','archive') else a.work/'reference',
                                                original,summary['reference'])
        assert refs[original]['sha256']==summary['reference']
        entries=[]
        for cut in ([None] if key=='pilot_dev_0.025' else summary['cuts']):
            stem=key+(f'_k{cut:02d}' if cut is not None else '')
            data=read(a.waves/(stem+'.verified.json'))
            test=a.waves/(stem+'.zip')
            assert data['cut']==cut and data['archive']==test.name and data['reference']==summary['reference']
            assert data['bank']==name and data['dt_ms']==dt and test.stat().st_size==data['archive_bytes']
            assert data['sha256']==(summary['traces_sha256'] if cut is None else summary['groups'][str(cut)]['trace_sha256'])
            assert hashfile(test)==data['archive_sha256']
            clean_cache(test)
            entries.append(data)
        groups[key]=dict(reference=original,archives=entries)
        print(key,len(entries),'verified',flush=True)
    info=dict(wsl_directory=str(a.waves),references=refs,records=groups,
              uncompressed_payload_bytes=sum(r['original_bytes'] for g in groups.values() for r in g['archives']),
              zip_bytes=sum(r['archive_bytes'] for g in groups.values() for r in g['archives']),
              count=sum(len(g['archives']) for g in groups.values()),
              note='Each ZIP requires the matching reference NPY listed by key. SHA256 of the matrix is over '
                   'C-contiguous little-endian FP64 bytes, excluding the NPY header. Each stored ZIP was decoded '
                   'back to this digest during packing. Indexing also rechecks ZIP and reference digests.')
    a.index.write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print('original, archive, count',info['uncompressed_payload_bytes'],info['zip_bytes'],info['count'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('ref','index','work','waves','results'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--names',nargs='+',required=True)
    main(p.parse_args())
