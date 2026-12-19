"""Verify previously range-read BSB data against checksum-tested whole files.

Re-read all GoC events and compare each array and all available cached byte
ranges. Metadata upgrades are atomic and leave the original archive identity,
event payload and range information unchanged. No data are redownloaded here.
"""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import h5py
import numpy as np
from author_data import descriptor,process,DEST
from streams import read_author,write_result
from protocol import GOC

SOURCES={'golgi_spike_example':'sensory_burst_control',
         'results_gap_knockout':'results_gap_knockout','results_gapx2.5':'results_gapx2.5',
         'sensory_burst_gabazine':'sensory_burst_gabazine',
         'sensory_burst_gabazine_nogap':'sensory_burst_gabazine_nogap'}
OUT=Path(__file__).resolve().parent/'results/archive'


def compare_blocks(archive,cache,checksum):
    root=cache/'blocks'/checksum.split(':')[1]
    size=archive.stat().st_size
    blocks=[]
    with archive.open('rb') as fp:
        for item in sorted(root.glob('*-*')):
            if item.suffix or not item.is_file():continue
            a,b=map(int,item.name.split('-'))
            if not 0<=a<b<=size or b-a!=item.stat().st_size:
                raise ValueError('Invalid byte range '+item.name)
            fp.seek(a)
            if fp.read(b-a)!=item.read_bytes():raise ValueError('Archive block mismatch '+item.name)
            blocks.append((a,b))
    return blocks


def check(name,cache):
    src=cache/(SOURCES[name]+'.hdf5')
    target=DEST/(name+'_go.npz')
    ev,meta=read_author(target)
    if meta['file']!=name+'.hdf5':raise ValueError('Mislabeled record')
    d=descriptor(meta['zenodo'],meta['file'])
    if src.stem!=name:
        other=descriptor(7235095,src.name)
        if (other['size'],other['checksum'])!=(d['size'],d['checksum']):
            raise ValueError('Alias is not the same published file')
    if src.stat().st_size!=d['size'] or d['checksum']!=meta['published_checksum']:
        raise ValueError('Changed file descriptor')
    with src.open('rb') as fp:
        if 'md5:'+hashlib.file_digest(fp,'md5').hexdigest()!=d['checksum']:raise ValueError('Checksum')
    with h5py.File(src,'r') as h:
        cfg,data=process(h,'go')
        if cfg!=meta['config']:raise ValueError('Different simulation config')
        if name in ('results_gap_knockout','results_gapx2.5'):
            # This can be run before or after gap_fingerprint.py --cache.
            saved=OUT/'gap_first_voltage.npz'
            if saved.exists():
                with np.load(saved) as traces:
                    for cell in (0,14,28,42,56,69):
                        key=name+'_go_'+str(cell)
                        ds=h['recorders/soma_voltages'][str(cell)]
                        if int(ds.attrs['cell_id'])!=cell:raise ValueError('ID')
                        np.testing.assert_array_equal(ds[:1401].reshape(-1),traces[key])
    with np.load(target,allow_pickle=False) as old:
        if set(data)!=set(old.files):raise ValueError('Population mismatch')
        for k in data:np.testing.assert_array_equal(data[k],old[k])
    blocks=compare_blocks(src,cache,d['checksum'])
    if blocks:
        size=meta.get('block_bytes',0)
        for i in meta.get('used_blocks',[]):
            if (i*size,min((i+1)*size,d['size'])) not in blocks:raise ValueError('Missing cached block')
    info={'record':meta['zenodo'],'file':d['key'],'checked_against':src.name,'size':d['size'],
          'md5':d['checksum'],'event_sha256':meta['output_sha256'],'n_GoC':ev[GOC].n,
          'events':len(ev[GOC].ms),'matching_local_ranges':len(blocks),
          'all_events_equal':True,'config_equal':True}
    meta.update(whole_hash_verified=True,whole_file_source=src.name)
    temp=target.with_suffix('.json.partial')
    temp.write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    temp.replace(target.with_suffix('.json'))
    return info


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--available',action='store_true',help='Skip archives whose downloads are not complete')
    a=p.parse_args()
    report={}
    for name,local in SOURCES.items():
        if a.available and not (a.cache/(local+'.hdf5')).is_file():continue
        report[name]=check(name,a.cache)
        print(name,report[name]['events'],report[name]['matching_local_ranges'],flush=True)
    filename='extract_verification'+('_interim' if len(report)!=len(SOURCES) else '')+'.json'
    write_result(OUT/filename,report)
