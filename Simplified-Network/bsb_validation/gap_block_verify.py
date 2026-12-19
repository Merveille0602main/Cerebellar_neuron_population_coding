"""Independently check the data ranges actually used for the strong-gap example.

Do not change any extract or mark a partial file as whole. Alternate reads can
come from the separate sequential transfer, bounded archive slices, or one
additional byte-range request to the published data source.
"""
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
from author_data import descriptor,DEST
from bounded_fetch import piece
from streams import read_author,write_result
from protocol import GOC

HERE=Path(__file__).resolve().parent
OUT=HERE/'results/archive'
NAME='results_gapx2.5_go'


def available(cache,d,a,b):
    src=cache/d['key']
    for f in (src,src.with_suffix('.incomplete')):
        if f.exists() and f.stat().st_size>=b:
            with f.open('rb') as p:
                p.seek(a)
                return p.read(b-a),'separate_file_transfer'
    folder=cache/'slices'/d['checksum'].split(':')[-1]
    for f in folder.glob('*-*'):
        if f.suffix or not f.is_file():continue
        i,j=map(int,f.name.split('-'))
        if i<=a<b<=j and f.stat().st_size==j-i:
            with f.open('rb') as p:
                p.seek(a-i)
                return p.read(b-a),'separate_slice'
    return None,None


def check(cache):
    ev,m=read_author(DEST/(NAME+'.npz'))
    if m['zenodo']!=7231068 or m['file']!='results_gapx2.5.hdf5':raise ValueError('Wrong reference')
    d=descriptor(m['zenodo'],m['file'])
    if m['published_checksum']!=d['checksum'] or ev[GOC].n!=70:raise ValueError('Wrong version')
    bs=m['block_bytes']
    if bs!=2**20:raise ValueError('Block size')
    with np.load(OUT/'gap_first_voltage.npz') as z:
        volts=set(map(int,z[NAME+'_blocks']))
        # Older range extracts store the actual block list without a flag.
        if NAME+'_whole_file' in z and z[NAME+'_whole_file']:
            raise ValueError('Use whole-file verification')
    events=set(m['used_blocks'])
    if not events or not volts:raise ValueError('Missing provenance')
    blocks=sorted(events|volts)
    code=d['checksum'].split(':')[-1]
    folder=cache/'blocks'/code
    second=cache/'range_validation'/code
    second.mkdir(parents=True,exist_ok=True)
    rows={}
    print('requested',len(blocks),'events',len(events),'voltage',len(volts),flush=True)
    for k,i in enumerate(blocks):
        a,b=i*bs,min(d['size'],(i+1)*bs)
        if not 0<=a<b<=d['size']:raise ValueError('Range')
        src=(folder/f'{a}-{b}').read_bytes()
        if len(src)!=b-a:raise ValueError('Damaged first read')
        data,origin=available(cache,d,a,b)
        if data is None:
            fresh=not (second/f'{a}-{b}').exists()
            data=piece(d,second,a,b).read_bytes()
            origin='separate_range'
            if fresh:time.sleep(2)
        if src!=data:raise ValueError('Range mismatch '+str(i))
        rows[i]=dict(start=a,stop=b,read_for_events=i in events,read_for_voltage=i in volts,
                     second_source=origin,sha256=hashlib.sha256(src).hexdigest())
        if k%12==0:print('checked',k+1,'of',len(blocks),'at',a,origin,flush=True)
    result=dict(zenodo=m['zenodo'],file=m['file'],archive_bytes=d['size'],archive_checksum=d['checksum'],
                whole_archive_verified_by_this_test=False,block_bytes=bs,
                n_event_blocks=len(events),n_voltage_blocks=len(volts),n_union_blocks=len(rows),
                matched_bytes=sum(v['stop']-v['start'] for v in rows.values()),n_goc_events=len(ev[GOC].ms),
                source_events_sha256=m['output_sha256'],all_consumed_ranges_equal=True,blocks=rows)
    write_result(OUT/'gap_range_check.json',result)
    print('all consumed ranges identical',result['matched_bytes'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    check(p.parse_args().cache)
