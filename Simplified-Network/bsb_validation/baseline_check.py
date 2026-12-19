"""Test all six published baseline moments on each verified input file."""
from pathlib import Path
import numpy as np
from streams import read_author,write_result,rates
from sensory import verify_author_stimulus,goc_summary
from protocol import GRC,GOC,MF,SIM
from tables import REFERENCE
HERE=Path(__file__).resolve().parent
RECORDS=SIM/'runs/bsb_reference/events'


def matching(stats):
    digits={MF:(1,1),GRC:(2,1),GOC:(0,0)}
    return all(round(stats[k][field],digits[k][j])==REFERENCE[k][j] for k in digits for j,field in enumerate(('mean','SD')))


def run():
    reference,meta=read_author(RECORDS/'golgi_spike_example_go.npz')
    rows=[]
    for f in sorted(RECORDS.glob('results_sensory_burst_*.npz')):
        x,m=read_author(f)
        if not m['whole_hash_verified'] or m['zenodo']!=7235051:raise ValueError('Input not verified')
        ev=verify_author_stimulus(x,m)
        r=rates(ev,5500,6000)
        a,b=ev[GOC],reference[GOC]
        common=all(np.array_equal(l,r) for l,r in zip(a.tracks(),b.tracks(),strict=True))
        one=dict(file=m['file'],md5=m['published_checksum'],window_ms=[5500,6000],
             population=r,all_six_agree_after_rounding=matching(r),
             GOC_identical_to_spike_example=common,
             active_grc_40ms=int(np.count_nonzero(ev[GRC].window(6000,6040).counts())))
        rows.append(one)
        print(m['file'],[(k,round(v['mean'],6),round(v['SD'],6)) for k,v in r.items()],
              matching(r),common,one['active_grc_40ms'])
    write_result(HERE/'results/archive/baseline_check.json',dict(
        file_order='lexical order for reporting only, actual glob order not known',
        n=len(rows),rows=rows))


if __name__=='__main__':run()
