"""Positive and negative tests for the external numerical observer.

Uses temporary copies of local native outputs as fixtures. No accelerator
claims result from self-comparison, and the actual recordings stay read-only.
"""
from pathlib import Path
import argparse,json,shutil,tempfile
import numpy as np
from guard_arm import check,PHASE


def run(root):
    for name,phase in PHASE.items():
        ref=root/name
        with tempfile.TemporaryDirectory() as td:
            dst=Path(td)/name
            (dst/'quiet').mkdir(parents=True)
            (dst/phase).mkdir()
            meta=json.loads((ref/'summary.json').read_text())
            meta['hashes'].update(startup='baseline',kinetics='compact')
            (dst/'summary.json').write_text(json.dumps(meta))
            files=['members.npz','quiet/block_00000.npz','quiet/block_00100.npz',phase+'/block_00200.npz']
            if phase=='rest':files.append('rest/input.json')
            for f in files:shutil.copyfile(ref/f,dst/f)
            good=check(ref,dst,name,checkpoints=False)
            if not good['short_prelude_check'] or good['max_mV']!=0:raise AssertionError('Good fixture')
            target=dst/'quiet/block_00000.npz'
            with np.load(target) as z:data=dict(z)
            data['go_at'][0]+=1
            np.savez(target,**data)
            altered=check(ref,dst,name,checkpoints=False)
            if altered['short_prelude_check'] or altered['all_events_exact']:raise AssertionError('Time change')
            data['go_at'][0]-=1
            data['gr_mV'][0,0]+=.02
            np.savez(target,**data)
            bad=check(ref,dst,name,checkpoints=False)
            if bad['short_prelude_check'] or not bad['all_events_exact']:raise AssertionError('Potential change')
            meta['model']['receptor_rows']-=1
            (dst/'summary.json').write_text(json.dumps(meta))
            try:check(ref,dst,name,checkpoints=False)
            except ValueError:pass
            else:raise AssertionError('Different model')
            print(name,'accepted identical copy, rejected one tick, voltage and contact-count changes')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    run(p.parse_args().root)
