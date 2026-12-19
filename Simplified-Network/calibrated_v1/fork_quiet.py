"""Stage a separate resting branch of an existing 200 ms full-v2 state.

Run once from the supercomputer project root after the independent quiet
replay has stopped. Keep all replay outputs in checks/. Never write into
the source experiment. snapshot.restore validates every state on the GPU.
"""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile
import numpy as np
from rest_supplement import RUN, ARMS, compare_quiet


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def manifest(path):
    with zipfile.ZipFile(path/'quiet.zip') as f:
        return json.loads(f.read('index.json'))


def fork(root,arm):
    assert arm in ARMS
    source=root/'bsb-2006764'/arm
    folder=root/RUN/'baseline'/arm
    archived=root/RUN/'checks'/'quiet_replay'/arm
    stage=root/RUN/'staging'/arm
    for child in (folder,archived,stage):
        if child.is_symlink() or not child.resolve().is_relative_to((root/RUN).resolve()):
            raise ValueError('Outside the supplementary experiment')
    assert not archived.exists() and not stage.exists()
    old=json.loads((source/'summary.json').read_text())
    replay=json.loads((folder/'summary.json').read_text())
    assert replay['phase']=='quiet' and set(replay['sessions'])=={'quiet'}
    assert replay['sessions']['quiet']['done_ms']==200 and not (folder/'rest').exists()
    assert old['arm']==replay['arm']==arm and old['model']==replay['model']
    a,b=manifest(source),manifest(folder)
    assert a['identity']==b['identity'] and a['layout']==b['layout']
    assert all(replay[k]==old[k]==v for k,v in a['identity'].items())
    assert a['progress']['label']=='quiet' and a['progress']['part']['done_ms']==200
    assert len(a['members'])==len(b['members'])==1189
    assert old['sessions']['quiet']['complete']
    first_job=(old['prior_jobs']+[old['job']])[0]
    evidence=dict(source_run='bsb-2006764',arm=arm,source_quiet_job=first_job,
                  replay_job=replay['job'],replay_elapsed_s=replay['elapsed_s'],
                  decision='Restore original quiet checkpoint. Never use replay values.',
                  num_states=len(a['members']),source_sha256=digest(source/'quiet.zip'),
                  replay_sha256=digest(folder/'quiet.zip'),
                  differing_state_entries=sum(x!=y for x,y in zip(a['members'],b['members'],strict=True)),
                  recorded_voltage_differences=[],events_exact=True)
    for file in ['members.npz','quiet/block_00000.npz','quiet/block_00100.npz']:
        with np.load(source/file) as x,np.load(folder/file) as y:
            assert set(x.files)==set(y.files)
            for k in x.files:
                if k=='go_mV':
                    diff=np.abs(x[k].astype(float)-y[k])
                    assert np.isfinite(diff).all()
                    evidence['recorded_voltage_differences'].append(dict(
                        file=file,samples=int(diff.size),different=int((diff!=0).sum()),
                        max_abs_mV=float(diff.max())))
                else:
                    np.testing.assert_array_equal(x[k],y[k])
    stage.mkdir(parents=True)
    (stage/'quiet').mkdir()
    for name in ('members.npz','quiet/block_00000.npz','quiet/block_00100.npz',
                 'gate_support.json','optimizer.json','quiet.zip'):
        shutil.copyfile(source/name,stage/name)
    assert digest(stage/'quiet.zip')==evidence['source_sha256']
    compare_quiet(source,stage)
    # The readiness marker describes the new, not-yet-launched fork. Only the
    # original quiet stage is inherited. Its time is not a new allocation.
    branch={k:replay[k] for k in ('arm','seed_list','dt_ms','bits','chunk_ms','solver','jax',
            'braincell','device','hashes','event_bits_mV','time_convention','prelude',
            'background_ms','model','supplement')}
    branch.update(job=first_job,prior_jobs=[],phase='paused',elapsed_s=0.,
                  allocator_peak_GiB=0.,sessions={'quiet':old['sessions']['quiet']},
                  checkpoint_fork='fork_origin.json')
    (stage/'fork_origin.json').write_text(json.dumps(evidence,indent=2)+'\n')
    (stage/'summary.json').write_text(json.dumps(branch,indent=2)+'\n')
    archived.parent.mkdir(parents=True,exist_ok=True)
    folder.rename(archived)
    stage.rename(folder)
    print('Independent fork',arm,first_job,evidence['source_sha256'],flush=True)


if __name__=='__main__':
    for arm in ARMS:
        fork(Path.cwd()/'results',arm)
