"""Branch the archived calibrated_v1 full network, without writing to its directories."""
import sys, time, json, os, hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import run_calibrated as cal
import model_v1 as model
import simulate as sim
import protocol as p
import design as d
import jax
import jax.numpy as jnp
from brainunit import ms
from brainstate import environ

ROOT = Path.cwd()
ARM = sys.argv[1]
assert ARM in d.ARMS
OUT = Path(sys.argv[2]).resolve()
ARCH = ROOT/'results/calibrated-v1-1218a'/ARM
OLD = ROOT/'results/bsb-2006764'/ARM
assert OUT.parent.parent == ROOT/'results' and OUT.parent.name.startswith('gcl-xor-')
OUT.mkdir(exist_ok=False)
start = time.monotonic()
def note(*msg):
    print(round(time.monotonic()-start,2), *msg, flush=True)

def chunks(net, scan, t0, t1):
    data = {k+'_'+s:[] for k in ['gr','go'] for s in ['at','ix','mask']}
    for t in range(t0,t1,400):
        ca, obs = scan(jnp.int32(t))
        assert np.isfinite(np.asarray(ca)).all()
        for (pop,n),o in zip(((p.GRC,28615),(p.GOC,70)), obs, strict=True):
            flags, v, bad = map(np.asarray,o)
            assert not np.any(bad) and np.isfinite(v).all() and flags.shape == (400,n)
            assert not np.any(flags&16), 'native vs zero threshold mismatch'
            sim.fields(data,pop,flags,t)
            now = float(net.populations[pop].cell.current_time.to_decimal(ms))
            assert abs(now-(t+400)/40)<1e-5
    return {k:np.concatenate(v) for k,v in data.items()}

def accuracy_check(net,scan):
    # Replay first 10 ms from the checkpoint, then discard the entire transition.
    a = chunks(net,scan,d.T0*40,d.T0*40+400)
    result = {}
    with np.load(ARCH/'burst_328/block_06200.npz') as z:
        for prefix in ('gr','go'):
            m = z[prefix+'_at'] <= d.T0*40+400
            for k in ('at','ix','mask'):
                name = prefix+'_'+k
                np.testing.assert_array_equal(a[name],z[name][m])
            result[prefix] = int(np.count_nonzero(a[prefix+'_mask']&2))
    return result

def run():
    cal.install(SimpleNamespace(arm=ARM,baseline=OLD,out=OUT))
    environ.set(precision=64)
    import low_memory
    sim.sparse_kinetics.install(extended=True)
    low_memory.install()
    dev, = jax.devices()
    old = json.loads((ARCH/'summary.json').read_text())
    sig = dict(arm=ARM,dt_ms=p.DT,bits=64,chunk_ms=10,solver='extended',
               hashes=sim.version(),jax=jax.__version__,braincell=sim.braincell.__version__,
               device=dev.device_kind)
    archive_sig = sim.snapshot.signature(old)
    assert archive_sig['device'].endswith('RTX 5090')
    assert dict(sig,device=archive_sig['device']) == archive_sig and old['phase']=='complete'
    assert sig['hashes']['calibration']=='190a9c1c02d74dcae7b490faf168a1966be53fb72e29ec8bca8c9a0a94461773'
    assert dev.platform=='gpu' and ('RTX 4090' in dev.device_kind or 'RTX 5090' in dev.device_kind)
    state = dict(job=os.environ['SLURM_JOB_ID'],source_job=old['job'],signature=sig,
                 checkpoint_device=archive_sig['device'],
                 source='calibrated-v1-1218a/'+ARM+'/recent.zip',complete=False,done=[])
    def publish():
        state.update(seconds=time.monotonic()-start, peak_GiB=dev.memory_stats()['peak_bytes_in_use']/2**30)
        sim.save_json(OUT/'progress.json',state)
    note('Identity verified, building',ARM)
    with model.profile() as (make,_):
        net,ids,meta = make(ARM)
        for k in ('neurons','n_cv','contacts','muted','startup_branches','receptor_rows','calibration',
                  'startup_enabled_ids','extra_stimulus_receivers','receptor_classes','gap'):
            assert json.loads(json.dumps(meta[k])) == old['model'][k], k
        assert net.connections.n_rows == old['model']['all_device_rows'] == 633149
        with np.load(ARCH/'members.npz') as members:
            for pop in (p.MF,p.GL,p.GRC,p.GOC):
                np.testing.assert_array_equal(ids[pop],members[pop])
        state.update(neurons=meta['neurons'],muted=meta['muted'],rows=net.connections.n_rows)
        note('Built',meta['neurons'])
        probes = p.probe_members()
        scan = sim.record.recording(net,p.DT,400,probes)
        assert json.loads((OUT/'support.json').read_text())==json.loads((ARCH/'support.json').read_text())
        note('Compiling')
        jax.block_until_ready(scan(0))
        handles = sim.snapshot.labeled(net,scan,0)
        snap = ARCH/'recent.zip'
        with snap.open('rb') as f:
            state['checkpoint_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
        branch = sim.snapshot.restore(snap,handles,archive_sig)
        assert branch['label']=='burst_328' and branch['part']['done_ms']==d.T0
        reset,n = sim.record.checkpoint(net,scan,d.T0*40)
        assert n==len(handles)
        state['states']=n
        state['replay_counts']=accuracy_check(net,scan)
        note('10 ms replay exact',state['replay_counts'])
        sim.save_array(OUT/'ids.npz',ids)
        parent = {int(g):int(m) for m,g in p.pairs('mossy_to_glomerulus')}
        glsrc = [int(parent[g]) for g in ids[p.GL]]
        chosen = [m for m in glsrc if m in p.BURST_IDS]
        assert len(chosen)==87 and tuple(sorted(set(chosen)))==p.BURST_IDS
        def program(which,rows):
            model.set_checked(net.populations[which].model,rows)
        publish()
        for seed in d.SEEDS:
            reset()
            bg, burst = d.stimulus(seed,ids[p.MF])
            program(p.MF,list(bg.values()))
            program(p.GL,[bg[m] for m in glsrc])
            program(model.STIM_GL,[d.EMPTY]*len(chosen))
            # The archived initializer has no further events after 5300 ms.
            pre = chunks(net,scan,d.T0*40,d.ON)
            back,n2 = sim.record.checkpoint(net,scan,d.ON)
            assert n2==n
            sim.save_array(OUT/f'{seed}_pre.npz',pre)
            order = np.random.default_rng(seed+40000).permutation(4)
            ledger = dict(seed=seed,background={str(m):a.tolist() for m,a in bg.items()},
                          burst=burst.tolist(),order=order.tolist(),delivered={})
            for c in order:
                back()
                pair = d.PAIRS[c]
                fired = {m:(np.sort(np.r_[a,burst]) if m in pair else a) for m,a in bg.items()}
                program(p.MF,list(fired.values()))
                # Only the auxiliary device gets the burst; the main glomeruli keep background.
                program(model.STIM_GL,[burst if m in pair else d.EMPTY for m in chosen])
                ans = chunks(net,scan,d.ON,d.END)
                ledger['delivered'][str(c)]=dict(pair=pair,token=p.token(fired),
                    stimulated_glomeruli=sum(m in pair for m in chosen))
                mf_events = [(int(t),i) for i,a in enumerate(fired.values()) for t in a if t>=d.ON]
                at,ix=np.asarray(sorted(mf_events),dtype=np.int32).T
                sim.save_array(OUT/f'{seed}_{c}.npz',dict(**ans,mf_at=at,mf_ix=ix))
                note('Trial',seed,int(c),pair,'GrC',int(np.count_nonzero(ans['gr_mask']&2)))
            del back
            sim.save_json(OUT/f'{seed}.json',ledger)
            state['done'].append(seed)
            publish()
        state.update(complete=True)
        publish()
        note('Complete',ARM,state['seconds'])

if __name__=='__main__':
    run()
