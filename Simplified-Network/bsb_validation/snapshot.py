"""Restart checkpoints for full-v2. Never read pickle or restore by shape alone."""
from collections import deque
from collections.abc import Mapping
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

import brainstate as bs
import jax
import numpy as np


def labeled(net,scan,tick):
    """Find a stable field name for each state used by the traced integrator."""
    states={id(s):s for s in scan.tracked(tick)}
    cached=net._prepared_run[1].delivery_state
    for s in (*cached.ring_buffers,*cached.ring_cursors):
        if id(s) not in states: raise ValueError('Untracked event buffer')
    roots=[('delivery',cached),('setup',net._prepared_run[0])]
    # VoltageCrossingSource inherits a __dict__ but keeps its threshold
    # in a slot. Its unique route name is stable across processes.
    for pop,outputs in sorted(net._prepared_run[0].event_sources.items()):
        for name,view in outputs:
            owner=view.owner
            threshold=getattr(owner,'_threshold',None)
            if threshold is not None:
                roots.append((f'detectors/{pop}/{owner.name}/threshold',threshold))
    roots.extend(('projections/'+key,pop) for key,pop in sorted(net.populations.items()))
    roots.extend(('pop/'+key,pop.model) for key,pop in sorted(net.populations.items()))
    queue=deque(roots)
    seen=set()
    found={}
    while queue and len(found)<len(states):
        key,x=queue.popleft()
        if id(x) in seen:continue
        seen.add(id(x))
        if id(x) in states:
            if key in found: raise ValueError('Label collision')
            found[key]=states[id(x)]
            continue
        if isinstance(x,(np.ndarray,jax.Array,bs.State,str,int,float,complex,bytes,type)) or x is None:
            continue
        if isinstance(x,Mapping):
            children=x.items()
        elif isinstance(x,(list,tuple)):
            children=enumerate(x)
        elif not type(x).__module__.startswith(('brainunit','jax','types','builtins')):
            values=dict(vars(x)) if hasattr(x,'__dict__') else {}
            for base in type(x).__mro__:
                for a in base.__dict__.get('__slots__',()):
                    if isinstance(a,str) and not a.startswith('__') and hasattr(x,a):
                        values[a]=getattr(x,a)
            children=values.items()
        else:continue
        children=[(str(a),b) for a,b in children if not isinstance(b,(np.ndarray,jax.Array,str,int,float,complex,bytes,type)) and b is not None]
        for a,b in sorted(children,key=lambda it:it[0]):
            if id(b) not in seen:
                queue.append((key+'/'+a,b))
    missing=set(states)-{id(s) for s in found.values()}
    if missing:
        detail=[(type(states[i]).__name__,np.shape(states[i].value)) for i in list(missing)[:8]]
        raise ValueError(f'Unlabeled states: {len(missing)} {detail}')
    return dict(sorted(found.items()))


def _layout(mapping):
    record={}
    for key,s in mapping.items():
        arrays,form=jax.tree_util.tree_flatten(s.value)
        record[key]=[type(s).__name__,str(form),[[list(np.shape(a)),str(np.asarray(a).dtype if not hasattr(a,'dtype') else a.dtype)] for a in arrays]]
    return record


def signature(report):
    return {key:report[key] for key in ('arm','dt_ms','bits','chunk_ms','solver','hashes','jax','braincell','device')}


def dump(file,states,identity,progress,calcium=None):
    """Store all state leaves with per-array digests and an atomic manifest."""
    file=Path(file)
    temp=file.with_suffix('.partial')
    info=dict(schema=1,identity=identity,progress=progress,layout=_layout(states),members=[])
    with ZipFile(temp,'w',compression=ZIP_STORED,allowZip64=True) as z:
        for key,state in states.items():
            for value in jax.tree_util.tree_leaves(state.value):
                arr=np.asarray(value)
                if arr.dtype.hasobject:raise TypeError('No pickle')
                # The GrC population is often exactly homogeneous before MF onset.
                # Require byte equality including signed zeros.
                repeat=False
                if arr.ndim>=2 and arr.shape[0]>1 and arr.flags.c_contiguous:
                    rows=arr.view(np.uint8).reshape(len(arr),-1)
                    if np.all(rows==rows[:1]):
                        arr=arr[:1]
                        repeat=True
                raw=arr.tobytes(order='C')
                ident=str(len(info['members']))
                z.writestr(ident,raw)
                info['members'].append([key,sha256(raw).hexdigest(),repeat])
        if calcium is not None:
            arr=np.asarray(calcium,dtype='<f8')
            if not np.isfinite(arr).all():raise ValueError('Invalid accumulated calcium')
            raw=arr.tobytes()
            z.writestr('calcium',raw)
            info['calcium']=[list(arr.shape),sha256(raw).hexdigest()]
        z.writestr('index.json',json.dumps(info,sort_keys=True,allow_nan=False))
    temp.replace(file)
    return file.stat().st_size


def restore(file,states,identity,calcium=None):
    """Bind data to runtime state paths, preserving units and delivery phase."""
    with ZipFile(file,'r') as z:
        info=json.loads(z.read('index.json'))
        layout=_layout(states)
        if info['schema']!=1 or info['identity']!=identity:
            raise ValueError('Incompatible experiment or implementation')
        if info['layout']!=layout:
            diff=[k for k in set(layout)|set(info['layout']) if layout.get(k)!=info['layout'].get(k)]
            raise ValueError(f'Changed state structure {diff[:6]}')
        if calcium is not None:
            shape,digest=info['calcium']
            raw=z.read('calcium')
            if list(calcium.shape)!=shape or sha256(raw).hexdigest()!=digest:
                raise ValueError('Invalid accumulated calcium')
            calcium[:]=np.frombuffer(raw,dtype='<f8').reshape(shape)
        ix=0
        for key,state in states.items():
            leaves,form=jax.tree_util.tree_flatten(state.value)
            loaded=[]
            for a,(shape,dtype) in zip(leaves,layout[key][-1],strict=True):
                label,digest,repeat=info['members'][ix]
                raw=z.read(str(ix))
                if label!=key or sha256(raw).hexdigest()!=digest:
                    raise ValueError(f'Damaged checkpoint {key}')
                x=np.frombuffer(raw,dtype=dtype)
                if repeat:x=np.broadcast_to(x.reshape([1,*shape[1:]]),shape)
                else:x=x.reshape(shape)
                loaded.append(jax.device_put(x) if isinstance(a,jax.Array) else np.array(x))
                ix+=1
            state.restore_value(jax.tree_util.tree_unflatten(form,loaded))
        if ix!=len(info['members']):raise ValueError('Extra leaves')
        return info['progress']


def peek(file):
    with ZipFile(file,'r') as z:
        return json.loads(z.read('index.json'))['progress']
