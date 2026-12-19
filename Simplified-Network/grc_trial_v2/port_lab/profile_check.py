"""Guard the calibrated, homogeneous forward-only GrC profile.

The emitted CUDA functor is parameter-specific. Changes to passive geometry,
channel densities, fixed reversals, temperature or the resting preparation
must not be mistaken for the frozen model. No network or source is rewritten.
"""
from pathlib import Path
import json
import numpy as np
from trace_grc import init,model_v1,refnet,u,bs
from braincell._parameter_schema import RuntimeParameterState


def homogeneous(v,k,n):
    if isinstance(v,bs.State):v=v.value
    a=np.asarray(u.get_mantissa(v))
    if not a.size or a.dtype.kind not in 'fbiu' or not np.isfinite(a).all():raise ValueError((k,a.shape))
    if a.ndim>=2 and a.shape[0]==n:
        if not np.all(a==a[0]):raise ValueError('Changed across cells: '+k)
        a=a[0]
    flat=np.ravel(a)
    if np.all(flat==flat[0]):flat=flat[:1]
    return dict(unit=str(u.get_unit(v)),value=flat.astype(float).tolist())


def signature(gr):
    n=int(gr.V.value.shape[0])
    data={}
    for path,channel in (*gr._family_ion_nodes(),*gr._family_channel_nodes()):
        node=getattr(channel,'_channel',channel)
        key='.'.join(map(str,path))+'/'+type(node).__name__
        names={a for a,x in vars(node).items() if isinstance(x,RuntimeParameterState)}
        for prop in ('g_max','temp','q10_base','Co'):
            if hasattr(node,prop):names.add(prop)
        if type(node).__name__ in {'IL','SodiumFixed','PotassiumFixed','NonSpecificFixed'}:names.add('E')
        for a in sorted(names):
            val=getattr(node,a,None)
            if val is None or callable(val):continue
            name=key+'/'+a
            data[name]=homogeneous(val,name,n)
    for key in ('area','cm','r_axial_prox','r_axial_dist'):
        x=[getattr(cv,key) for cv in gr.cvs]
        data['cable/'+key]=dict(unit=str(u.get_unit(x[0])),
                     value=[float(u.get_mantissa(v)) for v in x])
    tonic=[v for k,v in data.items() if k.endswith('/IL/g_max') and max(v['value'])==.00019]
    if len(tonic)!=1:raise ValueError('Missing calibrated tonic conductance')
    np.testing.assert_array_equal(np.flatnonzero(tonic[0]['value']),[1,2,3,4])
    return data


def check(gr,path=None):
    if path is None:path=Path(__file__).with_name('fixed_profile.json')
    expected=json.loads(path.read_text())
    actual=signature(gr)
    if set(expected)!=set(actual):
        raise ValueError(('Different mechanism fields',set(expected)^set(actual)))
    for key,base in expected.items():
        now=actual[key]
        if now['unit']!=base['unit']:raise ValueError('Changed parameter unit '+key)
        np.testing.assert_allclose(now['value'],base['value'],rtol=2.e-13,atol=0.,err_msg=key)
    return len(expected)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    init()
    with model_v1.profile():
        net,gr=refnet()
        net.prepare_run(dt=.025*u.ms)
        s=signature(gr)
        print(len(s),list(s)[:7])
        a.output.write_text(json.dumps(s,indent=1,allow_nan=False)+'\n')
        assert check(gr,a.output)==len(s)
