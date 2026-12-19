"""Fresh-process API for the optional GrC substitution.

Preserve the calibrated GoC update in both the native and CUDA-accelerated
paths. The CUDA support checks depend on the actual number of GrC PF cells.
The full network has not been certified by the isolated validation suite.
"""
from contextlib import contextmanager
from network_trial import trial
from reduced import layout
import brainstate as bs
import intrinsic_v1
import sparse_kinetics
import low_memory
import model_v1
from protocol import GRC,GOC

_installed=False


def install(cuda=False):
    """Call only once, before building any cells in this worker."""
    global _installed
    if _installed:
        raise RuntimeError("Use a fresh process for each network experiment")
    bs.environ.set(precision=64)
    intrinsic_v1.install()
    sparse_kinetics.install(extended=True)
    low_memory.install()
    if cuda:
        import cable,equal_inputs,painted,painted_hh
        import record
        # As in calibrated_v1, install the GrC-specific HH step after the
        # GoC dispatch. Use the stock Hines solver, including its generic
        # path for mixed coefficients and templates with a different size.
        cable.install()
        equal_inputs.instrument()
        recorder=record.recording
        def calibrated_scan(net,*args,**kwargs):
            scan=recorder(net,*args,**kwargs)
            cell=net.populations[GRC].cell
            supports=[]
            for _,wrapper in cell._family_channel_nodes():
                node=getattr(wrapper,'_channel',wrapper)
                if type(node) in painted.ALLOWED:
                    supports.append(dict(channel=type(node).__name__,columns=painted.restrict(node),
                                         states=len(node.state_names)))
            widths=sorted(len(a['columns']) for a in supports)
            if widths!=sorted([1,1,4,7,cell.n_cv-14]):
                raise ValueError("Unexpected reduced GrC channel support")
            net._painted_layout=supports
            return scan
        record.recording=calibrated_scan
        painted_hh.instrument()
    _installed=True


@contextmanager
def calibrated_trial(model):
    if not _installed:
        raise RuntimeError("First call trial_runtime.install() in a fresh process")
    with trial(model) as (make,load):
        def build(arm,**kwargs):
            net,ids,meta=make(arm,**kwargs)
            if net.populations[GRC].cell.n_cv!=14+len(layout(model)):
                raise ValueError('GrC substitution failed')
            if net.populations[GOC].cell.n_cv!=317 or meta['calibration']!=model_v1.DEFAULTS:
                raise ValueError('Unexpected calibration change')
            if not kwargs.get('mini',False):
                assert len(ids[GRC])==28615 and len(ids[GOC])==70
            meta['trial_GrC']=model
            return net,ids,meta
        yield build,load


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True)
    p.add_argument('--cuda',action='store_true')
    a=p.parse_args()
    install(a.cuda)
    with calibrated_trial(a.model) as (make,load):
        net,ids,meta=make('no_gap',mini=True,init=False)
        print('Mini construction only',meta['trial_GrC'],meta['n_cv'],flush=True)
