"""Run frozen same-grid GrC protocols with an explicitly selected local kernel."""
from pathlib import Path
import argparse
from unittest.mock import patch
import validate_gpu as gpu
from free_run import configure
from packed import Forward


def run(root,out,dt,model,banks):
    factory=gpu.setup
    if model=='ref':
        gpu.run(model,dt,out,banks)
        return
    folder=root/{.025:'bin25',.0125:'bin125'}[dt]
    runner=Forward(folder,dt)
    def setup(label,cs,dt,duration):
        assert label==model
        net,gr=factory('ref',cs,dt,duration)
        if model=='port':
            from boundary import Port
            runner.boundary=Port(root/'port.so',gpu.np.arange(len(cs),dtype=gpu.np.int32)%14,dt)
        runner.attach(gr)
        return net,gr
    def guarded(gr):
        from profile_check import check
        count=check(gr)
        return dict(runner.reset(gr),guard_fields=count)
    with (patch.object(gpu,'setup',setup),patch.object(gpu,'active_support',guarded),
          patch.object(gpu,'layout',lambda m:gpu.np.ones(50))):
        gpu.run(model,dt,out,banks)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--dt',type=float,nargs='+',default=[.025,.0125])
    p.add_argument('--model',choices=('ref','packed','port'),default='packed')
    p.add_argument('--banks',nargs='+',default=['dev','challenge','archive'])
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    configure()
    gpu.st._solve_dhs_voltage_system=gpu.thin
    for dt in a.dt:
        run(a.root,a.out,dt,a.model,a.banks)
        import gc
        gc.collect()
