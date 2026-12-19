"""Export all folded PF voltages on the original cell. Run in a fresh GPU process."""
import argparse
from pathlib import Path
import validate_gpu as gpu


def main(work, dt=.025):
    work.mkdir(parents=True, exist_ok=True)
    gpu.bs.environ.set(precision=64)
    if gpu.jax.default_backend() != 'gpu':
        raise RuntimeError("This recording uses the CUDA Hines solver")
    gpu.sparse_kinetics.install(extended=True)
    gpu.low_memory.install()
    gpu.intrinsic_v1.install()
    gpu.painted_hh.step_dense = gpu.painted_hh.cell_module.ind_exp_euler_step
    gpu.painted_hh.cell_module.ind_exp_euler_step = gpu.painted_hh.step
    gpu.cable.register()
    gpu.st._solve_dhs_voltage_system = gpu.thin
    # Replace the exported column lists locally. Keep simulate_trial.setup's
    # original geometry assertions on its own unchanged probe list.
    gpu.PROBES = gpu.PROBES[:8] + list(range(14, 64))
    gpu.LABELS = gpu.LABELS[:8] + [f'pf{20*i+10}' for i in range(50)]
    gpu.run('ref', dt, work, ['dev', 'challenge'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--dt',type=float,choices=(.025,.0125),default=.025)
    a=p.parse_args()
    main(a.work,a.dt)
