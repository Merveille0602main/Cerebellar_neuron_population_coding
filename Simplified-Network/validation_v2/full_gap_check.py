"""Independent full-v2 electrical diagnostic on CPU. No chemical routes or cloud measurements."""
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "true"
HERE = Path(__file__).resolve().parent
SIM = HERE.parent
ROOT = SIM.parent
sys.path[:0] = [str(ROOT/"vendor/braincell"), str(ROOT/"src"), str(SIM)]
import braincell as bc
import brainstate as bs
import brainunit as u
import jax
import numpy as np

from cerebellar_reproduction.granular_layer import _make_cells, GOC, GRC
from junction import CONDUCTANCE_NS, CV_VOLTAGE_RECORDING, NativeJunction
from run_forward import _input_digest, _runtime_digest

SPEC = SIM / "data/full-v2/spec"
MORPH = SIM / "data/morphologies.hdf5"
DT = 0.05
STEPS = 12
N = 70


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def measure():
    start = perf_counter()
    check(jax.default_backend() == "cpu", "CPU only")
    with np.load(SPEC / "populations/golgi_cell.npz") as f:
        ids = np.sort(f["source_ids"])
    check(len(ids) == len(np.unique(ids)) == N, "Expected all 70 distinct Golgi IDs")
    with np.load(SPEC / "connectivity/gap_goc.npz") as f:
        pairs = f["cell_pairs"]
    check(pairs.shape == (2082, 2), "Missing mirror rows")
    # One native graph on the first 70 cells. Last 70 are independent matched
    # controls in the same solver batch, with no junction endpoints or inputs.
    cells, _ = _make_cells(SIM/"assets/braincell", {GRC:[0], GOC:np.tile(ids, 2)}, 32., -65., fold_pf=True)
    cell = cells[GOC]
    net = bc.Network("full_v2_gap_check")
    net.add_population(GOC, cell)
    gap = NativeJunction.install(net, cell, SPEC, MORPH)
    meta = gap.metadata()
    left, right = gap.population_indices.T
    same_cv = (left == right) & (gap.cv_ids[:, 0] == gap.cv_ids[:, 1])
    cross = left != right
    check(meta["physical_contacts"] == 1041 and cross.sum() == 984 and same_cv.sum() == 3,
          "Unexpected physical contact or CV count")
    np.testing.assert_array_equal(np.unique(gap.population_indices[cross]), np.arange(N))
    np.testing.assert_array_equal(ids[gap.population_indices], gap.endpoints[:, :, 0])
    neighbors = [np.unique(np.r_[right[left == i], left[right == i]]) for i in range(N)]
    neighbors = [p[p != i] for i, p in enumerate(neighbors)]
    source = int(np.argmax(list(map(len, neighbors))))  # highest distinct partner count, then lowest ID
    targets = neighbors[source]
    adjacent = cross & ((left == source) | (right == source))
    cell.soma.record("soma", bc.observe.state("v"))
    # Absolute initial voltages span 2 mV to exercise every cross-cell contact.
    baseline = np.linspace(-66., -64., N)
    initial = np.repeat(np.tile(baseline, 2)[:, None], cell.n_cv, axis=1)
    cell.V_init = initial * u.mV
    net.init_state()

    def run(shift):
        # Reinitialize every dynamic state. Only one GoC in each matched block changes.
        cell[[source, N+source]].set(V_init=float(baseline[source] + shift)*u.mV)
        net.reset_state()
        expected = initial.copy()
        expected[[source, N+source]] += shift
        np.testing.assert_allclose(cell.V.value.to_decimal(u.mV), expected, rtol=0, atol=1e-10)
        print(f"CPU GoC run, initial perturbation {shift} mV", flush=True)
        result = net.run(dt=DT*u.ms, duration=(STEPS*DT)*u.ms)
        np.testing.assert_allclose(result.time.to_decimal(u.ms), np.arange(STEPS)*DT, atol=1e-10, rtol=0)
        samples = result.samples[GOC]
        v = np.asarray(samples[CV_VOLTAGE_RECORDING].values.to_decimal(u.mV)).reshape(STEPS, 2*N, cell.n_cv)
        soma = np.asarray(samples["soma"].values.to_decimal(u.mV)).reshape(STEPS, 2*N)
        check(np.isfinite(v).all() and v.dtype == np.float64, "Expected finite float64 CV traces")
        np.testing.assert_allclose(v[0], expected, atol=1e-10, rtol=0)
        np.testing.assert_allclose(soma[0], expected[:, 0], atol=1e-10, rtol=0)
        # The first sample precedes integration. Exclude it from all current tests.
        ev = gap.endpoint_voltage(samples[CV_VOLTAGE_RECORDING], STEPS)[1:]
        current = CONDUCTANCE_NS * (ev[..., 1] - ev[..., 0])
        np.testing.assert_array_equal(current[:, same_cv], 0.)
        return soma[1:, :N], soma[1:, N:], current

    sham, sham_off, i0 = run(0.)
    pulse, pulse_off, i1 = run(-10.)
    elapsed = perf_counter() - start
    peak = np.abs(i1).max(axis=0)
    # Isolate influence of the perturbed source from intrinsic dendritic activity.
    coupled = pulse - sham
    uncoupled = pulse_off - sham_off
    response = coupled - uncoupled
    direct = np.abs(response[:, targets]).max(axis=0)
    remote = np.arange(N) != source
    off_max = float(np.abs(uncoupled[:, remote]).max())
    change_i = np.abs(i1 - i0).max(axis=0)
    check(off_max < 1e-9, "Off-graph control had a remote response")
    check(np.all(direct > 1e-7), "Absent transfer to a directly coupled neighbor")
    check(np.all(peak[cross] > 1e-9) and np.all(change_i[adjacent] > 1e-7),
          "Missing reconstructed intercellular current")
    check(np.all(response[0, targets] < 0), "Unexpected first-step transfer direction")
    return dict(scope="Standalone electrical diagnostic on CPU. No synapses, external currents, "
                "granule input or chemical feedback. Neither a cloud current trace nor physiological validation.",
                full_spec_sha256=_input_digest(SPEC,MORPH), braincell=bc.__version__,
                runtime_sha256=_runtime_digest(ROOT/"vendor/braincell"), jax=jax.__version__,
                backend="cpu", precision=64, temperature_C=32, dt_ms=DT, steps=STEPS,
                analyzed_ms=[DT, (STEPS-1)*DT], elapsed_s=round(elapsed,3),
                design="70 GoCs with native junctions and 70 matched uncoupled copies in one population. "
                "Sorted-ID starting voltages linear from -66 to -64 mV for every CV. Compare reset runs "
                "with and without a -10 mV initial shift of the highest-degree cell and its control. "
                "Soma response is the perturbation effect with junctions minus the same effect without. "
                "Currents are reconstructed from coupled CV voltage differences after integration starts.",
                cells_per_arm=N, cv_per_cell=int(cell.n_cv), contacts=meta,
                distinct_cross_cell_pairs=sum(map(len,neighbors))//2, injected_current_pA=0,
                perturbed_id=int(ids[source]), direct_neighbors=len(targets),
                direct_contacts=int(adjacent.sum()),
                direct_neighbor_peak_abs_delta_mV={str(i):float(x) for i,x in zip(ids[targets],direct)},
                direct_first_step_delta_range_mV=[float(response[0,targets].min()),float(response[0,targets].max())],
                off_max_non_source_delta_mV=off_max, min_neighbor_peak_abs_delta_mV=float(direct.min()),
                max_neighbor_peak_abs_delta_mV=float(direct.max()),
                cross_contacts_over_1e_minus9_pA=int(np.sum(peak[cross] > 1e-9)),
                cross_peak_abs_pA=float(peak[cross].max()),
                source_incident_min_peak_abs_change_pA=float(change_i[adjacent].min()),
                source_incident_max_peak_abs_change_pA=float(change_i[adjacent].max()),
                same_cell_distinct_cv_over_1e_minus9_pA=int(np.sum(peak[~cross & ~same_cv] > 1e-9)),
                same_cell_same_cv_peak_abs_pA=float(peak[same_cv].max()), verdict="pass")


if __name__ == "__main__":
    with bs.environ.context(precision=64):
        report = measure()
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    Path(__file__).with_suffix(".json").write_text(output, encoding="utf-8")
    print(output)
