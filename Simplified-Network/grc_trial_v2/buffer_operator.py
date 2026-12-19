"""CPU-only static check of PF cuts in buffer_scan.py. No task files needed.

The dense check works directly in the mixed BrainCell point basis. An
independent test exercises the real load_law assembler with zero memory
weights and a known positive feedthrough, intercepting its matrix before
the CUDA solve. Neither experiment estimates integration accuracy or speed.
"""
import os
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from reduced import builder, u, bc
import buffer_scan as scan
from buffer_scan import bs, jax, jnp, st

HERE = Path(__file__).resolve().parent
OUT = HERE / "results/buffer/operator.json"
DTS = (.025, .0125)
TOL = 1.e-10  # absolute operator entries, inverse milliseconds
DIRECT = .125  # nS, synthetic stamp solely for the implementation check


def maximum(x):
    return float(np.max(np.abs(x)))


def schur(m, cv):
    """Eliminate all massless rows, retaining original CV order."""
    extra = np.setdiff1d(np.arange(len(m)), cv)
    return (m[np.ix_(cv, cv)] - m[np.ix_(cv, extra)] @
            np.linalg.solve(m[np.ix_(extra, extra)], m[np.ix_(extra, cv)]))


def build(model):
    return builder(model)(temperature_celsius=32., fold_pf=True).build().cell


def analytical_edge(k):
    # Two symmetric PF arms. The AA half of the first interface is shared.
    def half(length, diameter, ra):
        return .5*length*1.e-4*ra/(np.pi*(diameter*5.e-5)**2)

    pf = half(40., .15, 25.)
    return 1.e9 / (pf + (pf if k else half(18., .30, 100.)))


def dense_cut(source, mixed, full, parent, k):
    cv = source.dynamic_rows_np
    n = 14+k
    left, right = int(cv[n-1]), int(cv[n])
    joint = int(parent[right])
    if joint < 0 or joint in cv or parent[joint] != left or (parent == joint).sum() != 1:
        raise AssertionError("Unexpected PF boundary topology")
    # Delete both directions, with the diagonal in *its own* row. One
    # massless joint remains on the discarded side, attached to right.
    pruned = mixed.copy()
    for a, b in ((joint, left), (left, joint)):
        if pruned[a, b] >= 0:
            raise AssertionError("Expected a negative off-diagonal")
        pruned[a, a] += pruned[a, b]
        pruned[a, b] = 0.
    block = schur(pruned, cv)
    cross = max(maximum(block[:n, n:]), maximum(block[n:, :n]))
    if cross != 0.:
        raise ArithmeticError("Residual prefix-tail coupling")
    # Independent reference in CV space. For a sealed cut, subtract the
    # missing edge's local leakage contribution on each side of the cut.
    cap = np.asarray(source.row_capacitance_uF)[cv] * 1.e6  # pF
    g = analytical_edge(k)
    measured = -full[n-1, n] * cap[n-1]
    np.testing.assert_allclose(measured, g, rtol=1.e-12)
    prefix = full[:n, :n].copy()
    prefix[-1, -1] -= g/cap[n-1]
    tail = full[n:, n:].copy()
    tail[0, 0] -= g/cap[n]
    checks = dict(prefix_error_per_ms=maximum(prefix - block[:n, :n]),
                  tail_error_per_ms=maximum(tail - block[n:, n:]),
                  cross_per_ms=cross, row_sum_per_ms=maximum(block.sum(axis=1)))
    if max(checks.values()) > TOL:
        raise ArithmeticError((k, checks))
    row = dict(k=k, retained_CVs=n, upstream_row=left, boundary_row=joint,
               downstream_row=right, removed_nS=g, **checks)
    return pruned, block[:n, :n], row


def production_test(source, matrices, dt):
    """Intercept the CPU numerical matrix emitted by the actual scan code."""
    ks = np.arange(51)  # include the unmodified K=50 reference row
    count = len(ks)
    shape = (count, source.n_point)
    zeros = jnp.zeros(shape, dtype=jnp.float64)
    numeric = st._build_dhs_numeric_state(
        (zeros-65.)*u.mV, zeros*(u.ms**-1), zeros*(u.mV/u.ms), dt=dt*u.ms,
        static_source=source, static_cache=st._build_dhs_static_cache(source))
    # No integration. The only state needed by this single load stamp is
    # the resting CV voltage. The CPU stub receives the exact coefficients.
    fake = SimpleNamespace(pop_size=(count,), V=SimpleNamespace(
        value=jnp.full((count, 64), -65., dtype=jnp.float64)*u.mV))
    law = dict(weights_pA=[0.]*35, direct_nS=DIRECT, bias_pA=0.)
    fit = dict(tau_ms=[.04, .12, .4, 1.5, 6., 24.], dt_ms=dt,
               initial_mV=-65., voltage_scale_mV=100.,
               port={str(k): {"quadratic": law} for k in range(50)})
    with patch.object(st, "_solve_dhs_voltage_system", None), patch.object(
            scan.cable, "cable", lambda src, num, shape: num):
        scan.load_law(fake, fit, ks, dt, disconnect=True)
        result = st._solve_dhs_voltage_system(source, numeric, shape)
    diag, lower, upper = [np.asarray(u.get_mantissa(x)) for x in
                          (result.diags, result.lowers, result.uppers)]
    rhs = np.asarray(result.solves.to_decimal(u.mV))
    cv = source.dynamic_rows_np
    children, parents = source.edges_np.T
    cap = np.asarray(source.row_capacitance_uF)*1.e6
    errors = []
    for k, m in enumerate(matrices):
        # Independently predict the numerical stamp using dense mixed rows.
        expected = dt*m
        expected[cv, cv] += 1.
        target = np.zeros(source.n_point)
        target[cv] = -65.
        if k < 50:
            row = cv[13+k]
            coeff = dt*DIRECT/cap[row]
            expected[row, row] += coeff
            target[row] -= 65.*coeff
        observed = np.diag(diag[k, :-1])
        observed[children, parents] = lower[k, children]
        observed[parents, children] = upper[k, children]
        if k < 50:
            joint = parents[children == cv[14+k]].item()
            if lower[k, joint] != 0. or upper[k, joint] != 0.:
                raise ArithmeticError("A directed production cut was not exactly zero")
        errors.append((maximum(observed-expected), maximum(rhs[k, :-1]-target)))
    np.testing.assert_array_equal(diag[:, -1], 1.)
    if maximum(errors) > TOL:
        raise ArithmeticError((dt, max(errors)))
    return dict(dt_ms=dt, cases=count, max_matrix_error=float(np.max(errors, axis=0)[0]),
                max_rhs_error_mV=float(np.max(errors, axis=0)[1]),
                nonzero_directed_cut_stamps=0)


def main():
    bs.environ.set(precision=64)
    if jax.default_backend() != "cpu":
        raise RuntimeError("This check is CPU only")
    cell = build("ref")
    schedule = cell._node_scheduling_unchecked()
    src = st._build_dhs_static_source(cell, node_tree=cell.node_tree, scheduling=schedule)
    _, cv, matrix, _ = st._build_node_tree_axial_matrix(
        cell, node_tree=cell.node_tree, point_id_to_row=src.point_id_to_row_np)
    matrix = np.asarray(matrix)
    if matrix.dtype != np.float64 or len(cv) != 64:
        raise ValueError("Expected the double-precision full GrC")
    np.testing.assert_array_equal(cv, src.dynamic_rows_np)
    parent = np.full(src.n_point, -1)
    child, upstream = src.edges_np.T
    parent[child] = upstream
    np.testing.assert_array_equal(parent, schedule.parent_rows)
    full = schur(matrix, cv)
    direct = np.asarray(st.build_cv_axial_operator(
        cell, node_tree=cell.node_tree, scheduling=schedule))
    np.testing.assert_allclose(full, direct, rtol=0., atol=TOL)
    print("assembled", src.n_point, "points", len(cv), "dynamic", flush=True)

    cuts = [dense_cut(src, matrix, full, parent, k) for k in range(50)]
    rows = [row for _, _, row in cuts]
    real = build("cut37")
    real_cv = np.asarray(st.build_cv_axial_operator(
        real, node_tree=real.node_tree, scheduling=real._node_scheduling_unchecked()))
    np.testing.assert_allclose(real_cv, cuts[37][1], rtol=0., atol=TOL)
    matrices = [m for m, _, _ in cuts] + [matrix]
    assembled = [production_test(src, matrices, dt) for dt in DTS]
    summary = dict(
        scope="Static folded GrC cable only. No fitted load, neural trajectory, GPU or runtime timing.",
        procedure="Check all 50 cuts with dense Schur elimination, a sealed analytic CV end, "
                  "a real cut37 operator and the actual load_law numerical stamps on CPU. "
                  "The 51st row remains the intact reference.",
        braincell=bc.__version__, jax=jax.__version__, backend=jax.default_backend(),
        source_sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                       for f in (Path(__file__), HERE/"buffer_scan.py", HERE/"reduced.py",
                                 Path(st.__file__))},
        points=int(src.n_point), CVs=len(cv), tolerance=TOL, synthetic_direct_nS=DIRECT,
        braincell_reference_error_per_ms=maximum(full-direct),
        true_cut37_CVs=real.n_cv, true_cut37_error_per_ms=maximum(real_cv-cuts[37][1]),
        max_prefix_error_per_ms=max(x["prefix_error_per_ms"] for x in rows),
        max_tail_error_per_ms=max(x["tail_error_per_ms"] for x in rows),
        max_cross_per_ms=max(x["cross_per_ms"] for x in rows),
        production=assembled, cuts=rows)
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print({k:v for k,v in summary.items() if k not in ("cuts", "source_sha256")})


if __name__ == "__main__":
    main()
