"""CPU-only characterization of the eliminated, active distal PF as a one-port.

Reference measurements come from pf_port_reference.py. Fit on dev, freeze
coefficients, then apply to challenge with no teacher-provided currents or
distal voltages. All inputs after the initial state are *clamped voltages*
from the detailed 64-CV reference. This script does not predict spikes,
measure speedup, install code in BrainCell or certify closed-loop stability.
"""
from hashlib import sha256
import csv
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
REF = HERE / "results/port_reference"
OUT = HERE / "results/load_screen"
KEEPS = (0, 3, 6, 9, 13)
DT = .025
V0 = -65.
REV = -60.
TAU = np.array([.04, .12, .4, 1.5, 6., 24.])
DECAY = np.exp(-DT / TAU)
V_SCALE = 100.
RIDGE = 1.e-6  # mean squared, standardised regressors, no intercept penalty
KINDS = ("cut", "passive", "rc_fit", "linear", "quadratic")
CENTRES = ("aa117", "pf50", "pf110", "pf170", "pf250")
BIAS = np.array([-75., -65., -60., -50., -40., -20., 0., 30.])


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def cylinder(length_um, diameter_um, ra, gleak):
    # Electrical folded PF has twice the area at the original diameter.
    area = np.pi * diameter_um * length_um * 1.e-8  # cm²
    r = ra * length_um * 1.e-4 / (np.pi * (diameter_um * .5e-4)**2)
    return r, area * 1.e6, gleak * area * 1.e9  # ohm, pF, nS


PF = cylinder(40., .15, 25., 3.5301616e-7)
AA = cylinder(18., .3, 100., 9.364092125e-5)


def geometry(k):
    rp, cp, gp = AA if k == 0 else PF
    return 2.e9 / (rp + PF[0]), cp, gp, 1.e9 / rp


def load(bank):
    path = REF / f"{bank}.npz"
    report = json.loads((REF/"summary.json").read_text(encoding="utf8"))
    if digest(path) != report["banks"][bank]["sha256"]:
        raise ValueError("Port reference checksum mismatch")
    with np.load(path, allow_pickle=False) as f:
        cases = f["cases"].tolist()
        t = f["t_ms"]
        col = np.searchsorted(f["keep"], KEEPS)
        np.testing.assert_array_equal(f["keep"][col], KEEPS)
        np.testing.assert_allclose(f["g_nS"][col], [geometry(k)[0] for k in KEEPS], rtol=1.e-8)
        v = f["V_mV"][:, :, col].astype(np.float64)
        i = f["I_pA"][:, :, col].astype(np.float64)
    n, duration = {"dev": (25, 120.), "challenge": (60, 240.)}[bank]
    np.testing.assert_allclose(t, np.arange(round(duration/DT)+1)*DT, rtol=0., atol=1.e-8)
    if len(set(cases)) != n or len(cases) != n or v.shape != i.shape or v.shape != (len(t), n, len(KEEPS)):
        raise ValueError("Unexpected case bank or axis order")
    if not np.isfinite(v).all() or not np.isfinite(i).all():
        raise ValueError("Nonfinite input")
    np.testing.assert_allclose(v[0], V0, atol=1.e-8, rtol=0.)
    np.testing.assert_allclose(i[0], 0., atol=1.e-8)
    return cases, v, i


def passive(v, k):
    """Same remaining PF mesh, leak, capacitance, resistance and sealed tip.

    Backward Euler of all discarded passive segments. The positive direct
    term follows by eliminating the tridiagonal tail at a single step.
    """
    g0, *_ = geometry(k)
    r, cap, leak = PF
    length = 50-k
    c = cap/DT
    g = np.r_[g0, np.full(length-1, 1.e9/r)]
    matrix = np.diag(c + leak + g + np.r_[g[1:], 0.])
    matrix -= np.diag(g[1:], 1) + np.diag(g[1:], -1)
    rhs = np.zeros(length)
    rhs[0] = g0
    advance = np.linalg.solve(matrix, np.column_stack((c*np.eye(length), rhs)))
    state = np.full((length+1, v.shape[1]), V0-REV)
    y = np.empty_like(v[1:])
    for j, x in enumerate(v[1:]):
        state[-1] = x - REV
        state[:-1] = advance @ state
        y[j] = g0 * (x - REV - state[0])
    direct = float(g0 * (1. - advance[0, -1]))
    if not 0. < direct < g0:
        raise ArithmeticError("Nonpositive implicit coefficient")
    return y, direct


def history(v):
    """Only previous applied voltages enter these regressors.

    At step n, each memory includes V[n-1] and no current or future sample.
    The first sample is the common -65 mV initial state.
    """
    z = (v[:-1] - V0) / V_SCALE
    out = np.empty((*z.shape, len(TAU) + 1))
    out[..., 0] = z
    h = np.zeros((z.shape[1], len(TAU)))
    for j, x in enumerate(z):
        h = DECAY*h + (1. - DECAY)*x[:, None]
        out[j, :, 1:] = h
    return out


def terms(x, quadratic):
    if not quadratic:
        return x
    # Produce the upper-triangle monomials in a fixed, documented order.
    a, b = np.triu_indices(x.shape[-1])
    return np.concatenate([x, x[..., a]*x[..., b]], axis=-1)


def fit_rc(v, i, x):
    """Incrementally passive fit: offset plus nonnegative admittances.

    Columns are the retained voltage relative to V0, and the new voltage
    minus each lagged lowpass voltage. Each high-pass branch has a stable
    pole and nonnegative real part. The free DC offset is not a passive
    element. Solve the seven-weight NNLS exactly over all active subsets.
    """
    target = i[1:].ravel()
    design = (v[1:] - V0).reshape(-1, 1) - V_SCALE*x.reshape(-1, x.shape[-1])
    design[:, 0] = (v[1:] - V0).ravel()
    mean = design.mean(0)
    design -= mean
    gram = design.T @ design
    rhs = design.T @ (target-target.mean())
    w = np.zeros(len(rhs))
    loss = 0.
    for mask in range(1, 1 << len(rhs)):
        keep = np.flatnonzero(mask & (1 << np.arange(len(rhs))))
        trial = np.zeros_like(w)
        trial[keep] = np.linalg.solve(gram[np.ix_(keep, keep)], rhs[keep])
        score = float(trial @ (gram @ trial - 2.*rhs))
        if trial.min() >= 0. and score < loss:
            w, loss = trial, score
    return dict(direct_nS=float(w.sum()), bias_pA=float(target.mean()-mean @ w),
                weights_pA=(V_SCALE*np.r_[w.sum(), -w[1:]]).tolist(),
                quadratic=False, nonnegative_conductances_nS=w.tolist())


def fit(v, i, direct, x, quadratic):
    """Learn the history current after subtracting the implicit feedthrough."""
    target = (i[1:] - direct*np.diff(v, axis=0)).ravel()
    design = terms(x.reshape(-1, x.shape[-1]), quadratic)
    mean, scale = design.mean(0), design.std(0)
    if np.min(scale) <= 1.e-12:
        raise ArithmeticError("Degenerate training matrix")
    design = (design - mean)/scale
    gram = design.T @ design / len(design)
    coef = np.linalg.solve(gram + RIDGE*np.eye(len(gram)), design.T @ (target - target.mean())/len(design))
    w = coef/scale
    return dict(direct_nS=direct, bias_pA=float(target.mean()-mean @ w), weights_pA=w.tolist(),
                quadratic=quadratic)


def evaluate(v, x, model):
    ans = model["direct_nS"]*np.diff(v, axis=0) + model["bias_pA"]
    for a in range(0, x.shape[1], 8):
        part = slice(a, a+8)
        ans[:, part] += terms(x[:, part], model["quadratic"]) @ np.asarray(model["weights_pA"])
    return ans


def stability(model, k):
    """Diagnostic only: passive CV with its upstream neighbour clamped or absent.

    Linearize the coupled voltage and memory update about each imposed bias.
    A constant external current holds that equilibrium. Inject no active
    channels into the retained CV. A unit-circle crossing warns about this
    *test circuit*, never certifies or invalidates the whole active network.
    """
    _, cap, leak, left = geometry(k)
    coeff = np.asarray(model["weights_pA"])
    n = len(TAU)+1
    quadratic = np.zeros((n, n))
    if model["quadratic"]:
        quadratic[np.triu_indices(n)] = coeff[n:]
    base = cap/DT + model["direct_nS"]
    # State is (V_old, h_old). Memory is advanced from V_old before
    # the new implicit voltage is evaluated, with no future terms.
    change = np.diag(np.r_[1./V_SCALE, DECAY])
    change[1:, 0] = (1.-DECAY)/V_SCALE
    radii, isolated, currents = {}, {}, {}
    for v in BIAS:
        x = np.full(n, (v-V0)/V_SCALE)
        grad = coeff[:n] + (quadratic + quadratic.T) @ x
        for coupling, table in [(left, radii), (0., isolated)]:
            denom = base + coupling + leak
            jac = change.copy()
            jac[0] = -(grad @ change)/denom
            jac[0, 0] += base/denom
            table[str(v)] = float(np.max(np.abs(np.linalg.eigvals(jac))))
        currents[str(v)] = float(model["bias_pA"] + terms(x, model["quadratic"]) @ coeff)
    return dict(clamped_neighbour_radius=radii, isolated_parent_radius=isolated,
                fixed_voltage_steady_current_pA=currents,
                clamped_neighbour_warnings_mV=[float(v) for v, r in radii.items() if r >= 1.],
                isolated_parent_warnings_mV=[float(v) for v, r in isolated.items() if r >= 1.])


def rms(a):
    return float(np.sqrt(np.mean(a*a)))


def mask_spikes(v):
    # Window [-0.5, +1.5] ms around upward crossings, truncated at the
    # ends of each trial. Count a sample once even if windows overlap.
    n = len(v)-1
    up = (v[:-1] < -20.) & (v[1:] >= -20.)
    a, b = np.nonzero(up)
    edges = np.zeros((n+1, v.shape[1]), np.int32)
    np.add.at(edges, (np.maximum(a-round(.5/DT), 0), b), 1)
    np.add.at(edges, (np.minimum(a+round(1.5/DT)+1, n), b), -1)
    return np.cumsum(edges[:-1], axis=0)>0, up.sum(axis=0)


def metrics(y, truth, spikes):
    err = y-truth
    if not np.isfinite(err).all():
        raise FloatingPointError("Nonfinite prediction")
    rmse = rms(err)
    base = rms(truth)
    charge = np.sum(err, axis=0)*DT
    return dict(rmse_pA=rmse, target_rms_pA=base,
                rmse_over_target_rms=rmse/base if base else None,
                mean_error_pA=float(err.mean()),
                max_abs_error_pA=float(np.abs(err).max()),
                mean_abs_net_charge_error_fC=float(np.abs(charge).mean()),
                peak_abs_net_charge_error_fC=float(np.max(np.abs(charge))),
                event_window_rmse_pA=rms(err[spikes]) if spikes.any() else None,
                outside_event_window_rmse_pA=rms(err[~spikes]) if (~spikes).any() else None)


def groups(bank, cases):
    if bank == "dev":
        return {"all": np.arange(len(cases))}
    keys = {"all": np.ones(len(cases), bool),
            "unstimulated": np.array([s == "unstimulated" for s in cases]),
            "steps": np.array([s.startswith("long") for s in cases]),
            "paired_off": np.array([s.startswith("input") and s.endswith("_0") for s in cases]),
            "paired_on": np.array([s.startswith("input") and s.endswith("_1") for s in cases])}
    np.testing.assert_array_equal([a.sum() for a in keys.values()], [60, 1, 19, 20, 20])
    return {g:np.flatnonzero(mask) for g, mask in keys.items()}


def panel(bank, params, rows):
    cases, voltage, current = load(bank)
    data = {}
    for col, k in enumerate(KEEPS):
        v = np.ascontiguousarray(voltage[:, :, col])
        truth = np.ascontiguousarray(current[:, :, col])
        passive_i, direct = passive(v, k)
        history_bank = history(v)
        event, counts = mask_spikes(v)
        key = str(k)
        if bank == "dev":
            params[key] = {name:fit(v, truth, direct, history_bank, name == "quadratic")
                           for name in ("linear", "quadratic")}
            params[key]["rc_fit"] = fit_rc(v, truth, history_bank)
        by_method = {}
        for method in KINDS:
            if method == "cut":
                y = np.zeros_like(passive_i)
            elif method == "passive":
                y = passive_i
            else:
                model = params[key][method]
                if method != "rc_fit" and not np.isclose(model["direct_nS"], direct):
                    raise ValueError("Changed timestep or geometry")
                y = evaluate(v, history_bank, model)
                # Causal prefix identity. A prefix from a single cell must
                # not depend on other trials, on future voltage or on labels.
                prefix = v[:len(v)//2, :1].copy()
                test = evaluate(prefix, history(prefix), model)
                np.testing.assert_allclose(y[:len(test), :1], test, rtol=1.e-9, atol=1.e-9)
            by_method[method] = {}
            for group, ix in groups(bank, cases).items():
                by_method[method][group] = dict(
                    cases=int(ix.size), events=int(counts[ix].sum()),
                    **metrics(y[:, ix], truth[1:, ix], event[:, ix]))
            for j, case in enumerate(cases):
                rows.append(dict(bank=bank, keep=k, method=method, case=case,
                                 events=int(counts[j]), **metrics(y[:, j], truth[1:, j], event[:, j])))
        data[key] = dict(port=CENTRES[col], method=by_method)
        print(bank, k, "RMS pA", KINDS,
              [round(by_method[m]["all"]["rmse_pA"], 5) for m in KINDS], flush=True)
    return data


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    params, rows = {}, []
    dev = panel("dev", params, rows)
    common = dict(script_sha256=digest(Path(__file__)), train_sha256=digest(REF/"dev.npz"),
                  train="All 25 dev traces. Clamp-only subsets explored on the same dev bank.",
                  dt_ms=DT, initial_mV=V0, tau_ms=TAU.tolist(), voltage_scale_mV=V_SCALE,
                  ridge=RIDGE, numpy_version=np.__version__, arithmetic="float64",
                  features="z=(V[n-1]-V0)/100, h=a*h_prev+(1-a)*z with h0=0. "
                           "Use [z,h] then optionally all upper triangular products in row order. "
                           "I[n]=direct*(V[n]-V[n-1])+bias+dot(features,weights). "
                           "Fit per port on every non-initial time sample. Outward pA.")
    write_json(OUT/"fits.json", dict(**common, port=params))
    frozen = json.loads((OUT/"fits.json").read_text(encoding="utf8"))["port"]
    checks = {k:{name:stability(model, int(k)) for name, model in pair.items()}
              for k, pair in frozen.items()}
    for pair in checks.values():
        rc = pair["rc_fit"]
        if rc["clamped_neighbour_warnings_mV"] or rc["isolated_parent_warnings_mV"]:
            raise ArithmeticError("Unexpected RC instability")
    challenge = panel("challenge", frozen, rows)
    with (OUT/"cases.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    report = dict(**common, challenge_sha256=digest(REF/"challenge.npz"),
        fits_sha256=digest(OUT/"fits.json"), cases_sha256=digest(OUT/"cases.csv"),
        scope="Offline one-port screen with prescribed proximal voltage. Not a replacement network. "
              "Only challenge is held out from both basis exploration and fitting. "
              "Paired conditions share inputs. These are not independent animal data.",
        conventions="Keep counts exact PF CVs upstream of the artificial boundary. "
                    "0 replaces all PF at AA117, a potential AA-only proxy. "
                    "13 retains PF250. These are proposed locations, not 5 anatomical cohorts. "
                    "Original voltage and current recorded at t=0 are not scored. "
                    "Equal weighting of time samples. Event window -0.5 to 1.5 ms from "
                    "upward -20 mV crossing of imposed voltage. pA*ms is fC.",
        baselines="cut imposes zero axial current. passive removes active channels only, "
                  "preserves full remaining mesh, area, capacitance, leak and sealed end. "
                  "rc_fit uses a bias and nonnegative DC and high-pass conductances. "
                  "linear and quadratic retain the passive direct term but fit signed history effects. "
                  "Current is from retained into discarded cable, summed over both arms.",
        stability_scope="Fixed-pole history filter has finite output for any bounded clamped input. "
                        "Stability check linearizes a single retained passive CV coupled to the learned "
                        "load with a fixed proximal neighbour at each imposed bias. A second sensitivity check "
                        "removes that neighbour, leaving the parent passive leak only. Radius >=1 is a warning. "
                        "Other voltages, active membrane currents and feedback loops are untested. "
                        "No guarantee of passivity, spike preservation or computational savings.",
        history_pole_max=float(DECAY.max()), stability=checks, dev=dev, challenge=challenge)
    write_json(OUT/"summary.json", report)


if __name__ == "__main__":
    main()
