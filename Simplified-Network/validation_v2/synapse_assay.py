"""CPU-only voltage-clamp checks on the operative BrainCell synapses.

Run from the repository root with the project environment:
    python -B Simplified-Network/validation_v2/synapse_assay.py
Output defaults to JSON on stdout. Pass --save to write the adjacent JSON.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "true"
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "vendor/braincell")]

import braincell
import brainstate as bs
import brainunit as u
import jax
import jax.numpy as jnp
import numpy as np

from cerebellar_reproduction import granular_layer as layer, paper_synapses as syn

INTERVALS = (3, 10, 20, 50)
SCHEDULES = ((), (0,), *((0, i) for i in INTERVALS), (0, 10, 20))
GRIDS = (0.05, 0.025, 0.0125)
HOLD_EXC, HOLD_INH = -70.0, -40.0
DURATION = 150
PATHS = {r.name: r.mechanisms for r in layer.ROUTES if r.mechanisms}
CLASSES = tuple(dict.fromkeys(cls for group in PATHS.values() for cls in group))


def scalar(x, unit=None):
    if unit is not None:
        x = x.to_decimal(unit)
    return float(np.asarray(x).reshape(-1)[0])


def parameters(s):
    fields = {"U": None, "tau_rec": u.ms, "tau_facil": u.ms, "tau_1": u.ms,
              "Cdur": u.ms, "E_rev": u.mV, "g_max": u.nS, "g_max_alpha1": u.nS,
              "g_max_alpha6": u.nS, "g_max_factor": None, "v0_block": u.mV,
              "k_block": u.mV, "q10_diffusion": None, "q10_channel": None,
              "Tmax": u.mM, "M": None, "release_distance": u.um}
    d = {name: scalar(getattr(s, name), unit) for name, unit in fields.items()
         if hasattr(s, name)}
    return dict(d, uses_diffusion=s.uses_diffusion, history_size=s.history_size)


def receptor_groups(s):
    if hasattr(s, "alpha1_states"):
        groups = [s.alpha1_states]
        if hasattr(s, "alpha6_states"):
            groups.append(s.alpha6_states)
        return groups
    if hasattr(s, "C0"):
        return [(s.C0, s.C1, s.C2, s.D, s.O)]
    return [(s.C, s.O, s.D)]


def record(cls, dt):
    """One vector of isolated contacts. Column zero is an untriggered control."""
    n = round(DURATION / dt)
    drive = np.zeros((n, len(SCHEDULES)), dtype=np.float64)
    for col, schedule in enumerate(SCHEDULES):
        for t in schedule:
            drive[round(t / dt), col] = 1
    pulses = jnp.asarray(drive)
    s = cls((len(SCHEDULES),), temperature_celsius=32.0)
    s.init_state()
    hold = HOLD_INH if hasattr(s, "alpha1_states") else HOLD_EXC
    voltage = hold * u.mV
    groups = receptor_groups(s)

    def step(k):
        with bs.environ.context(t=k * dt * u.ms, dt=dt * u.ms):
            s.apply_events(pulses[k] * u.uS, voltage)
            s.pre_integral(voltage)
            probs = [jnp.stack([state.value for state in group], axis=0) for group in groups]
            mass_error = jnp.max(jnp.stack([jnp.abs(p.sum(axis=0) - 1) for p in probs]))
            # Sign convention for reported clamp currents is outward-positive.
            return dict(g=s.g.to_decimal(u.nS), current=-s.current(voltage).to_decimal(u.pA),
                        irev=s.current(s.E_rev).to_decimal(u.pA),
                        minus30=-s.current(-30.0 * u.mV).to_decimal(u.pA),
                        plus50=-s.current(50.0 * u.mV).to_decimal(u.pA),
                        alpha6=(s.g_alpha6.to_decimal(u.nS) if hasattr(s, "alpha6_states")
                                else jnp.zeros_like(s.y.value)),
                        mass_error=mass_error, min_prob=jnp.min(jnp.concatenate(probs)),
                        u_state=s.u_state.value, y=s.y.value, z=s.z.value)

    @bs.transform.jit
    def integrate():
        return bs.transform.for_loop(step, jnp.arange(n))

    r = {k: np.asarray(v) for k, v in integrate().items()}
    if r["g"].dtype != np.float64 or not all(np.isfinite(v).all() for v in r.values()):
        raise ValueError(f"{cls.__name__}: expected finite float64 values")
    np.testing.assert_allclose(r["g"][:, 0], 0, atol=1e-12)
    np.testing.assert_allclose(r["irev"], 0, atol=1e-12)
    if r["g"].min() < -1e-10 or r["min_prob"].min() < -1e-10 or r["mass_error"].max() > 1e-9:
        raise ValueError(f"{cls.__name__}: invalid conductance or receptor probabilities")
    if np.max(r["g"][:, 1]) <= 0 or np.min(r["current"] * np.sign(hold - scalar(s.E_rev, u.mV))) < -1e-10:
        raise ValueError(f"{cls.__name__}: current polarity or activation failure")
    return s, hold, r


def summarize(current, dt):
    """100 ms signed charge and peak from right-endpoint samples, no latency."""
    n = round(100 / dt)
    first = current[:n, 1]
    k = int(np.argmax(np.abs(first)))
    polarity = np.sign(first[k])
    ratio = {}
    for col, interval in enumerate(INTERVALS, 2):
        t = round(interval / dt)
        np.testing.assert_allclose(current[:t, col], current[:t, 1], atol=1e-11, rtol=0)
        extra = current[t:t+n, col] - current[t:t+n, 1]
        ratio[str(interval)] = float(np.max(polarity * extra) / abs(first[k]))
    return dict(peak_pA=float(first[k]), peak_ms=(k + 1) * dt,
                charge_100ms_fC=float(first.sum() * dt), incremental_peak_ratio=ratio)


def donor_states(schedule):
    """Independent scalar recurrence for the ModelDB 266806 AA/PF mechanism.

    Morphology_1/mod_files/GOLGI_Ampa_pf_aa_det_vi.mod, lines 186-216,
    with the overrides in Morphology_1/Synapses.py, commit 2dedfcd3d6.
    No NMODL runtime is invoked. Inputs are separated by more than Cdur.
    """
    active = depleted = facilitation = previous = 0.0
    values = []
    for time in schedule:
        interval = time - previous
        a, b = np.exp(-interval / 30.0), np.exp(-interval / 35.1)
        depleted = depleted * b + active * (b - a) * 35.1 / (35.1 - 30)
        active *= a
        v = facilitation * np.exp(-interval / 54.0)
        facilitation = v + 0.4 * (1 + 30*v) * (np.exp(-5*v) - np.exp(-5))
        active += facilitation * (1 - depleted - active)
        values.append((facilitation, active, depleted))
        previous = time
    return np.array(values)


def resources(name, r, dt, tau):
    tol = 1e-10
    violations, donor_errors = set(), []
    minimum = 1.0
    for col, times in enumerate(SCHEDULES[1:], start=1):
        steps = np.rint(np.array(times) / dt).astype(int)
        fac, y, z = (r[field][steps, col] for field in ("u_state", "y", "z"))
        # The active pool is stored at event boundaries. Remove residual y
        # before calling an increment new release, even at the third pulse.
        delta = y - np.r_[0, y[:-1] * np.exp(-np.diff(times) / tau)]
        minimum = min(minimum, float(delta.min()))
        if not np.all((fac >= -tol) & (fac <= 1 + tol)):
            violations.add("facilitation_outside_unit_interval")
        if min(y.min(), z.min(), (1-y-z).min()) < -tol:
            violations.add("negative_resource_fraction")
        if np.min(delta) < -tol:
            violations.add("negative_new_release")
        if name in ("GoCAMPA_AA2020", "GoCAMPAPF2020"):
            donor_errors.append(float(np.abs(np.column_stack((fac, y, z)) - donor_states(times)).max()))
    return dict(verdict="fail" if violations else "pass", violations=sorted(violations),
                minimum_new_release=minimum, triplet_10ms_delta_y=delta.tolist(),
                donor_scalar_max_absolute_error=max(donor_errors, default=None))


def run_grid(dt):
    records = {}
    measures = {}
    for cls in CLASSES:
        s, hold, r = record(cls, dt)
        name = cls.__name__
        records[name] = r["current"]
        e = dict(parameters=parameters(s), hold_mV=hold,
                 peak_g_nS=float(np.max(r["g"][:, 1])), **summarize(r["current"], dt),
                 max_receptor_mass_error=float(r["mass_error"].max()),
                 min_receptor_probability=float(r["min_prob"].min()),
                 max_u=float(r["u_state"].max()), min_available_after_event=float((1-r["y"]-r["z"]).min()))
        e["resource_check"] = resources(name, r, dt, e["parameters"]["tau_1"])
        if hasattr(s, "magnesium_block"):
            e["peak_at_minus30_pA"] = float(r["minus30"][:, 1].min())
            e["peak_at_plus50_pA"] = float(r["plus50"][:, 1].max())
            np.testing.assert_allclose(s.magnesium_block(-20.0 * u.mV), 0.5, atol=1e-12)
        if hasattr(s, "alpha6_states"):
            e["alpha6_fraction_charge_100ms"] = float(
                r["alpha6"][:round(100/dt), 1].sum() / r["g"][:round(100/dt), 1].sum())
        measures[name] = e
    routes = {}
    for tag, classes in PATHS.items():
        names = [c.__name__ for c in classes]
        total = sum(records[k] for k in names)
        routes[tag] = dict(receptors=names, hold_mV=measures[names[0]]["hold_mV"],
                           **summarize(total, dt))
    return measures, routes


def stress(single):
    results = {}
    for spec in ("spec", "local-v1/spec", "feedback-v1/spec", "legacy-feedback-v1/spec"):
        path = ROOT / "Simplified-Network/data" / spec / "connectivity/golgi_to_golgi.npz"
        with np.load(path) as z:
            pairs = z["cell_pairs"]
        keep = pairs[:, 0] != pairs[:, 1]
        _, mult = np.unique(pairs[keep], axis=0, return_counts=True)
        q = np.percentile(mult, [0, 50, 100])
        results[spec] = dict(directed_cross_cell_pairs=len(mult), excluded_self_rows=int((~keep).sum()),
                             multiplicity_min_median_max=q.tolist(),
                             ideal_peak_nS_min_median_max=(q * single["peak_g_nS"]).tolist(),
                             ideal_peak_pA_min_median_max=(q * single["peak_pA"]).tolist(),
                             ideal_charge_fC_min_median_max=(q * single["charge_100ms_fC"]).tolist(),
                             table_sha256=sha256(path.read_bytes()).hexdigest())
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    opts = parser.parse_args()
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise RuntimeError("CPU double precision is required")
    data = [run_grid(dt) for dt in GRIDS]
    mech, routes = data[-1]
    failures = {str(dt): [name for name, row in mechanisms.items()
                          if row["resource_check"]["verdict"] == "fail"]
                for dt, (mechanisms, _) in zip(GRIDS, data, strict=True)}
    report = dict(resource_conservation_verdict="fail" if any(failures.values()) else "pass",
                  resource_failures_by_dt_ms=failures,
                  resource_criterion="Require u in [0,1], nonnegative y, z, 1-y-z and new release. Tolerance 1e-10.",
                  receptor_probability_checks="pass",
                  runtime=dict(braincell=braincell.__version__, brainstate=bs.__version__,
                               jax=jax.__version__, backend="cpu", precision="float64"),
                  sources={Path(m.__file__).name: sha256(Path(m.__file__).read_bytes()).hexdigest()
                           for m in (syn, layer)} | {"synapse_assay.py": sha256(Path(__file__).read_bytes()).hexdigest()},
                  protocol=dict(temperature_C=32, grids_ms=GRIDS, report_dt_ms=GRIDS[-1],
                                pulses_ms=SCHEDULES, sample="post-update at right boundary",
                                polarity="outward positive", window_ms=100,
                                ratio="peak of pair minus unpaired tail / peak of unpaired trace",
                                parameter_units="ms, nS, mV, mM and micrometres"),
                  mechanisms=mech, routes=routes,
                  grid_checks={str(dt): {tag: {k: row[k] for k in ("peak_pA", "charge_100ms_fC",
                                                               "incremental_peak_ratio")}
                                         for tag, row in tab.items()}
                               for dt, (_, tab) in zip(GRIDS[:-1], data[:-1], strict=True)},
                  ideal_synchronous_goc_to_goc=stress(mech["GoCGABAAlpha1"]),
                  caveat="Deterministic local currents. No cell, cable, event delay or experimental fit.")
    output = json.dumps(report, allow_nan=False, indent=2) + "\n"
    if opts.save:
        Path(__file__).with_suffix(".json").write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
