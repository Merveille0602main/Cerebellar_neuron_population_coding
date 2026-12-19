"""Identify the old 20-CV boundary-current error using archived 114-CV voltages.

The archived PF30 waveform is imposed at the same port for every comparison.
The first comparison removes all distal active mechanisms at fixed geometry.
The second compresses the passive geometry. Neither re-simulates spikes.
Run with python -B diagnose_load.py. The only output is results/load.json.
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIM = HERE.parent
OLD = SIM / "grc20_paired"
CHANNELS = SIM / "assets/braincell/examples/neuron_compare/cell/grc_ma2020"
SRC = SIM.parent / "src/cerebellar_reproduction"
DIAMETER_UM = 0.15
CM_UF_CM2 = 1.0
LEAK_S_CM2 = 3.5301616e-7
E_LEAK_MV = -60.0
FOLDED = (40.0, 25.0)  # electrical length in um, axial resistivity in ohm cm
REFERENCE = [FOLDED] * 48
TOL_MV = 1e-8


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def passive(port, tail, dt, initial, check=None):
    """Implicit Euler with an imposed proximal CV centre and a sealed far tip.

    port is in mV with shape (time, protocol). Axial edges use the sum of
    half of each adjacent CV resistance. Units are nS, pF, ms, mV and pA.
    Optionally validate all tail voltages against independent archived traces.
    """
    length, ra = np.array([FOLDED, *tail], dtype=float).T
    resistance = ra * length * 1e-4 / (np.pi * (DIAMETER_UM * 1e-4 / 2)**2)
    g = 2e9 / (resistance[1:] + resistance[:-1])
    area_cm2 = np.pi * DIAMETER_UM * length[1:] * 1e-8
    leak = area_cm2 * LEAK_S_CM2 * 1e9
    storage = area_cm2 * CM_UF_CM2 * 1e6 / dt
    matrix = np.diag(g + np.r_[g[1:], 0.] + leak + storage)
    matrix -= np.diag(g[1:], 1) + np.diag(g[1:], -1)
    # Solve the invariant linear map once, using voltage relative to E_leak.
    coupling = np.zeros(len(g))
    coupling[0] = g[0]
    transfer = np.linalg.solve(matrix, np.column_stack((np.diag(storage), coupling)))
    state = np.full((len(g) + 1, port.shape[1]), initial - E_LEAK_MV)
    first = np.empty_like(port)
    errors = np.zeros(len(g))
    for t, drive in enumerate(port):
        if t:
            state[-1] = drive - E_LEAK_MV
            state[:-1] = transfer @ state
        first[t] = state[0] + E_LEAK_MV
        if check is not None:
            residual = np.abs(state[:-1] + E_LEAK_MV - check[t])
            errors = np.maximum(errors, residual.max(axis=1))
    if check is not None:
        np.testing.assert_allclose(errors, 0., rtol=0, atol=TOL_MV)
    return g[0] * (port - first), float(g[0]), errors


def comparison(active, long, short):
    def rms(a):
        return float(np.sqrt(np.mean(a**2)))

    a, b = rms(active - long), rms(long - short)
    return dict(active48_vs_passive48_rms_pA=a, passive48_vs_passive4_rms_pA=b,
                active48_vs_passive4_rms_pA=rms(active - short),
                rms_ratio=a / b if b else None)


def run(dt):
    archive = OLD / "results" / f"traces_{dt}.npz"
    protocol = OLD / "results" / f"protocol_{dt}.json"
    cfg = json.loads(protocol.read_text(encoding="utf-8"))
    paths = (OLD / "grc20.py", OLD / "run_pair.py", SRC / "paper_granule_cell.py",
             SRC / "paper_synapses.py", CHANNELS / "grc_full_parameters.py")
    if {p.name: digest(p) for p in paths} != cfg["sources"]:
        raise ValueError("Legacy sources differ from the archived protocol")
    names = [c["name"] for c in cfg["cases"]]
    short = cfg["loads"]
    if cfg["dt_ms"] != dt or len(short) != 4 or len(set(names)) != len(names):
        raise ValueError("Unexpected protocol")
    np.testing.assert_allclose(sum(x[0] for x in short), len(REFERENCE) * FOLDED[0])
    with np.load(archive, allow_pickle=False) as z:
        t = z["t"]
        np.testing.assert_allclose(t, np.arange(round(cfg["duration_ms"]/dt)) * dt,
                                   rtol=0, atol=1e-8)
        v = z["full_pf30"]
        far = z["full_pf50"]
        own = z["reduced_pf30"]
        loads = np.stack([z[f"reduced_load{i}"] for i in range(4)], axis=1)
        for x in (v, far, own, *loads.transpose(1, 0, 2)):
            if (x.shape != (len(t), len(names)) or x.dtype != np.float64
                    or not np.isfinite(x).all()):
                raise ValueError("Unexpected voltage shape, precision or nonfinite values")
            np.testing.assert_allclose(x[0], cfg["initial_mV"], rtol=0, atol=TOL_MV)
        symmetry = max(float(np.max(np.abs(z[f"full_pf{i}"] - z[f"full_mirror{i}"])))
                       for i in (30, 50))
        np.testing.assert_allclose(symmetry, 0., rtol=0, atol=TOL_MV)
        rest = names.index("rest")
        gradient = {k: float(z["reduced_" + k][-1, rest] - z["full_" + k][-1, rest])
                    for k in ("soma", "ais", "aa63", "aa117", "pf10", "pf30")}

    _, _, err = passive(own, short, dt, cfg["initial_mV"], check=loads)
    long_i, g, _ = passive(v, REFERENCE, dt, cfg["initial_mV"])
    short_i, g4, _ = passive(v, short, dt, cfg["initial_mV"])
    active_i = g * (v - far)
    currents = (active_i, long_i, short_i)
    return dict(dt_ms=dt, initial_mV=cfg["initial_mV"], temperature_C=cfg["temperature_C"],
                duration_ms=cfg["duration_ms"], n_times=len(t), n_cases=len(names),
                input_sha256={p.name: digest(p) for p in (protocol, archive)},
                legacy_sources_sha256=cfg["sources"], passive4_length_um_ra_ohm_cm=short,
                checks=dict(port_symmetry_max_mV=symmetry,
                            passive4_own_drive_max_error_per_cv_mV=err.tolist(),
                            tolerance_mV=TOL_MV),
                axial_g_nS=dict(original_folded=g, compressed=g4),
                pooled=comparison(*currents),
                last_rest_sample=dict(time_ms=float(t[-1]),
                                      port_pA={k: float(i[-1, rest]) for k, i in zip(
                                          ("active48", "passive48", "passive4"), currents)},
                                      old20_minus_old114_unclamped_mV=gradient),
                by_case={name: comparison(*(i[:, j] for i in currents))
                         for j, name in enumerate(names)})


def main():
    results = [run(dt) for dt in (0.025, 0.0125)]
    if results[0]["passive4_length_um_ra_ohm_cm"] != results[1]["passive4_length_um_ra_ohm_cm"]:
        raise ValueError("Passive load differs between resolutions")
    report = dict(
        scope="Legacy grc20_paired traces only. This does not test calibrated_v1.",
        method="Impose archived full_pf30 voltage on each tail. Infer active current from "
               "archived full_pf30 minus full_pf50 times the axial conductance of both arms. "
               "Positive current flows distally. Passive tails use implicit Euler.",
        primary="RMS current differences over all protocol-time samples with equal weight. "
                "Compare active48 to passive48 at fixed grid and passive48 to passive4 "
                "at fixed channel inventory. The ratio is descriptive.",
        limits="Clamping prevents feedback onto the source. Current differences need not "
               "add in RMS. This cannot apportion spike errors, identify individual "
               "channels, establish equilibrium or validate network function.",
        parameters=dict(diameter_um=DIAMETER_UM, cm_uF_cm2=CM_UF_CM2, leak_S_cm2=LEAK_S_CM2,
                        leak_reversal_mV=E_LEAK_MV, folded_cv_length_um_ra_ohm_cm=FOLDED,
                        tail_cvs=len(REFERENCE), driver_um=30, next_original_um=50),
        script_sha256=digest(Path(__file__)), numpy=np.__version__, runs=results)
    out = HERE / "results" / "load.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for result in results:
        print(result["dt_ms"], result["pooled"], result["checks"], result["last_rest_sample"])


if __name__ == "__main__":
    main()
