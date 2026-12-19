"""Fit one causal, quadratic current readout per PF boundary.

CPU NumPy only. Read the 25 development cases at one time step, then save
the whole 0..49 bank. No challenge, archive or closed-loop result is read.
A fit uses original unrounded 64-CV voltages. The five earlier saved fits
used float32-exported voltages/currents and are cross-checks, never targets.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import pf_load_screen as screen  # sets OpenBLAS and MKL threads before NumPy import
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
PORTS = ["aa117"] + [f"pf{10+20*i}" for i in range(50)]


def read_dev(folder, dt):
    name = f"dev_{dt}_ref"
    metadata = folder/(name+".json")
    meta = json.loads(metadata.read_text(encoding="utf8"))
    voltage = np.load(folder/(name+".npy"), allow_pickle=False, mmap_mode="r")
    cases = meta["cases"]
    expected = json.loads((RESULTS/"taper41x6R5691"/("protocol_"+name+".json")).read_text(
        encoding="utf8"))["cases"]
    if (meta["dt_ms"] != dt or meta["model"] != "ref" or meta["duration_ms"] != 120.
            or meta["n_cv"] != 64 or meta["labels"][7:58] != PORTS
            or voltage.dtype != np.float64 or voltage.shape != (round(120./dt)+1, 25, 62)
            or len(cases) != 25 or cases != expected
            or sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest() != meta["input_sha256"]
            or sha256(voltage).hexdigest() != meta["traces_sha256"]):
        raise ValueError("Unexpected grid, stimuli, or source hash")
    np.testing.assert_array_equal(meta["width_units"], np.ones(50))
    np.testing.assert_allclose(voltage[0, :, :58], screen.V0, rtol=0., atol=1.e-12)
    if not np.isfinite(voltage).all():
        raise FloatingPointError("Nonfinite development input")
    return voltage, meta, screen.digest(metadata)


def earlier_check(k, v, i, x, model, predicted, old, z):
    """Quantify full-precision fit changes and reproduce the original export."""
    j = screen.KEEPS.index(k)
    u = z["V_mV"][:, :, j]
    y = z["I_pA"][:, :, j]
    np.testing.assert_array_equal(v.astype(u.dtype), u)
    np.testing.assert_array_equal(i.astype(y.dtype), y)
    u, y = u.astype(float), y.astype(float)
    saved = old["port"][str(k)]["quadratic"]
    approx = screen.evaluate(v, x, saved)
    terms = screen.history(u)
    repeat = screen.fit(u, y, model["direct_nS"], terms, True)
    delta = screen.evaluate(u, terms, repeat) - screen.evaluate(u, terms, saved)
    if abs(saved["direct_nS"]-model["direct_nS"]) > 1.e-12 or np.max(np.abs(delta)) > 1.e-5:
        raise ValueError(f"Mismatch to five-port implementation at keep={k}")
    return dict(rounded_v_i_identical=True,
                rounded_refit_max_output_difference_pA=float(np.max(np.abs(delta))),
                full_precision_vs_old_max_output_difference_pA=float(np.max(np.abs(predicted-approx))),
                full_precision_vs_old_rms_output_difference_pA=screen.rms(predicted-approx))


def fit_bank(raw, dt, out):
    voltage, meta, meta_sha = read_dev(raw, dt)
    old_path = RESULTS/"load_screen/fits.json"
    old = json.loads(old_path.read_text(encoding="utf8"))
    old_dev = RESULTS/"port_reference/dev.npz"
    if (screen.digest(old_dev) != old["train_sha256"]
            or screen.digest(Path(screen.__file__)) != old["script_sha256"]
            or old["tau_ms"] != screen.TAU.tolist() or old["ridge"] != screen.RIDGE):
        raise ValueError("Unknown five-port fitting method")
    report = dict(script_sha256=screen.digest(Path(__file__)), fitter_sha256=old["script_sha256"],
                  train_sha256=meta["traces_sha256"], raw_sha256=meta["traces_sha256"],
                  metadata_sha256=meta_sha, input_sha256=meta["input_sha256"],
                  train="All 25 original dev cases only, non-initial steps, source array SHA-256.",
                  dt_ms=dt, initial_mV=screen.V0, tau_ms=screen.TAU.tolist(),
                  voltage_scale_mV=screen.V_SCALE, ridge=screen.RIDGE,
                  numpy_version=np.__version__, arithmetic="float64",
                  features=old["features"], n_train_samples=(len(voltage)-1)*25,
                  keep_definition="0 at AA117. k>0 after PF CV k. k=50 needs no surrogate.",
                  port={}, dev_rmse_pA={}, old_check={})
    # Reuse the original estimator unchanged. DT enters both the passive
    # Schur coefficient and the fixed one-step memory transition.
    with patch.object(screen, "DT", dt), patch.object(screen, "DECAY", np.exp(-dt/screen.TAU)), \
         np.load(old_dev, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["keep"], screen.KEEPS)
        for k in range(50):
            v = np.ascontiguousarray(voltage[:, :, 7+k])
            g = screen.geometry(k)[0]
            i = (v-voltage[:, :, 8+k])*g
            # Only the direct term is needed. A single initial row builds
            # the exact tail matrix without simulating the passive waveform.
            _, direct = screen.passive(v[:1], k)
            x = screen.history(v)
            model = screen.fit(v, i, direct, x, True)
            if len(model["weights_pA"]) != 35 or not (0. < direct < g):
                raise ArithmeticError(f"Bad fit at keep={k}")
            y = screen.evaluate(v, x, model)
            report["port"][str(k)] = dict(quadratic=model)
            report["dev_rmse_pA"][str(k)] = screen.rms(y-i[1:])
            if k in screen.KEEPS and dt == old["dt_ms"]:
                report["old_check"][str(k)] = earlier_check(k, v, i, x, model, y, old, z)
            if k in (*screen.KEEPS, 24, 36, 49):
                print(dt, "keep", k, "dev RMS pA", report["dev_rmse_pA"][str(k)], flush=True)
    if dt == old["dt_ms"]:
        report["old_fits_sha256"] = screen.digest(old_path)
    data = json.dumps(report, indent=2, allow_nan=False)+"\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(data, encoding="utf8")
    print(out, screen.digest(out), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--dt", type=float, choices=(.025, .0125), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fit_bank(args.raw, args.dt, args.out)
