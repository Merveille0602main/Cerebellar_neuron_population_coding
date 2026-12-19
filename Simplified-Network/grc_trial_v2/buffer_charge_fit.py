"""CPU-only PF port fits on the 25 development cases, with multiscale current loss.

The only change to buffer_fits is the preassigned loss. There are no
alternative weights, model selections, or reads of held-out trajectories.
Run once per dt. The result can be loaded directly by buffer_scan.py.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import buffer_fits as original
from buffer_fits import np, screen


WINDOWS = ((.5, 4.), (5., 40.), (25., 200.))


def blocks(x, width):
    """Non-overlapping complete means on the TIME axis within each case."""
    nt, nc, *rest = x.shape
    count = nt // width
    if count == 0:
        raise ValueError("No full windows")
    return x[:count*width].reshape(count, width, nc, *rest).mean(axis=1)


def accumulate(gram, rhs, features, target, weight):
    """Add weight times MSE, averaging over this scale's own valid rows."""
    cols = features.shape[-1]
    x = features.reshape(-1, cols)
    y = target.ravel()
    if x.shape[0] != len(y):
        raise ValueError("Incompatible shapes")
    gram[:-1, :-1] += (weight / len(y)) * (x.T @ x)
    mean = weight*x.mean(axis=0)
    gram[-1, :-1] += mean
    gram[:-1, -1] += mean
    gram[-1, -1] += weight
    rhs[:-1] += (weight / len(y)) * (x.T @ y)
    rhs[-1] += weight*y.mean()


def fit(v, i, direct, h, widths):
    target = i[1:] - direct*np.diff(v, axis=0)
    design = screen.terms(h.reshape(-1, h.shape[-1]), True)
    # Use the same per-sample, unweighted feature statistics as the base fit.
    mean, scale = design.mean(axis=0), design.std(axis=0)
    if design.shape[-1] != 35 or np.min(scale) <= 1.e-12:
        raise ArithmeticError("Degenerate development matrix")
    design -= mean
    design /= scale
    x = design.reshape(*target.shape, 35)
    gram = np.zeros((36, 36))
    rhs = np.zeros(36)
    accumulate(gram, rhs, x, target, 1.)
    for samples, weight in widths:
        accumulate(gram, rhs, blocks(x, samples), blocks(target, samples), weight)
    # Do not divide by the sum of loss weights or penalize the intercept.
    gram[:-1, :-1] += screen.RIDGE*np.eye(35)
    solution = np.linalg.solve(gram, rhs)
    np.testing.assert_allclose(gram @ solution, rhs, atol=1.e-7, rtol=1.e-8)
    w = solution[:-1] / scale
    model = dict(direct_nS=direct, bias_pA=float(solution[-1] - mean @ w),
                 weights_pA=w.tolist(), quadratic=True)
    err = screen.evaluate(v, h, model) - i[1:]
    mse = float(np.mean(err**2))
    grouped = [blocks(err, width) for width, _ in widths]
    costs = [float(np.mean(e**2)) for e in grouped]
    penalty = float(screen.RIDGE*(solution[:-1] @ solution[:-1]))
    loss = mse + sum(c * w for c, (_, w) in zip(costs, widths, strict=True)) + penalty
    # Stationarity of the unpenalized intercept, recomputed in original units.
    intercept_residual = err.mean() + sum(e.mean()*w for e, (_, w) in zip(grouped, widths, strict=True))
    if not np.isfinite(loss) or abs(intercept_residual) > 1.e-6:
        raise ArithmeticError("Invalid fit")
    metrics = dict(rmse_pA=screen.rms(err), window_rmse_pA=[screen.rms(e) for e in grouped],
                   ridge_pA2=penalty, loss_pA2=loss, intercept_residual_pA=float(intercept_residual))
    return model, metrics


def fit_bank(raw, dt, out):
    voltage, meta, meta_sha = original.read_dev(raw, dt)
    widths = [(round(ms/dt), w) for ms, w in WINDOWS]
    nt = len(voltage) - 1
    report = dict(
        script_sha256=screen.digest(Path(__file__)),
        reader_sha256=screen.digest(Path(original.__file__)),
        fitter_sha256=screen.digest(Path(screen.__file__)),
        train_sha256=meta["traces_sha256"], raw_sha256=meta["traces_sha256"],
        metadata_sha256=meta_sha, input_sha256=meta["input_sha256"],
        train="All 25 development cases, non-initial samples only.",
        dt_ms=dt, initial_mV=screen.V0, tau_ms=screen.TAU.tolist(),
        voltage_scale_mV=screen.V_SCALE, ridge=screen.RIDGE,
        numpy_version=np.__version__, arithmetic="float64", n_train_samples=nt*25,
        features="7 linear terms, 28 quadratic terms in upper triangle order. "
                 "Six exponential memories of the previous voltage. "
                 "The passive instantaneous coefficient is unchanged.",
        keep_definition="0 at AA117. k>0 after PF CV k. k=50 needs no surrogate.",
        loss="Per-sample MSE plus weighted MSE of signed mean current error in each "
             "complete disjoint window, plus original ridge on standardized coefficients. "
             "Each term normalized separately. Free unpenalized intercept.",
        windows=[dict(ms=ms, weight=w, steps=n, complete_per_case=nt//n, ignored_steps_per_case=nt%n)
                 for (ms, w), (n, _) in zip(WINDOWS, widths, strict=True)],
        port={}, dev_rmse_pA={}, dev_loss={})
    with patch.object(screen, "DT", dt), patch.object(screen, "DECAY", np.exp(-dt/screen.TAU)):
        for k in range(50):
            v = np.ascontiguousarray(voltage[:, :, 7+k])
            g = screen.geometry(k)[0]
            i = (v-voltage[:, :, 8+k])*g
            _, direct = screen.passive(v[:1], k)
            model, metrics = fit(v, i, direct, screen.history(v), widths)
            report["port"][str(k)] = dict(quadratic=model)
            report["dev_rmse_pA"][str(k)] = metrics["rmse_pA"]
            report["dev_loss"][str(k)] = metrics
            if k in (0, 13, 24, 36, 49):
                print(dt, k, metrics["rmse_pA"], metrics["window_rmse_pA"], flush=True)
    text = json.dumps(report, indent=2, allow_nan=False)+"\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf8")
    print(out, screen.digest(out), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--dt", type=float, choices=(.025, .0125), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fit_bank(args.raw, args.dt, args.out)
