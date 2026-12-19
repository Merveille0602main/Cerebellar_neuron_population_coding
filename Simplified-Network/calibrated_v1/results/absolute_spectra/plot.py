"""Render the two absolute population-rate spectra from existing records only.

Run with python -B plot.py. Requires NumPy, matplotlib and a CJK font.
"""
from pathlib import Path
from hashlib import sha256
import json
import csv

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator

OUT = Path(__file__).resolve().parent
PAIRED = OUT.parent / "paired"
EVENTS = OUT.parents[2] / "runs" / "bsb_reference" / "events"
FS = 400.
POPS = {"granule_cell": ("GrC", 28615), "golgi_cell": ("GoC", 70)}
ARMS = ("control", "no_gap", "no_grc_gaba", "no_goc_inhibition")
BSB = (
    ("oscillations_4Hz", 4000, 8000, 0),
    ("oscillations_4Hz_noGap", 4000, 8000, 1),
    ("sensory_burst_gabazine", 5500, 6000, 2),
    ("sensory_burst_gabazine_nogap", 5500, 6000, 3),
    ("sensory_burst_control", 5500, 6000, 0),
)


def records():
    hashes = set()
    for arm in ARMS:
        path = PAIRED / f"rest_calibrated_{arm}.npz"
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        assert meta["duration_ms"] == 4000 and meta["start"] == 4000
        hashes.add(meta["input_sha256"])
        with np.load(path, allow_pickle=False) as data:
            for pop, (name, n) in POPS.items():
                counts = data[pop + "_count"]
                assert len(counts) == 1600 and n == meta["rate"][pop]["n"]
                assert counts.sum() == meta["rate"][pop]["total"]
                yield "calibrated", arm, pop, 4000, path.name, counts
    assert len(hashes) == 1 and all(hashes)
    syn = {"gap_goc", "golgi_to_golgi", "golgi_to_granule"}
    removed = [set(), {"gap_goc"}, {"golgi_to_granule"}, {"gap_goc", "golgi_to_golgi"}]
    for file, start, end, j in BSB:
        path = EVENTS / f"{file}.npz"
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        assert meta["whole_hash_verified"]
        assert sha256(path.read_bytes()).hexdigest() == meta["output_sha256"]
        sim = next(iter(meta["config"]["simulations"].values()))
        assert syn.difference(sim["connection_models"]) == removed[j]
        background = sim["devices"]["background"]["parameters"]
        assert background["interval"] == 250 and background["start"] == start
        burst = sim["devices"]["mossy_fiber_sensory_burst"]
        assert not burst["targets"] or min(burst["spike_times"]) >= end
        with np.load(path, allow_pickle=False) as data:
            for pop, (_, n) in POPS.items():
                assert len(data[pop + "_ids"]) == n
                t = data[pop + "_ms"]
                idx = np.floor((t[(t >= start) & (t < end)] - start) / 2.5).astype(int)
                counts = np.bincount(idx, minlength=int((end - start) / 2.5))
                if start == 4000:
                    with np.load(PAIRED / f"rest_bsb_{ARMS[j]}.npz") as paired:
                        np.testing.assert_array_equal(paired[pop + "_count"], counts)
                yield "bsb", ARMS[j], pop, start, path.name, counts


def compute(dataset, arm, pop, start, file, counts):
    name, n = POPS[pop]
    rate = counts.astype(float) * FS / n
    w = np.blackman(len(rate))
    v = w * (rate - rate.mean())
    f = np.fft.rfftfreq(len(v), 1 / FS)
    p = np.abs(np.fft.rfft(v))**2 / (FS * np.dot(w, w))
    assert len(rate) % 2 == 0
    p[1:-1] *= 2
    df = f[1]
    np.testing.assert_allclose(p.sum() * df, np.dot(v, v) / np.dot(w, w), rtol=1e-11)
    assert np.all(f <= 200) and np.isclose(f[-1], 200)
    # Integrate native bins before display smoothing. Include Nyquist once.
    total = p[f >= 3].sum() * df
    lower = p[(f >= 30) & (f < 100)].sum() * df
    upper = p[f >= 100].sum() * df
    high = lower + upper
    # Centered 4 Hz moving average for plotting. Exclude DC and renormalize
    # the truncated kernels at the two edges, with half weight at +/-2 Hz.
    r = int(round(2 / df))
    k = np.ones(2 * r + 1)
    k[[0, -1]] = .5
    y = np.convolve(p[1:], k, "same") / np.convolve(np.ones(len(p) - 1), k, "same")
    seconds = len(counts) / FS
    meta = dict(dataset=dataset, source_file=file, condition=arm, population=name,
                n_cells=n, start_ms=start, duration_s=seconds, df_Hz=df,
                spikes=int(counts.sum()), mean_rate_Hz=rate.mean(),
                total_3_200_Hz2=total, high_30_200_Hz2=high,
                high_pct=high * 100 / total, lower_30_lt100_Hz2=lower,
                upper_100_200_Hz2=upper, lower_pct=lower * 100 / total,
                upper_pct=upper * 100 / total)
    return meta, f, p, y


def load():
    curves = {}
    with (OUT / "bands.csv").open("w", encoding="utf-8-sig", newline="") as bf, \
         (OUT / "spectra.csv").open("w", encoding="utf-8-sig", newline="") as sf:
        b, s = csv.writer(bf), csv.writer(sf)
        s.writerow(["dataset", "source_file", "condition", "population", "duration_s",
                    "frequency_Hz", "raw_PSD_Hz2_per_Hz", "display_PSD_Hz2_per_Hz"])
        for args in records():
            m, f, p, y = compute(*args)
            if not curves:
                b.writerow(m.keys())
            b.writerow(m.values())
            key = (m["dataset"], m["condition"], m["population"], m["duration_s"])
            assert key not in curves
            curves[key] = (m, f[1:], y)
            lead = [key[0], m["source_file"], *key[1:]]
            for index, (freq, power) in enumerate(zip(f, p)):
                s.writerow([*lead, freq, power, (y[index - 1] if index else "")])
    assert len(curves) == 18
    return curves

INK = "#162D3F"
SUB = "#465F70"
GRID = "#D9E2E5"
REF = "#788699"
TEAL = "#006E76"
ORANGE = "#BB4B1A"
OCHRE = "#85410A"
FILL = "#EDF3F6"
LABELS = ["标准", "关闭 GoC 间电耦合", "关闭 GoC 对 GrC 的突触抑制", "关闭 GoC 间互抑与电耦合"]
LEFT, RIGHT, GAP = .112, .978, .024
WIDTH = (RIGHT - LEFT - 3 * GAP) / 4
X = [LEFT + j * (WIDTH + GAP) for j in range(4)]


def fonts():
    families = []
    for face in ("msyh.ttc", "msyhbd.ttc"):
        path = Path("C:/Windows/Fonts") / face
        if path.exists():
            fm.fontManager.addfont(str(path))
            families.append(fm.FontProperties(fname=str(path)).get_name())
    mpl.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": families + ["Noto Sans CJK SC", "DejaVu Sans"],
                         "axes.unicode_minus": False, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round"})


def write(fig, x, y, text, size=11, color=INK, bold=False, align="left"):
    return fig.text(x, y, text, fontsize=size, color=color, va="center",
                    weight=("bold" if bold else "normal"), ha=align)


def box(fig, x, y, width, h, color):
    fig.add_artist(Rectangle((x, y), width, h, transform=fig.transFigure,
                             linewidth=0, facecolor=color, zorder=-1))


def line(fig, x1, x2, y, color, style="-", lw=.75):
    fig.add_artist(Line2D([x1, x2], [y, y], color=color, transform=fig.transFigure,
                          linestyle=style, linewidth=lw))


def number(value):
    return f"{value:.3f}" if value < 10 else f"{value:.2f}"


def header(fig, bsb):
    title = "BSB 原始记录" if bsb else "校准版"
    write(fig, .022, .952, f"{title}   /   GrC 与 GoC 群体放电率的绝对功率谱", 24, INK, True)
    write(fig, RIGHT, .952, "苔藓纤维背景输入  4 Hz     ·     每条曲线对应一次记录", 12, SUB, False, "right")
    write(fig, .022, .907, "横轴为频率（Hz）     纵轴为单侧功率谱密度（Hz²/Hz，对数刻度）     两图中同一细胞群共用纵轴范围", 11.2, SUB)
    line(fig, .673, .695, .907, TEAL, lw=2.1)
    line(fig, .698, .720, .907, ORANGE, lw=2.1)
    write(fig, .726, .907, "当前条件", 11.1, SUB)
    line(fig, .800, .839, .907, REF, (0, (3, 2)), 1.55)
    write(fig, .847, .907, "同时间窗的标准组", 11.1, SUB)
    if bsb:
        span = 2 * WIDTH + GAP
        box(fig, LEFT, .848, span, .036, FILL)
        box(fig, X[2], .848, span, .036, "#FFF0DB")
        write(fig, LEFT + span/2, .866, "连续静息 4 秒   ·   频率间隔 0.25 Hz", 11.8, SUB, True, "center")
        write(fig, X[2]+span/2, .866, "仅刺激前 0.5 秒   ·   频率间隔 2 Hz   ·   缺少 4 秒静息记录", 11.8, OCHRE, True, "center")
    else:
        box(fig, LEFT, .848, RIGHT - LEFT, .036, FILL)
        write(fig, (LEFT + RIGHT)/2, .866, "四组均为连续静息 4 秒   ·   使用相同的苔藓纤维脉冲序列   ·   频率间隔 0.25 Hz", 11.8, SUB, True, "center")
    for j, label in enumerate(LABELS):
        if j == 2 and bsb:
            label = "阻断 GrC 的 GABA 抑制"
        write(fig, X[j]+WIDTH/2, .816, label, 13.7, INK, True, "center")


def panel(fig, curves, dataset, pop, j, base, color):
    short = dataset == "bsb" and j > 1
    duration = .5 if short else 4.
    m, f, y = curves[dataset, ARMS[j], pop, duration]
    left = X[j]
    ax = fig.add_axes([left, base, WIDTH, .21])
    ax.set_yscale("log")
    if pop == "GrC":
        lim, ticks = (.00004, 1.02), [.0001, .001, .01, .1, 1]
    else:
        lim, ticks = (.035, 24), [.05, .1, .3, 1, 3, 10]
    ax.set_ylim(*lim)
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks] if not j else [""] * len(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(0, 200)
    ax.set_xticks([0, 30, 60, 100, 150, 200])
    ax.tick_params(axis="both", colors=SUB, length=0, pad=5, labelsize=10.5)
    ax.set_facecolor("#FAFBFC")
    ax.axvspan(30, 100, color=color, alpha=.039, lw=0)
    ax.axvspan(100, 200, color=color, alpha=.083, lw=0)
    ax.grid(axis="y", color=GRID, linewidth=.65)
    for cut in (30, 100):
        ax.axvline(cut, color=color, alpha=.37, lw=.8, ls=(0, (2, 3)))
    if j:
        _, fx, ref = curves[dataset, "control", pop, duration]
        assert np.all(fx == f) and lim[0] < min(ref) <= max(ref) < lim[1]
        ax.plot(fx, ref, color=REF, lw=1.3, linestyle=(0, (3, 2.1)), alpha=.9)
    assert lim[0] < min(y) <= max(y) < lim[1]
    ax.plot(f, y, lw=1.75, color=color)
    center = left + WIDTH/2
    write(fig, center, base-.054, f"{number(m['high_30_200_Hz2'])} Hz²     /     {m['high_pct']:.2f}%", 14.3, color, True, "center")
    write(fig, center, base-.084, f"30–100 Hz   {m['lower_pct']:.2f}%      100–200 Hz   {m['upper_pct']:.2f}%", 10.2, SUB, False, "center")


def draw(curves, dataset, pdf):
    bsb = dataset == "bsb"
    fig = plt.figure(figsize=(19.2, 12.2), facecolor="white")
    header(fig, bsb)
    for pop, cname, count, base, color in (("GrC", "颗粒细胞", "28,615", .575, TEAL),
                                            ("GoC", "高尔基细胞", "70", .224, ORANGE)):
        write(fig, .021, base+.137, pop, 19.4, color, True)
        write(fig, .021, base+.10, cname, 11.8, INK, True)
        write(fig, .021, base+.071, count+" 个", 10.8, SUB)
        write(fig, .021, base-.054, "高频功率 / 占比", 10.8, INK, True)
        write(fig, .021, base-.084, "分段占比", 10.4, SUB)
        for j in range(4):
            panel(fig, curves, dataset, pop, j, base, color)
    line(fig, .022, RIGHT, .459, GRID, lw=1)
    line(fig, .022, RIGHT, .115, GRID, lw=1)
    write(fig, .022, .094, "高频取 30–200 Hz，各项占比均以 3–200 Hz 总功率为分母。100 Hz 计入上段。群体放电率按细胞总数折算，采用 2.5 ms 分箱、去均值和 Blackman 窗。曲线作 4 Hz 滑动平均，功率由平滑前的频谱积分。", 10.5, SUB)
    if bsb:
        mg = curves[dataset, "control", "GrC", .5][0]
        mo = curves[dataset, "control", "GoC", .5][0]
        shortref = "，".join(f"{m['population']} 为 {number(m['high_30_200_Hz2'])} Hz²（{m['high_pct']:.2f}%）" for m in [mg, mo])
        write(fig, .022, .062, "右两列的虚线取标准组刺激前 0.5 秒。该时窗内，" + shortref + "。不同记录的苔藓纤维输入未配对。", 10.8, OCHRE, True)
        write(fig, .022, .030, "第三列为原作者的 gabazine 条件，阻断范围与校准版不同。第四列保留 GoC 对 GrC 的抑制。", 10.5, SUB)
        write(fig, RIGHT, .030, "数据源    De Schepper 等，2022    /    Zenodo 7231187、7235095", 10.3, SUB, False, "right")
    else:
        write(fig, .022, .062, "第三列同时切断 GoC 对 GrC 的前馈和反馈突触抑制，保留持续性抑制。第四列保留 GoC 对 GrC 的抑制。", 10.8, INK, True)
        ctl, off = [curves[dataset, a, "GrC", 4][0]["mean_rate_Hz"] for a in ("control", "no_grc_gaba")]
        write(fig, .022, .030, f"第三列 GrC 平均放电率从标准组的 {ctl:.2f} Hz 升至 {off:.2f} Hz。绝对功率也会随放电率改变，单次记录无法确定效应的稳定性。", 10.5, SUB)
        write(fig, RIGHT, .030, "数据源    calibrated_v1    /    静息记录 4,000–8,000 ms", 10.3, SUB, False, "right")
    fig.savefig(OUT / f"{dataset}.png", dpi=210, facecolor="white")
    pdf.savefig(fig)
    plt.close(fig)


if __name__ == "__main__":
    fonts()
    measured = load()
    with PdfPages(OUT / "absolute_spectra.pdf", metadata={"Title": "GrC 与 GoC 群体放电率的绝对功率谱"}) as pdf:
        for model in ("calibrated", "bsb"):
            draw(measured, model, pdf)
