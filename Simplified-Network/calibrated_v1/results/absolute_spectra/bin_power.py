"""Plot native one-sided FFT-bin powers. Read the previous results without modifying them.

Run with python -B bin_power.py in the same directory as plot.py.
"""
import csv
from pathlib import Path
import numpy as np
from plot import (ARMS, FS, POPS, LABELS, INK, SUB, TEAL, ORANGE, GRID, REF, OCHRE, FILL,
                  fonts, write, box, line, records, number, plt, NullLocator, PdfPages)

HERE = Path(__file__).resolve().parent
OUT = HERE / "power"
LEFT, RIGHT, WIDTH = .11, .977, .19
XS = (LEFT, .324, .573, RIGHT-WIDTH)
NAMES = {"calibrated": "校准版", "bsb": "BSB 原始记录"}


def powers():
    # Independent FFT computation and pointwise cross-check with the density plots.
    with (HERE / "spectra.csv").open(encoding="utf-8-sig") as src:
        previous = {}
        for row in csv.DictReader(src):
            key = row["source_file"], row["population"]
            previous.setdefault(key, []).append([float(row["frequency_Hz"]),
                float(row["raw_PSD_Hz2_per_Hz"]), float(row["display_PSD_Hz2_per_Hz"] or "nan")])
    with (HERE / "bands.csv").open(encoding="utf-8-sig") as src:
        bands = {(m["source_file"], m["population"]): m for m in csv.DictReader(src)}
    result, output = {}, []
    for source, arm, pop, start, file, counts in records():
        tag, ncell = POPS[pop]
        n = len(counts)
        rate = counts.astype(float) * FS / ncell
        window = np.blackman(n)
        v = (rate - rate.mean()) * window
        freq = np.fft.rfftfreq(n, 1/FS)
        spacing = FS / n
        power = np.abs(np.fft.rfft(v))**2 / (n * (window @ window))
        power[1:-1] *= 2
        np.testing.assert_allclose(power.sum(), (v @ v) / (window @ window), rtol=1e-12)
        # Average in linear power units first, then show the average on a log axis.
        h = int(2 / spacing)
        weights = np.ones(2*h+1)
        weights[0] = weights[-1] = .5
        avg = (np.convolve(power[1:], weights, mode="same") /
               np.convolve(np.ones(len(power)-1), weights, mode="same"))
        fx, density, smooth_density = np.asarray(previous[file, tag]).T
        np.testing.assert_array_equal(freq, fx)
        np.testing.assert_allclose(power, density*spacing, rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(avg, smooth_density[1:]*spacing, rtol=1e-10, atol=1e-14)
        high, total = power[freq >= 30].sum(), power[freq >= 3].sum()
        m = bands[file, tag]
        np.testing.assert_allclose([high, total], [float(m["high_30_200_Hz2"]), float(m["total_3_200_Hz2"])])
        key = source, arm, tag, n / FS
        assert key not in result
        result[key] = (freq[1:], power[1:], avg, high, total)
        for i, (f, p) in enumerate(zip(freq, power)):
            output.append((*key, file, start, spacing, f, p, avg[i-1] if i else ""))
    assert len(result) == len(previous) == len(bands) == 18
    assert len(output) == 10218
    with (OUT / "bin_power.csv").open("w", encoding="utf-8-sig", newline="") as dest:
        dest = csv.writer(dest)
        dest.writerow(["dataset", "condition", "population", "duration_s", "source_file",
                       "start_ms", "df_Hz", "frequency_Hz", "power_Hz2", "moving_mean_4Hz_Hz2"])
        dest.writerows(output)
    print("Verified", len(result), "curves,", len(output), "frequency bins and all band powers.")
    return result


# Limits match across figures for records with equal bin width.
SCALES = {
    ("GrC", 4): ((.085, [0, .02, .04, .06, .08]), (.000055, .055, [.0001, .001, .01])),
    ("GoC", 4): ((5.6, [0, 1, 2, 3, 4, 5]), (.025, 3.1, [.03, .1, .3, 1, 3])),
    ("GrC", .5): ((1.2, [0, .3, .6, .9, 1.2]), (.00008, 1.8, [.0001, .001, .01, .1, 1])),
    ("GoC", .5): ((44, [0, 10, 20, 30, 40]), (.07, 45, [.1, .3, 1, 3, 10, 30])),
}


def header(fig, bsb):
    heading = "BSB 原始记录" if bsb else "校准版"
    write(fig, .021, .963, f"{heading}   /   GrC 与 GoC 群体放电率的逐频点功率", 24.2, INK, True)
    write(fig, RIGHT, .963, "苔藓纤维背景输入  4 Hz    ·    每条曲线取自一次记录", 11.8, SUB, False, "right")
    write(fig, .021, .922, "横轴为频率（Hz）     纵轴为每个 FFT 频点的绝对功率（Hz²）     同一细胞群、同一时窗采用相同刻度", 11.4, SUB)
    line(fig, .656, .674, .922, TEAL, lw=2.2)
    line(fig, .678, .696, .922, ORANGE, lw=2.2)
    write(fig, .704, .922, "当前条件", 11.1, SUB)
    line(fig, .781, .817, .922, REF, (0, (3, 2)), 1.5)
    write(fig, .826, .922, "同窗标准组的滑动平均", 11, SUB)
    if bsb:
        w = XS[1]+WIDTH-LEFT
        box(fig, LEFT, .872, w, .032, FILL)
        box(fig, XS[2], .872, w, .032, "#FFF0DB")
        write(fig, LEFT+w/2, .888, "连续静息 4 秒    ·    每个频点宽 0.25 Hz", 12.1, SUB, True, "center")
        write(fig, XS[2]+w/2, .888, "仅刺激前 0.5 秒    ·    每个频点宽 2 Hz    ·    纵轴另标", 12, OCHRE, True, "center")
        box(fig, .528, .112, .001, .792, "#E1CCAF")
    else:
        box(fig, LEFT, .872, RIGHT-LEFT, .032, FILL)
        write(fig, (LEFT+RIGHT)/2, .888, "四组均为连续静息 4 秒    ·    每个频点宽 0.25 Hz    ·    苔藓纤维脉冲序列相同", 12, SUB, True, "center")
    for j, text in enumerate(LABELS):
        if j == 2 and bsb:
            text = "阻断 GrC 的 GABA 抑制"
        write(fig, XS[j]+WIDTH/2, .845, text, 13.1, INK, True, "center")


def axes(fig, x, y, height, ticks, label, color, smooth):
    axis = fig.add_axes([x, y, WIDTH, height])
    if smooth:
        axis.set_yscale("log")
    axis.set_yticks(ticks, [f"{v:g}" for v in ticks] if label else [""]*len(ticks))
    axis.yaxis.set_minor_locator(NullLocator())
    axis.set_xlim(0, 200)
    axis.set_xticks([0, 30, 60, 100, 150, 200])
    axis.tick_params(axis="both", labelsize=10.3, colors=SUB, length=0, pad=4)
    axis.tick_params(axis="x", labelbottom=smooth)
    axis.set_facecolor("#FAFBFC")
    axis.grid(axis="y", color=GRID, lw=.72)
    for cut in (30, 100):
        axis.axvline(cut, color=color, lw=.72, ls=(0, (2, 3)), alpha=.42)
    return axis


def row(fig, data, model, tag, desc, base, color):
    # Upper trace is the exact native FFT-bin power, with no smoothing.
    write(fig, .02, base+.240, tag, 20.2, color, True)
    write(fig, .02, base+.211, desc, 11.4, INK, True)
    write(fig, .02, base+.174, "原始功率", 10.9, INK, True)
    write(fig, .02, base+.152, "线性刻度", 10.1, SUB)
    write(fig, .02, base+.072, "滑动平均", 10.9, INK, True)
    write(fig, .02, base+.050, "对数刻度", 10.1, SUB)
    write(fig, .02, base-.043, "30–200 Hz", 10.5, INK, True)
    write(fig, .02, base-.066, "3–200 Hz", 10.3, SUB)
    for j, arm in enumerate(ARMS):
        dur = .5 if (model=="bsb" and j>1) else 4.
        f, raw, avg, high, total = data[model, arm, tag, dur]
        (top, yt), (lo, hi, ys) = SCALES[tag, dur]
        assert 0 <= min(raw) <= max(raw) < top and lo < min(avg) <= max(avg) < hi
        left = XS[j]
        primary = axes(fig, left, base+.126, .150, yt, j in (0, 2), color, False)
        primary.set_ylim(0, top)
        primary.fill_between(f, 0., raw, color=color, alpha=.11, lw=0)
        primary.plot(f, raw, lw=.68 if dur == 4 else 1.1, color=color)
        other = axes(fig, left, base, .112, ys, j in (0, 2), color, True)
        other.set_ylim(lo, hi)
        if j:
            x, _, ref, _, _ = data[model, "control", tag, dur]
            np.testing.assert_array_equal(x, f)
            other.plot(x, ref, color=REF, lw=1.25, linestyle=(0,(3, 2.1)))
        other.plot(f, avg, color=color, lw=1.63)
        cx = left + WIDTH/2
        write(fig, cx, base-.043, f"{number(high)} Hz²     ({100*high/total:.2f}%)", 13.1, color, True, "center")
        write(fig, cx, base-.066, f"总功率  {number(total)} Hz²", 10.6, SUB, False, "center")

def draw(data, model, pdf):
    bsb = model == "bsb"
    fig = plt.figure(figsize=(19.6, 15.8), facecolor="white")
    header(fig, bsb)
    row(fig, data, model, "GrC", "颗粒细胞", .542, TEAL)
    row(fig, data, model, "GoC", "高尔基细胞", .171, ORANGE)
    line(fig, .021, RIGHT, .462, GRID, lw=1)
    line(fig, .021, RIGHT, .084, GRID, lw=1)
    write(fig, .021, .066, "逐频点功率等于单侧功率谱密度乘以频率间隔。群体平均放电率采用 2.5 ms 分箱，去均值后加 Blackman 窗。下排曲线作 4 Hz 滑动平均。频段功率由原始频点直接相加，括号内为占 3–200 Hz 总功率的比例。", 10.4, SUB)
    if bsb:
        write(fig, .021, .042, "左右两组的频率间隔相差 8 倍，请在各自的时间窗内比较。右两列缺少 4 秒静息记录，虚线取标准组刺激前 0.5 秒。", 10.9, OCHRE, True)
        write(fig, .021, .018, "第三列为作者的 gabazine 条件，阻断范围与校准版不同。第四列保留 GoC 对 GrC 的抑制。各次记录的苔藓纤维输入未配对。", 10.2, SUB)
        write(fig, RIGHT, .018, "De Schepper 等，2022    /    Zenodo 7231187、7235095", 10.1, SUB, False, "right")
    else:
        write(fig, .021, .042, "第三列同时切断 GoC 对 GrC 的前馈和反馈突触抑制，保留持续性抑制。第四列只关闭 GoC 之间的化学互抑和电耦合。", 10.8, INK, True)
        write(fig, .021, .018, "统计包含全部 28,615 个 GrC 和 70 个 GoC。每个条件仅有一条静息记录。", 10.2, SUB)
        write(fig, RIGHT, .018, "calibrated_v1    /    静息记录 4,000–8,000 ms", 10.1, SUB, False, "right")
    fig.savefig(OUT / f"{model}.png", dpi=210)
    pdf.savefig(fig)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fonts()
    data = powers()
    with PdfPages(OUT / "bin_power.pdf", metadata={"Title": "GrC 与 GoC 群体放电率的逐频点功率"}) as pdf:
        for model in NAMES:
            draw(data, model, pdf)
