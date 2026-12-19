"""Inspect the original Fig. 3a estimator on the archived BSB and calibrated runs.

Run with python -B render.py. Uses NumPy, matplotlib and a CJK font.
Upstream plots/grc_oscillations.py and plots/goc_oscillations.py, source
https://github.com/Helveg/deschepper-etal-2022-source/tree/897eb74e942ce64a90b67090cae0da7e467978f8
Adaptation of De Schepper et al. (2022), doi:10.1038/s42003-022-04213-y, Fig. 3a.
"""
from pathlib import Path
import csv
import json
import hashlib
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
PREV = OUT.parent / "paired"
ARCH = ROOT / "runs/bsb_reference/events"
PAIRED = ROOT / "runs/paired-verification-1218"
ARMS = ["control", "no_gap", "no_grc_gaba", "no_goc_inhibition"]
LABELS = ["标准", "关闭 GoC 间电耦合", "关闭 GoC 对 GrC 的突触抑制", "关闭 GoC 间互抑与电耦合"]
POPS = {"GrC": ("granule_cell", "gr"), "GoC": ("golgi_cell", "go")}
DATA = {"bsb": "BSB 原始记录", "calibrated": "校准版"}
PUBLIC = ["oscillations_4Hz", "oscillations_4Hz_noGap"]


def from_archive(j):
    file = ARCH / (PUBLIC[j] + ".npz")
    meta = json.loads(file.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["whole_hash_verified"] and meta["output_sha256"] == hashlib.sha256(file.read_bytes()).hexdigest()
    cfg = next(iter(meta["config"]["simulations"].values()))
    assert ("gap_goc" in cfg["connection_models"]) == (j == 0)
    assert cfg["devices"]["background"]["parameters"]["interval"] == 250
    assert not cfg["devices"]["mossy_fiber_sensory_burst"]["targets"]
    with np.load(file, allow_pickle=False) as f:
        return {tag: f[pop + "_ms"] for tag, (pop, _) in POPS.items()}


def from_calibrated(j):
    run = PAIRED / ("calibrated-v1-1218a" if j < 2 else "rest-v1-1218a/calibrated") / ARMS[j]
    log = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    session = log["sessions"]["rest"]
    assert log["arm"] == ARMS[j] and log["dt_ms"] == .025
    assert session["complete"] and not session["stimulated"] and session["seed"] == 318
    assert bool(log["model"]["gap"]) == (j in (0, 2))
    assert log["model"]["muted"] == [[], [], ["golgi_to_granule"], ["golgi_to_golgi"]][j]
    blocks = {tag: [] for tag in POPS}
    for start_ms in range(4000, 8000, 100):
        with np.load(run / "rest" / f"block_{start_ms:05d}.npz", allow_pickle=False) as z:
            assert (int(z["a"]), int(z["b"]), int(z["every"])) == (start_ms, start_ms+100, 1)
            for tag, (_, key) in POPS.items():
                # Soma crossing of -20 mV. See bsb_validation/streams.py.
                tick = z[key + "_at"][(z[key + "_mask"] & 2) != 0]
                assert np.all((tick > 40*start_ms) & (tick <= 40*(start_ms+100)))
                blocks[tag].append(tick)
    return {tag: np.concatenate(v).astype(float)/40. for tag,v in blocks.items()}


def paper_spectrum(times_ms):
    # Preserve the authors' order of operations, including seconds before
    # binning, floor, last occupied bin, no demeaning, and no energy rescaling.
    t = times_ms / 1000.
    t = t[(t > 4.) & (t < 8.)] - 4.
    count = np.bincount(np.floor(t / .0025).astype(int))
    n = len(count)
    assert n == 1600
    f = np.fft.fftfreq(n, .0025)[5:n//2]
    raw = (2. / n) * np.abs(np.fft.fft(count * np.blackman(n))[5:n//2])**2
    # Independent Savitzky-Golay check. Local 6th-degree least squares, 51
    # points, interpolating end fits, matching scipy.signal.savgol_filter.
    q, _ = np.linalg.qr(np.polynomial.polynomial.polyvander(np.linspace(-1.,1.,51),6))
    hat = q @ q.T
    smooth = np.r_[hat[:25] @ raw[:51], np.convolve(raw,hat[25, ::-1],"valid"),
                   hat[-25:] @ raw[-51:]]
    return f, raw, smooth


def peaks(f, y):
    i = np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] > y[2:])) + 1
    theta = i[(f[i] >= 5.) & (f[i] <= 10.) & (y[i] > 0.)]
    assert theta.size
    th = theta[y[theta].argmax()]
    top = np.argmax(y)
    low = np.flatnonzero((f>=3)&(f<=30))
    lo = low[y[low].argmax()]
    return np.array([th, top, lo])


def load():
    curves, bins, summary = {}, [], []
    inputs = set()
    for version in DATA:
        for j, arm in enumerate(ARMS[:2] if version=="bsb" else ARMS):
            times = from_archive(j) if version=="bsb" else from_calibrated(j)
            path = PREV / f"rest_{version}_{arm}.npz"
            meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            if version == "calibrated":
                inputs.add(meta["input_sha256"])
            assert meta["duration_ms"] == meta["start"] == 4000
            with np.load(path, allow_pickle=False) as z:
                for tag, (pop, _) in POPS.items():
                    f, raw, independent = paper_spectrum(times[tag])
                    np.testing.assert_array_equal(f, z[pop + "_author_Hz"])
                    np.testing.assert_allclose(raw, z[pop+"_author_raw"], rtol=1e-10, atol=1e-9)
                    # Use the archived SciPy estimates after independent verification.
                    sm = z[pop + "_author_smooth"]
                    err = np.max(abs(sm-independent)) / np.max(sm)
                    assert err < 1.e-6
                    ix = peaks(f,sm)
                    np.testing.assert_array_equal(ix,peaks(f,independent))
                    a,b,c = ix
                    assert f[a] == meta["oscillations"][pop]["author_smooth_theta_local"]["Hz"]
                    key = version, arm, tag
                    curves[key] = f, sm, ix
                    summary.append([*key, f[a], sm[a], f[b], sm[b], f[c], sm[c], err])
                    bins.extend([*key, x, unfiltered, filtered] for x,unfiltered,filtered in zip(f,raw,sm))
                    print(version, arm, tag, "theta", f[a], "maximum", f[b], round(sm[b],3))
    assert len(inputs) == 1 and len(curves) == 12 and len(bins) == 9540
    for name, fields, rows in [
        ("peaks", ["theta_local_Hz","theta_power","full_peak_Hz","full_peak_power",
                   "peak_3_30_Hz","peak_3_30_power","verification_max_abs_error_over_peak"], summary),
        ("spectra", ["frequency_Hz","raw_count_power","smoothed_count_power"], bins)]:
        with (OUT/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as fp:
            writer=csv.writer(fp)
            writer.writerow(["dataset","condition","population",*fields])
            writer.writerows(rows)
    return curves

NAVY = "#12263B"
DIM = "#4C6275"
SOFT = "#E0E6EA"
SHADE = "#E1E3E7"
RED, BLUE, GREY = "#DC3337", "#294EC6", "#666F7D"
COLOR = {"GrC":RED, "GoC":BLUE}
WARM = "#934C10"
FILL = "#F2F5F8"


def style():
    families=[]
    for name in ("msyh.ttc", "msyhbd.ttc"):
        path = Path("C:/Windows/Fonts")/name
        if path.is_file():
            fm.fontManager.addfont(str(path))
            families.append(fm.FontProperties(fname=path).get_name())
    mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":families+["Noto Sans CJK SC","DejaVu Sans"],
                         "pdf.fonttype":42,"axes.unicode_minus":False,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.edgecolor":"#8797A4",
                         "xtick.color":DIM,"ytick.color":DIM,"xtick.labelsize":10.7,"ytick.labelsize":10.7,
                         "axes.labelcolor":DIM,"axes.axisbelow":True,"path.simplify":False,
                         "lines.solid_joinstyle":"round","lines.solid_capstyle":"round",
                         "figure.facecolor":"white","savefig.facecolor":"white"})


def text(fig,x,y,s,size=11.4,color=NAVY,bold=False,align="left"):
    fig.text(x,y,s,fontsize=size,fontweight=("bold" if bold else "normal"),
             color=color,ha=align,va="center")


def band(fig,x,y,w,h,color=FILL):
    fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,fc=color,lw=0,zorder=-1))


def rule(fig,y):
    fig.add_artist(Line2D([.024,.976],[y,y],transform=fig.transFigure,color=SOFT,lw=1.1))


def axis(fig,rect,tag,zoom=False,extra=False):
    ax=fig.add_axes(rect)
    ax.axvspan(5,10,fc=SHADE,lw=0,zorder=0)
    ax.set_xlim((3,30) if zoom else (0,200))
    ax.set_xticks([5,10,15,20,25,30] if zoom else [0,50,100,150,200])
    if tag=="GrC":
        ticks=[0,30000,60000,90000] if extra else [0,10000,20000,30000]
        ticklabels=["0"]+[f"{k//1000}k" for k in ticks[1:]]
        ax.set_yticks(ticks,ticklabels)
        ax.set_ylim(0,90000 if extra else 30000)
    else:
        ax.set_yticks([0,10,20,30,40] if extra else [0,10,20])
        ax.set_ylim(0,40 if extra else 26)
    ax.tick_params(length=3.4,width=.9,pad=4)
    ax.grid(axis="y",color="#E4E9ED",lw=.7)
    return ax


def peaktext(f,ix):
    return f"θ 局部峰   {f[ix[0]]:.2f} Hz        全谱最高峰   {f[ix[1]]:.2f} Hz"


def plot_main(curves, versions, pdf=None):
    single=len(versions)==1
    fig=plt.figure(figsize=(10.1 if single else 17.4,12.65))
    if single:
        text(fig,.038,.959,DATA[versions[0]]+"   /   颗粒层静息功率谱",20.6,NAVY,True)
        text(fig,.038,.917,"图 3a 算法    ·    4 Hz 背景输入    ·    连续静息 4 秒    ·    灰带为 θ 频段（5–10 Hz）",11,DIM)
    else:
        text(fig,.024,.957,"图 3a    /    颗粒层静息功率谱",23.4,NAVY,True)
        text(fig,.975,.957,"4 Hz 苔藓纤维背景输入     ·     每个条件 1 条连续 4 秒记录",12.1,DIM,False,"right")
        text(fig,.024,.915,"纵轴为群体脉冲总数的功率（论文标度）     ·     横轴为频率（Hz）     ·     灰带标出 θ 频段（5–10 Hz）     ·     同类细胞共用纵轴",11.5,DIM)
    for c,dataset in enumerate(versions):
        left=.113 if single else (.071,.568)[c]
        width=.855 if single else .407
        if not single:
            band(fig,left-.035,.853,width+.035,.038)
            text(fig,left+width/2-.0175,.872,DATA[dataset],14.4,NAVY,True,"center")
        for r,(j,tag) in enumerate([(0,"GrC"),(0,"GoC"),(1,"GrC"),(1,"GoC")]):
            base=(.695,.505,.303,.113)[r]
            if single: base+=.012
            top=base+.139
            color=COLOR[tag] if j==0 else GREY
            f,sm,ix=curves[dataset,ARMS[j],tag]
            ax=axis(fig,[left,base,width,.139],tag)
            assert sm.max()<ax.get_ylim()[1]
            ax.plot(f,sm,color=color,lw=1.65)
            ax.set_ylabel(tag,fontsize=13,weight="bold",color=color,labelpad=8)
            if r%2==0:
                ax.tick_params(labelbottom=False)
            if r==3:
                ax.set_xlabel("频率（Hz）",fontsize=11.2,labelpad=4)
            text(fig,left,top+.012,"标准" if not j else "关闭 GoC 间电耦合",11.3,color,True)
            text(fig,left+width,top+.012,peaktext(f,ix),10.45,DIM,False,"right")
    rule(fig,.476 if not single else .488)
    rule(fig,.057)
    if single:
        text(fig,.036,.039,"纵轴为群体脉冲总数的功率（原文标度）。每 2.5 ms 计数，加 Blackman 窗后做 FFT，保留作者的缩放。",9.3,DIM)
        text(fig,.036,.017,"按原算法跳过最初 5 个频点，用 51 点六阶 Savitzky–Golay 滤波。纵轴从 0 起，平滑负值保留在 CSV 中。",9.3,DIM)
    else:
        text(fig,.024,.038,"每 2.5 ms 统计全群脉冲总数，加 Blackman 窗后做 FFT。保留作者的功率缩放，跳过最初 5 个频点，用 51 点六阶 Savitzky–Golay 滤波。纵轴从 0 起，平滑负值保留在数据表中。",10.1,DIM)
        text(fig,.024,.016,"校准版两组共用同一条背景输入序列。BSB 的两组输入不同，且未与校准版配对。",10.1,DIM)
        text(fig,.976,.016,"De Schepper 等，2022   ·   Fig. 3a    /    Zenodo 7231187",10.1,DIM,False,"right")
    name=versions[0] if single else "comparison"
    fig.savefig(OUT/(name+".png"),dpi=210)
    if pdf is not None: pdf.savefig(fig)
    plt.close(fig)


def detail(curves,pdf):
    fig=plt.figure(figsize=(17.4,10.3))
    text(fig,.025,.949,"低频细节    /    3–30 Hz",22.4,NAVY,True)
    text(fig,.025,.897,"从全谱的平滑结果截取，保留原功率标度。灰带是 5–10 Hz。圆点和菱形分别标记两组在灰带内最高的局部峰。",11.6,DIM)
    for c,v in enumerate(DATA):
        x=(.07,.567)[c]
        w=.404
        band(fig,x-.033,.826,w+.033,.046)
        text(fig,x+w/2-.016,.849,DATA[v],14,NAVY,True,"center")
        for row,tag in enumerate(POPS):
            base=(.536,.180)[row]
            ax=axis(fig,[x,base,w,.26],tag,zoom=True)
            ax.set_ylabel(tag,fontsize=13.8,weight="bold",color=COLOR[tag],labelpad=9)
            if row==1:ax.set_xlabel("频率（Hz）",fontsize=11)
            for j in [1,0]:
                f,a,ix=curves[v,ARMS[j],tag]
                k=ix[0];col=GREY if j else COLOR[tag]
                ax.plot(f,a,lw=1.95,color=col,ls=(0,(4,2)) if j else "-")
                ax.plot(f[k],a[k],color=col,marker="D" if j else "o",ms=7.3,mec="white",mew=1.15)
                label="关闭电耦合" if j else "标准"
                y=base-.058-(.022 if row else 0)
                text(fig,x+j*.196,y,f"{label}    {f[k]:.2f} Hz   /   {a[k]:,.2f}",10.8,col,True)
    rule(fig,.069)
    text(fig,.025,.045,"标注依次为 θ 局部峰频率与峰高。峰高描述平滑曲线在单个频点的值，频带总功率需另行计算。两组静息记录各一次。",11,DIM)
    text(fig,.025,.018,"BSB 原始记录的两组背景脉冲不同。校准版标准组与关闭电耦合组的输入完全相同。",10.4,DIM)
    fig.savefig(OUT/"theta.png",dpi=200)
    pdf.savefig(fig)
    plt.close(fig)


def extended(curves,pdf):
    fig=plt.figure(figsize=(17.4,12.4))
    text(fig,.025,.958,"校准版    /    四种条件下的静息功率谱",22.8,NAVY,True)
    text(fig,.025,.914,"沿用图 3a 算法和功率标度。每个条件 4 秒，四组使用相同的苔藓纤维脉冲。各列共用纵轴，灰带为 5–10 Hz。",11.6,DIM)
    for c,tag in enumerate(POPS):
        left=(.081,.570)[c]
        w=.402
        band(fig,left-.035,.852,w+.035,.039)
        text(fig,left+w/2-.017,.871,"GrC   颗粒细胞" if c==0 else "GoC   高尔基细胞",14,COLOR[tag],True,"center")
        for j,arm in enumerate(ARMS):
            base=.688-.193*j
            ax=axis(fig,[left,base,w,.134],tag,extra=True)
            f,a,ix=curves["calibrated",arm,tag]
            col=GREY if j==1 else COLOR[tag]
            assert a.max()<ax.get_ylim()[1]
            ax.plot(f,a,color=col,lw=1.61)
            text(fig,left,base+.152,LABELS[j],11,NAVY,True)
            text(fig,left+w,base+.152,f"θ 局部峰  {f[ix[0]]:.2f} Hz     全谱峰  {f[ix[1]]:.2f} Hz",10.5,DIM,False,"right")
            if j==3:ax.set_xlabel("频率（Hz）",fontsize=11)
    rule(fig,.051)
    text(fig,.025,.033,"第三行同时关闭 GoC 对 GrC 的前馈和反馈突触抑制，保留持续性抑制。第四行保留 GoC 对 GrC 的抑制。",10.3,DIM)
    text(fig,.025,.012,"后两组缺少对应的 BSB 四秒静息记录。纵轴从 0 起，完整的平滑输出见数据表。",10.3,DIM)
    fig.savefig(OUT/"calibrated_four.png",dpi=200)
    pdf.savefig(fig)
    plt.close(fig)


if __name__=="__main__":
    style()
    curves=load()
    with PdfPages(OUT/"figure3a.pdf",metadata={"Title":"图 3a 颗粒层静息功率谱"}) as pdf:
        plot_main(curves,tuple(DATA),pdf)
        detail(curves,pdf)
        extended(curves,pdf)
    for model in DATA:
        plot_main(curves,(model,))
