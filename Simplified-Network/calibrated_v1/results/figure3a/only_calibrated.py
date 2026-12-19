"""Four calibrated runs only. Run python -B only_calibrated.py alongside render.py."""
import csv
import hashlib
import json
import numpy as np
from render import (OUT as DIR, PREV, PAIRED, ARMS, POPS, from_calibrated, paper_spectrum,
                    peaks, style, plt, PdfPages, band, text, rule, Line2D, NAVY, DIM, SOFT)

OUT = DIR / "only_calibrated"
GROUPS = ["标准", "关闭 GoC 间电耦合", "关闭 GoC 对 GrC 的突触抑制", "关闭 GoC 间互抑与电耦合"]
SHORT = ["标准", "关闭电耦合", "关闭 GoC 对 GrC 抑制", "关闭互抑与电耦合"]
PEN = ["#243951", "#007F86", "#C54816", "#7148B1"]
NAMES = {"GrC": "GrC   颗粒细胞", "GoC": "GoC   高尔基细胞"}


def read_calibrated():
    data = {}
    inputs = set()
    rows, features = [], []
    for j, condition in enumerate(ARMS):
        path = PREV / ("rest_calibrated_" + condition + ".npz")
        info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        assert (info["start"], info["duration_ms"]) == (4000,4000)
        root = PAIRED / ("calibrated-v1-1218a" if j < 2 else "rest-v1-1218a/calibrated")
        digest = hashlib.sha256((root / condition / "rest/input.json").read_bytes()).hexdigest()
        assert digest == info["input_sha256"]
        inputs.add(digest)
        events = from_calibrated(j)
        with np.load(path, allow_pickle=False) as prior:
            for tag, (pop, _) in POPS.items():
                f, raw, check = paper_spectrum(events[tag])
                np.testing.assert_array_equal(f, prior[pop + "_author_Hz"])
                np.testing.assert_allclose(raw, prior[pop + "_author_raw"], atol=1e-9, rtol=1e-10)
                y = prior[pop + "_author_smooth"]
                assert np.max(abs(check-y)) < y.max() * 1.e-6
                ix = peaks(f,y)
                np.testing.assert_array_equal(ix, peaks(f,check))
                data[j,tag] = f,y,ix
                t,top,lo = ix
                _, ref, ref_i = data[0,tag]
                delta = (y[t] / ref[ref_i[0]] - 1) * 100
                rows.extend([condition,tag,x,a,b] for x,a,b in zip(f,raw,y))
                features.append([condition,tag,f[t],y[t],delta,f[top],y[top],f[lo],y[lo]])
                print(condition,tag,"theta",f[t],round(y[t],4),"relative pct",round(delta,3))
    assert len(inputs)==1 and len(rows)==6360 and len(features)==8
    for filename,fields,out in [
        ("spectra",["frequency_Hz","raw_count_power","smoothed_count_power"],rows),
        ("peaks",["theta_local_Hz","theta_local_height","theta_height_change_pct",
                  "full_peak_Hz","full_peak_height","peak_3_30_Hz","peak_3_30_height"],features)]:
        with (OUT/(filename+".csv")).open("w",encoding="utf-8-sig",newline="") as s:
            w=csv.writer(s)
            w.writerow(["calibrated_condition","population",*fields])
            w.writerows(out)
    return data


def mark(fig,x,y,width,j):
    fig.add_artist(Line2D([x,x+width],[y,y],transform=fig.transFigure,
                         color=PEN[j],lw=2.05,linestyle="-" if j else (0,(3.1,2.1))))


def graph(fig,rect,tag,zoom=False):
    ax=fig.add_axes(rect)
    ax.axvspan(5,10,fc="#E7EBEF",lw=0,zorder=0)
    ax.set_xlim((3,30) if zoom else (0,200))
    ax.set_xticks([3,5,10,15,20,25,30] if zoom else [0,50,100,150,200])
    if tag=="GrC":
        ax.set_ylim(0,90000)
        ax.set_yticks([0,30000,60000,90000],["0","30k","60k","90k"])
    else:
        ax.set_ylim(0,40)
        ax.set_yticks([0,10,20,30,40])
    ax.grid(axis="y",color="#E0E6EA",linewidth=.75)
    ax.tick_params(length=3.2,pad=4,labelsize=10.5)
    ax.set_ylabel("功率",labelpad=8,color=DIM,fontsize=10.8)
    return ax


def finish(fig, name, pdf):
    fig.savefig(OUT/(name+".png"),dpi=210)
    pdf.savefig(fig)
    plt.close(fig)


def full(data,pdf):
    fig=plt.figure(figsize=(18.6,13.1))
    text(fig,.025,.956,"校准版   /   四种条件下的静息功率谱",23.4,NAVY,True)
    text(fig,.972,.956,"同一组 4 Hz 苔藓纤维输入    ·    每个条件 1 次，每次 4 秒",12.1,DIM,False,"right")
    text(fig,.025,.913,"图 3a 算法    ·    灰带为 θ 频段（5–10 Hz）    ·    各列使用统一的线性纵轴，保留原始功率标度",11.4,DIM)
    mark(fig,.757,.913,.036,0)
    text(fig,.802,.913,"干预组中的虚线为标准组",11.1,DIM)
    for x,tag in zip([.218,.625],POPS):
        band(fig,x-.037,.854,.39,.037)
        text(fig,x+.158,.872,NAMES[tag],14.1,NAVY,True,"center")
    for j in range(4):
        y=.690-.191*j
        band(fig,.024,y+.024,.003,.082,PEN[j])
        name=["标准","关闭 GoC 间\n电耦合","关闭 GoC 对 GrC\n的突触抑制","关闭 GoC 间\n互抑与电耦合"][j]
        text(fig,.038,y+.065,name,13.1,PEN[j],True)
        for x,tag in zip([.218,.625],POPS):
            ax=graph(fig,[x,y,.351,.133],tag)
            f,v,idx=data[j,tag]
            assert v.max() < ax.get_ylim()[1]
            ax.plot(f,v,color=PEN[j],lw=1.72,zorder=3)
            if j:
                xf,ref,_=data[0,tag]
                ax.plot(xf,ref,color=PEN[0],lw=1.34,ls=(0,(3.1,2.1)),alpha=.86,zorder=4)
            if j==3:ax.set_xlabel("频率（Hz）",fontsize=10.5,labelpad=3)
            text(fig,x,y+.151,f"θ 局部峰   {f[idx[0]]:.2f} Hz",10.7,PEN[j],True)
            text(fig,x+.351,y+.151,f"全谱最高峰   {f[idx[1]]:.2f} Hz",10.55,DIM,False,"right")
    rule(fig,.063)
    text(fig,.024,.041,"第三行同时切断 GoC 对 GrC 的前馈与反馈突触抑制，保留持续性抑制。第四行只关闭 GoC 之间的化学互抑和电耦合，保留 GoC 对 GrC 的抑制。",10.8,NAVY,True)
    text(fig,.024,.016,"每 2.5 ms 统计全群脉冲总数，加 Blackman 窗后做 FFT。跳过最初 5 个频点，再用 51 点六阶 Savitzky–Golay 滤波。纵轴从 0 起，平滑负值保留在数据表中。",10.1,DIM)
    finish(fig,"full",pdf)


def zoom(data,pdf):
    fig=plt.figure(figsize=(18.6,10.5))
    text(fig,.025,.951,"校准版   /   四组低频功率谱对照",23.1,NAVY,True)
    text(fig,.975,.951,"3–30 Hz    ·    灰带为 θ 频段（5–10 Hz）",12.2,DIM,False,"right")
    text(fig,.025,.901,"低频曲线直接截取自图 3a 算法的全谱结果。圆点标出各组在 θ 频段内最高的局部峰，右表按各组自己的峰位读取功率。",11.7,DIM)
    rule(fig,.867)
    for tag,base in (("GrC",.53),("GoC",.139)):
        ax=graph(fig,[.083,base,.473,.27],tag,zoom=True)
        ax.set_xlabel("频率（Hz）",fontsize=11.3,labelpad=4)
        text(fig,.025,base+.306,NAMES[tag],15.1,NAVY,True)
        _,ref,k=data[0,tag]
        refh=ref[k[0]]
        band(fig,.592,base+.227,.385,.049)
        text(fig,.604,base+.252,"条件",10.5,DIM,True)
        for x,label in zip([.801,.891,.966],["峰频（Hz）","θ 局部峰高","峰高变化"]):
            text(fig,x,base+.252,label,10.4,DIM,True,"right")
        for j in [2,3,1,0]:
            f,v,idx=data[j,tag]
            i=idx[0]
            delta=100*(v[i]/refh-1)
            sel=(f>=3)&(f<=30)
            ax.plot(f[sel],v[sel],color=PEN[j],lw=2 if j else 1.65,
                    ls="-" if j else (0,(3.1,2.1)))
            ax.scatter(f[i],v[i],s=62 if j else 29,color=PEN[j],zorder=(6 if not j else 5),
                       edgecolors="white",linewidths=1.)
            y=base+.194-.054*j
            mark(fig,.603,y,.019,j)
            text(fig,.629,y,SHORT[j],10.4,PEN[j],True)
            text(fig,.801,y,f"{f[i]:.2f}",11.1,NAVY,False,"right")
            text(fig,.891,y,(f"{v[i]:,.1f}" if tag=="GrC" else f"{v[i]:.2f}"),11.1,NAVY,True,"right")
            text(fig,.966,y,(f"{delta:+.2f}%" if j else "基准"),11.1,PEN[j],True,"right")
            band(fig,.592,y-.027,.385,.00085,SOFT)
    rule(fig,.065)
    text(fig,.025,.039,"峰高变化以各自细胞群的标准组为基准。峰高只代表一个频点的平滑值，不能用它代替整个 θ 频段的积分功率。",10.8,NAVY,True)
    text(fig,.025,.014,"四组共用同一条 4 Hz 背景输入，每组仅记录 4 秒。各组差异为单次模拟结果。",10.25,DIM)
    finish(fig,"low",pdf)


if __name__=="__main__":
    style()
    OUT.mkdir(exist_ok=True)
    measurements=read_calibrated()
    with PdfPages(OUT/"calibrated_four.pdf",metadata={"Title":"校准版四组静息功率谱"}) as pages:
        full(measurements,pages)
        zoom(measurements,pages)
