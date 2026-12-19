"""Plot paired observations. Requires matplotlib and a CJK font."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from analyze import metrics,travel,MODELS,predict

font_names={f.name for f in font_manager.fontManager.ttflist}
for name in ("Microsoft YaHei","Noto Sans CJK SC","SimHei","WenQuanYi Zen Hei"):
    if name in font_names:
        plt.rcParams["font.sans-serif"]=[name,"DejaVu Sans"]
        break
plt.rcParams.update({"axes.unicode_minus":False,"font.size":10,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.edgecolor":"#bed0dc","axes.linewidth":.8,
                     "axes.labelcolor":"#365263","text.color":"#163344","xtick.color":"#365263",
                     "ytick.color":"#365263","axes.titleweight":"bold","axes.titlesize":12})

def draw(out,dt):
    meta=json.loads((out/f"protocol_{dt}.json").read_text())
    with np.load(out/f"traces_{dt}.npz") as z:
        v=dict(z)
    cases=meta["cases"]
    names=[c["name"] for c in cases]
    t=v["t"]
    ts,rows=metrics(t,v,cases)
    cal,pairs=travel(cases,ts,meta["sites_um"][2:])
    colours=["#146396","#ce5327"]
    styles=["solid",(0,(4,2))]
    fig,ax=plt.subplots(3,2,figsize=(12.7,10.2))
    fig.subplots_adjust(left=.085,right=.96,top=.85,bottom=.10,hspace=.64,wspace=.26)
    fig.text(.05,.944,"小脑颗粒细胞  |  114 室与 20 室单细胞对照",weight="bold",size=21)
    fig.text(.05,.906,f"BrainCell     32 °C     双精度     步长 {dt} ms     25 组独立刺激条件",color="#446476",size=11)
    fig.legend([Line2D([0],[0],color=c,lw=2.3,ls=l) for c,l in zip(colours,styles)],
               ["114 室参照","20 室候选"],ncol=2,frameon=False,loc="upper right",bbox_to_anchor=(.957,.96))
    def voltage(a,case,xmin,xmax,title,subtract_blank=False):
        i=names.index(case)
        for m,c,l in zip(MODELS,colours,styles):
            y=v[m+"_soma"][:,i]
            if subtract_blank: y=y-v[m+"_soma"][:,0]
            a.plot(t,y,lw=1.65,color=c,ls=l)
        a.set(xlim=(xmin,xmax),xlabel="时间（ms）",
              ylabel="相对空白的电压（mV）" if subtract_blank else "胞体电压（mV）")
        a.set_title(title,loc="left",pad=9)
    a=ax[0,0]
    steps=[r for r in rows if r["type"]=="step"]
    for m,c,l in zip(MODELS,colours,styles):
        a.plot([int(r["protocol"][4:]) for r in steps],[r[m+"_count"] for r in steps],
               lw=1.7,ls=l,color=c,marker="o" if m=="full" else "x",ms=6,mfc="white")
    a.set(xlabel="持续 90 ms 的注入电流（pA）",ylabel="胞体脉冲数",ylim=(0,None))
    a.set_title("A   胞体发放对注入电流的响应",loc="left",pad=9)
    h=steps[-1]
    a.annotate("70 pA 时近端 PF 仍有\n%d 和 %d 次事件" %
               (h["full_pf30_count"],h["reduced_pf30_count"]),
               xy=(70,h["full_count"]),xytext=(41,3.2),
               arrowprops={"arrowstyle":"->","color":"#476479"},size=9,color="#445c70")
    voltage(ax[0,1],"step30",8,108,"B   30 pA 阶跃")
    voltage(ax[1,0],"mf1",17,55,"C   单根树突一次兴奋输入引起的电位变化",True)
    voltage(ax[1,1],"burst2_gaba+0",16,57,"D   两根树突重复兴奋，同步加入抑制")
    for a,site,label in [(ax[2,0],"pf30","E   近端 30 μm 处的事件时间误差"),
                          (ax[2,1],"pf990","F   远端传导延迟与到达时刻的误差")]:
        if site=="pf30":
            for k,(typ,clr,title) in enumerate((("step","#146396","电流阶跃"),("syn","#188172","突触输入"),("pulse","#8959aa","双脉冲"))):
                z=[]
                for i,case in enumerate(cases):
                    f=ts["full_pf30"][i]
                    r=ts["reduced_pf30"][i]
                    if case["kind"]==typ and len(f)==len(r) and len(f):
                        z.extend(abs(r-f))
                if z:
                    a.scatter(np.linspace(k-.16,k+.16,len(z)),sorted(z),s=15,alpha=.8,color=clr)
            a.set_xticks([0,1,2],["电流阶跃","突触输入","双脉冲"])
            a.set(xlim=(-.5,2.5),ylabel="绝对误差（ms）")
            a.set_ylim(bottom=0)
        else:
            arrival,lag=[],[]
            for x in cal:
                ss=[r for r in pairs if r["matched"] and r["group"]=="test" and r["distance_um"]==x]
                errors=[]
                for r in ss:
                    i=names.index(r["protocol"])
                    src=ts["reduced_pf30"][i]
                    actual=ts["full_pf"+str(x)][i]-ts["full_pf30"][i]
                    errors.extend(abs(predict(src,cal[x])-src-actual))
                lag.append(max(errors,default=np.nan))
                arrival.append(max((r["total_worst_ms"] for r in ss),default=np.nan))
            a.plot(list(cal),arrival,"o-",lw=1.7,color="#7645a0",label="到达时刻")
            a.plot(list(cal),lag,"s-",lw=1.7,color="#188172",label="从 30 μm 起的传导延迟")
            a.set(xlabel="距分叉点的距离（μm）",ylabel="最大绝对误差（ms，对数轴）",xlim=(0,1040))
            a.set_yscale("log")
            a.legend(loc="center right",bbox_to_anchor=(1.,.75),frameon=False,fontsize=9)
        a.axhline(.2,color="#ce5327",ls=":",lw=1.7)
        a.set_title(label,loc="left",pad=9)
    for a in ax.flat:
        a.grid(axis="y",alpha=.5,color="#d2dfe5",lw=.7)
        a.set_axisbelow(True)
    fig.text(.052,.028,"下排只画事件数匹配的条件。橙色点线为 0.2 ms。远端以近端事件和脉冲间隔预测，已排除五组校准数据。",size=10,color="#446476")
    fig.savefig(out/f"paired_{dt}.png",dpi=155)
    plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dt",type=float,default=.0125)
    p.add_argument("--output",type=Path,default=Path(__file__).resolve().parent/"results")
    args=p.parse_args()
    draw(args.output,args.dt)
