"""Plot the calibrated and BSB figure 4 comparisons. Run compute.py first."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from compute import OUT, SETS, AXIS, WIDTHS

NAVY="#162D43"
TEXT="#445C70"
GRID="#DBE3E9"
COUPLED="#3E38A0"
INDIRECT="#9790DC"
OFF="#CE384F"
DARK="#313C47"
TEAL="#086660"
WARN="#92460D"
HEAD=["BSB 图 4 档案", "BSB 静息原始记录", "校准版静息记录"]
TITLE=["同步强度与电紧张距离","近邻 GoC 的放电互相关","近邻脉冲重合率","同步放电的空间分布"]
LEFT=[.069,.392,.715]
WIDTH=.249
MAIN=("#FDF1E1","#EAF2F6","#E6F3F1")
HC=(WARN,NAVY,TEAL)
TICKS=[-300,-150,0,150,300]
LEVELS=np.arange(0,30,2)
META=json.loads((OUT/"validation.json").read_text(encoding="utf-8"))
METRICS=META["results"]
PLOTS={}


def values(name):
    with (OUT/(name+".csv")).open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def col(rows,k):
    return np.array([float(r[k]) for r in rows])


def load():
    tables=[values(key) for key in ("a_distance","b_lag","c_coincidence","d_density")]
    for name in SETS:
        a,b,c,d=[[r for r in table if r["dataset"]==name] for table in tables]
        panels=[]
        for rows,arr,xkey,ykey in (
            (a,("coupled","no_gap","uniform"),"electrotonic_distance","mean_zmax"),
            (b,("direct","indirect","no_gap"),"paper_axis_ms","mean_z"),
            (c,("control","no_gap","uniform"),"halfwidth_ms","percent")):
            lines=[]
            for group in arr:
                r=[r for r in rows if r["group"]==group]
                lines.append((col(r,xkey),col(r,ykey),col(r,"sem_pp") if rows is c else None))
            panels.append(lines)
        panels.append(col(d,"density_per_mm2").reshape(50,50))
        PLOTS[name]=panels
    variants=values("audit_c")
    PLOTS["c_lex"]=[]
    for group in ("lex_standard","lex_real_off","lex_standard_with_self_script_KO","lex_random"):
        r=[r for r in variants if r["variant"]==group]
        PLOTS["c_lex"].append((WIDTHS,col(r,"percent"),col(r,"sem_pp")))
    PLOTS["d_lex"]=col(values("audit_d"),"lex_density_per_mm2").reshape(50,50)


def fonts():
    names=[]
    for face in ("msyh.ttc","msyhbd.ttc"):
        path=Path("C:/Windows/Fonts")/face
        if path.exists():
            fm.fontManager.addfont(str(path))
            names.append(fm.FontProperties(fname=path).get_name())
    mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":names+["Noto Sans CJK SC","DejaVu Sans"],
                         "axes.unicode_minus":False,"pdf.fonttype":42,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.edgecolor":"#8A9BA7",
                         "xtick.color":TEXT,"ytick.color":TEXT,"axes.labelcolor":TEXT,
                         "axes.axisbelow":True,"path.simplify":False,"lines.solid_joinstyle":"round",
                         "lines.solid_capstyle":"round","figure.facecolor":"white","savefig.facecolor":"white"})


def t(fig,x,y,label,size=11,c=NAVY,bold=False,align="left"):
    fig.text(x,y,label,fontsize=size,color=c,va="center",ha=align,weight="bold" if bold else "normal")


def band(fig,x,y,w,h,fc):
    fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,fc=fc,lw=0,zorder=-2))


def line(fig,x1,x2,y,color=GRID,lw=.85,ls="-"):
    fig.add_artist(Line2D([x1,x2],[y,y],transform=fig.transFigure,color=color,lw=lw,ls=ls))


def headers(fig,y,h,p=None):
    if p is None:
        sub=["4a、4b、4d 增强，4c 标准    ·    分段 2 秒",
             "标准电耦合    ·    连续 4 秒","标准电耦合    ·    连续 4 秒"]
    else:
        sub=[("标准组与关闭组" if p==2 else ("增强组" if p==3 else "增强组与关闭组"))+"    ·    分段 2 秒",
             "标准组    ·    连续 4 秒" if p==3 else "标准组与关闭组    ·    连续 4 秒",
             "标准组    ·    连续 4 秒" if p==3 else "标准组与关闭组    ·    连续 4 秒"]
    for i,left in enumerate(LEFT):
        band(fig,left-.032,y,WIDTH+.045,h,MAIN[i])
        center=left+WIDTH/2-.009
        t(fig,center,y+h*.696,HEAD[i],13.9,HC[i],True,"center")
        t(fig,center,y+h*.265,sub[i],10.5,HC[i],False,"center")


def legend(fig,p,y):
    if p==3:
        t(fig,.966,y,"水平面相对位置    ·    共用色阶    ·    亮色表示同步位置更集中",11.2,TEXT,False,"right")
        return
    labels=(["直接电耦合","间接电耦合","关闭电耦合"] if p==1 else
            ["标准","关闭电耦合","随机对照"] if p==2 else
            ["电耦合开启","关闭电耦合","随机对照"])
    inks=[COUPLED,INDIRECT,OFF] if p==1 else [COUPLED,OFF,DARK]
    for j,(word,ink) in enumerate(zip(labels,inks)):
        x=.596+j*.131
        line(fig,x,x+.024,y,ink,2.3,"--" if ink==DARK else "-")
        t(fig,x+.031,y,word,11.2,TEXT)


def draw_lines(ax,p,lines,size):
    if p==0:
        ax.set(xlim=(.08,1.47),ylim=(0,5),xticks=np.arange(.2,1.5,.2),yticks=np.arange(6))
        xlabel,ylabel="电紧张距离","最大互相关 z 分数"
    elif p==1:
        ax.set(xlim=(-5,5),ylim=(-.66,.68),xticks=[-4,-2,0,2,4],yticks=[-.6,-.4,-.2,0,.2,.4,.6])
        ax.axvline(0,color="#A6B3C2",ls=(0,(2,3)),lw=.9)
        xlabel,ylabel="时滞（ms）","平均互相关 z 分数"
    else:
        ax.set(xlim=(-.06,5.16),ylim=(-.5,44),xticks=np.arange(6),yticks=np.arange(0,41,10))
        xlabel,ylabel="重合时间窗半宽（ms）","重合脉冲（%）"
    ax.set_ylabel(ylabel,fontsize=size+1.1,labelpad=6)
    ax.set_xlabel(xlabel,fontsize=size+1.1,labelpad=4.5)
    ax.grid(axis="y",color=GRID,lw=.68)
    inks=[COUPLED,INDIRECT,OFF] if p==1 else [COUPLED,OFF,DARK]
    for j in reversed(range(3)):
        x,y,e=lines[j]
        color=inks[j]
        assert min(y)>=ax.get_ylim()[0] and max(y)<=ax.get_ylim()[1]
        typ=(0,(4,2.8)) if color==DARK else "-"
        if e is None:
            ax.plot(x,y,color=color,lw=1.85 if j==0 else 1.62,ls=typ)
        else:
            ax.errorbar(x,y,yerr=e,color=color,lw=1.75,marker=["o","s","^"][j],
                        ms=4.1,elinewidth=1.0,capsize=2.0,ls=typ,capthick=1)


def density(ax,grid,size,bar):
    assert grid.shape==(50,50) and 0<=grid.min() and grid.max()<=LEVELS[-1]
    im=ax.contourf(AXIS,AXIS,grid,levels=LEVELS,cmap="viridis",antialiased=False)
    ax.set(xlim=(-300,300),ylim=(-300,300),xticks=TICKS,yticks=TICKS)
    ax.set_xlabel("相对位置 x（μm）",fontsize=size+1.1,labelpad=4.5)
    ax.set_ylabel("相对位置 z（μm）",fontsize=size+1.1,labelpad=4.5)
    if bar:
        b=ax.inset_axes([1.031,0,.038,1.])
        cb=ax.figure.colorbar(im,cax=b,ticks=np.arange(0,29,4))
        cb.ax.tick_params(labelsize=size-1.2,length=2,pad=2)
        cb.outline.set_visible(False)


def panel(fig,p,j,left,bottom,width,height,small=False):
    ax=fig.add_axes([left,bottom,width,height])
    scale=9.8 if small else 11.4
    ax.tick_params(labelsize=scale,length=3,pad=3)
    dat=PLOTS[SETS[j]][p]
    if p==3:
        density(ax,dat,scale,j==2)
    else:
        draw_lines(ax,p,dat,scale)
    return ax


def keypoint(j,p):
    m=METRICS[SETS[j]]
    if p==0:
        x=m["a_first_last"]
        return f"距离窗口中心 0.10    开启 {x[0][0]:.2f}    关闭 {x[1][0]:.2f}"
    if p==1:
        a,b=m["b_direct_side_maxima_ms_z"]
        return f"直接对两侧峰    {a[0]:+.1f} ms    {b[0]:+.1f} ms"
    if p==2:
        a,b,r=m["c_percent_at_5ms"]
        return f"5 ms    开启 {a:.2f}%    关闭 {b:.2f}%"
    return f"密度最高值    {m['d_max_per_mm2']:.2f} / mm²"


def save(fig,stem,pdf,dpi=190):
    fig.savefig(OUT/(stem+".png"),dpi=dpi)
    pdf.savefig(fig)
    plt.close(fig)
    print("Rendered",stem,flush=True)


def overview(pdf):
    fig=plt.figure(figsize=(19.5,19.25))
    t(fig,.025,.97,"GoC 毫秒同步    /    图 4a–d 对照",23.6,NAVY,True)
    t(fig,.976,.97,"70 个 GoC     ·     苔藓纤维背景输入 4 Hz     ·     每种条件一条记录",12,TEXT,False,"right")
    t(fig,.025,.942,"左列重算论文作图档案。中、右两列均使用四秒静息记录，适合直接比较。各行共用坐标范围，按真实细胞编号配对。",12.3,TEXT)
    headers(fig,.874,.048)
    for p,bottom in enumerate([.702,.496,.290,.084]):
        y=bottom+.144
        t(fig,.025,y,"4"+"abcd"[p],14.5,TEAL,True)
        t(fig,.066,y,TITLE[p],14.9,NAVY,True)
        legend(fig,p,y)
        for j,x in enumerate(LEFT):
            panel(fig,p,j,x,bottom,WIDTH,.121,True)
            t(fig,x+WIDTH/2,bottom-.036,keypoint(j,p),10.45,HC[j],True,"center")
        if p<3: line(fig,.025,.975,bottom-.049,GRID,.65)
    line(fig,.025,.975,.025)
    t(fig,.025,.011,"左列增强档案为 gap×2.5，校准版缺少对应实验。4c 使用真实关闭组并排除自配对。4d 色阶为每平方毫米的概率密度。",10.6,TEXT)
    t(fig,.976,.011,"De Schepper 等，2022    /    Fig. 4",10.5,TEXT,False,"right")
    save(fig,"overview",pdf,180)


NOTES=[
    ("每对 GoC 按电接触数的倒数计算路径长度，再取最短路径。互相关按 5 ms 分箱，每次平移 0.5 ms，在中心窗口内取最大 z 分数。",
     "每条曲线按电紧张距离前后各 0.2 做滑动平均。关闭组仍按原接线计算距离。随机对照独立重排脉冲时刻，保留每个细胞的发放数。"),
    ("纳入胞体间距小于 100 μm 的非自身有向对，直接电耦合 384 对，间接电耦合 842 对。仅对互相关方差非零的细胞对取平均。",
     "互相关分箱 0.5 ms，平移步长 0.1 ms。曲线沿用作者显示坐标，标出的时滞来自实际平移量。左列耦合组使用增强记录，不能据此把峰位差归因于模型。"),
    ("仅纳入相距小于 100 μm 的非自身有向对。每个源脉冲在目标时间窗内命中一次或多次均计一次。横轴为 5 ms 时，前后各取 5 ms。",
     "曲线按源脉冲数加权。误差线沿用作者算法，表示细胞对重合率的描述性标准误。按真实细胞编号配对，采用实际关闭组，原脚本差异另页展示。"),
    ("以源细胞为原点，统计另一细胞在前后各 5 ms 内发生脉冲的概率。使用全部非自身有向对，按各对的重合率加权，估计水平面上的二维核密度。",
     "50 × 50 网格使用相同色阶，密度单位为每平方毫米。坐标轴单位为微米。空间分布按总量归一化，亮色表示位置集中程度，不能直接解读成重合率。")
]
def single(pdf,p):
    fig=plt.figure(figsize=(19.8,8.35))
    t(fig,.025,.935,f"图 4{'abcd'[p]}    /    {TITLE[p]}",22.7,NAVY,True)
    legend(fig,p,.933)
    t(fig,.025,.864,"左列采用作者绘图程序指定的活动文件。中、右两列均为标准接线下的 4 Hz 静息实验，各一条记录。",12.3,TEXT)
    headers(fig,.739,.092,p)
    for j,x in enumerate(LEFT):
        panel(fig,p,j,x,.285,WIDTH,.402)
        t(fig,x+.5*WIDTH,.174,keypoint(j,p),12,HC[j],True,"center")
    line(fig,.025,.975,.137)
    t(fig,.025,.099,NOTES[p][0],11.3,TEXT)
    t(fig,.025,.051,NOTES[p][1],11.3,TEXT)
    save(fig,"fig4"+"abcd"[p],pdf,195)

def audit(pdf):
    fig=plt.figure(figsize=(17.8,12.5))
    t(fig,.025,.958,"图 4c、4d    /    细胞排序和关闭组选择的影响",21.8,NAVY,True)
    t(fig,.025,.912,"使用同一批 BSB 图 4 档案。左列复核按记录键名的字符串顺序枚举脉冲的影响，右列将脉冲与同一细胞的三维坐标对齐。",11.9,TEXT)
    for j,x in enumerate([.087,.574]):
        band(fig,x-.034,.832,.421,.054,[MAIN[0],MAIN[2]][j])
        t(fig,x+.176,.859,["按记录键名排序，10 排在 2 之前","按细胞 ID 匹配空间坐标"][j],13.1,[WARN,TEAL][j],True,"center")
        ax=fig.add_axes([x,.589,.377,.202])
        ca=PLOTS["c_lex"] if not j else PLOTS[SETS[0]][2]
        normal=[ca[0],ca[1],ca[-1]]
        draw_lines(ax,2,normal,10.4)
        if j==0:
            hx,hy,he=ca[2]
            ax.errorbar(hx,hy,yerr=he,marker="d",ms=3.4,color="#C78212",lw=1.6,ls=":",capsize=1.5)
        for a,(ink,key,serie) in enumerate(zip([COUPLED,OFF,DARK],["标准","真实关闭","随机"],normal)):
            t(fig,x+.128*a,.515,f"{key}  {serie[1][-1]:.2f}%",10.8,ink,True)
        if j==0:
            t(fig,x,.483,f"金色点线为脚本无缓存时的“关闭”分支，5 ms 处为 {ca[2][1][-1]:.2f}%。",10.5,WARN,True)
        else:
            t(fig,x,.483,"主图采用本列结果，标准和实际关闭组均剔除自配对。",10.5,TEAL,True)
        ax=fig.add_axes([x,.185,.377,.235])
        ax.tick_params(labelsize=10.2)
        grid=PLOTS["d_lex"] if j==0 else PLOTS[SETS[0]][3]
        density(ax,grid,10.5,j==1)
        t(fig,x+.18,.106,f"增强组    ·    密度最高值 {grid.max():.2f} / mm²",11.1,NAVY,True,"center")
    line(fig,.025,.975,.084)
    t(fig,.025,.057,"4c 公开程序的无缓存分支把标准组数据用于“关闭”曲线，还计入了自身配对。该曲线不能代表真正的关闭组。作者当年的缓存不可核实，无法确认最终拼图使用的分支。",10.6,TEXT)
    t(fig,.025,.027,"图注写有 1,181 对。按真实编号，标准组和关闭组分别有 1,164 和 1,131 个非静默源近邻有向对。4d 的颜色和主图一致，左列展示排序对空间密度的影响。",10.6,TEXT)
    save(fig,"audit",pdf,180)


def methods(pdf):
    fig=plt.figure(figsize=(16.6,11.85))
    t(fig,.037,.948,"记录来源与复算方法",22.5,NAVY,True)
    t(fig,.038,.898,"每项用一条现有记录。图 4 档案与四秒静息档案分开呈现，两个模型的输入序列没有配对。",12.6,TEXT)
    notes=[
        ("01    论文作图档案",
         "4a、4b、4d 的电耦合开启条件取自 results_gapx2.5.hdf5。4c 标准条件取自 golgi_spike_example.hdf5。",
         "关闭条件取自 results_gap_knockout.hdf5。取仿真 5.5–6.0 秒及 6.5–8.0 秒两段，保留时间间隙。增强组和关闭组刺激的 MF 不同。",
         "增强文件按所用数据块交叉核验，未核实整个归档的 MD5。增强记录不能确定新增接触的实际位置，接线分类按 balanced.hdf5。"),
        ("02    四秒静息对照",
         "BSB 使用 oscillations_4Hz 和 oscillations_4Hz_noGap 两条原始记录。校准版使用 control 和 no_gap 两组，苔藓纤维背景输入完全相同。",
         "均取 4–8 秒连续静息段。BSB 两组输入时刻不同。校准版标准组每个电接触 1 nS。未用其他版本或额外乘电导的结果替代缺少的增强组。",
         "70 个 GoC 共 4,830 个非自身有向对，距离小于 100 μm 的有 1,226 对。按原始连接表，直接对 384，间接对 842。"),
        ("03    互相关与随机对照",
         "4a 用 5 ms 分箱，在前后各 100 ms 内每 0.5 ms 平移一次。逐箱取两列脉冲数中较小的值后求和，再对每个细胞对单独标准化。",
         "窗口取 −2.5 至 +2.0 ms 内的最大 z 分数，按最短电紧张距离滑动平均。4b 用 0.5 ms 分箱，真实平移量从 −5.0 到 +4.9 ms。",
         "4b 沿用原程序将 100 点等距画在 −5 至 +5 ms。数据表另存实际时滞。原程序未固定随机数，重算固定种子 706，随机时刻在有效总时长内均匀生成。"),
        ("04    重合率与空间密度",
         "4c 只计非自身近邻。有效有向对数随静默源细胞变化。只要目标细胞在给定时间窗内发放至少一次，就记该源脉冲命中一次。",
         "误差线是细胞对重合率的总体标准差除以有效对数的平方根。细胞对共享神经元，误差线不能表示独立实验间的差异。",
         "4d 采用所有有源脉冲的非自身有向对。按 5 ms 半宽的重合率加权，使用 Scott 带宽，核密度坐标均为相对水平位移。")
    ]
    for i,part in enumerate(notes):
        y=.837-i*.181
        band(fig,.035,y-.020,.930,.046,MAIN[1])
        t(fig,.047,y+.003,part[0],13.1,TEAL,True)
        for k,content in enumerate(part[1:]):
            t(fig,.047,y-.048-.037*k,content,10.85,TEXT)
    line(fig,.035,.965,.123)
    t(fig,.038,.095,"原文    De Schepper et al. (2022), Communications Biology 5, 1240.    DOI  10.1038/s42003-022-04213-y",10.4,NAVY,True)
    t(fig,.038,.064,"原始数据    Zenodo 7230288（接线）、7231068（增强）、7231161（标准示例及关闭）、7231187（四秒静息）",10.25,TEXT)
    t(fig,.038,.034,"代码    Helveg/deschepper-etal-2022-source  ·  897eb74    /    plots/rev1.py、goc_sync_dist.py、goc_sync_hist.py、goc_nsync.py、goc_nspos.py",10.25,TEXT)
    pdf.savefig(fig)
    plt.close(fig)


if __name__=="__main__":
    fonts()
    load()
    with PdfPages(OUT/"figure4.pdf",metadata={"Title":"图 4 复算与校准版 GoC 毫秒同步对照"}) as pdf:
        overview(pdf)
        for p in range(4):single(pdf,p)
        audit(pdf)
        methods(pdf)
