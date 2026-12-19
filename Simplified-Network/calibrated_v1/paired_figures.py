"""Rebuild the figures in the full-network report using verified arrays."""
import csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from paired_metrics import OUT, AUTH, ARMS, ROOT, GRC, GOC, LONG, VERSIONS, SEEDS, read_results, archive
from sensory import psth

FONT=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if FONT.exists():
    fontManager.addfont(str(FONT))
    family=FontProperties(fname=str(FONT)).get_name()
else:
    family='Noto Sans CJK SC'
INK='#183049'
LIGHT='#dbe5ee'
DIM='#5a6f82'
COLOR=dict(bsb='#24394c',baseline='#bf592b',calibrated='#007b75')
NAME=dict(bsb='BSB 原始记录',baseline='原始 full-v2',calibrated='校准版')
TITLE=dict(zip(ARMS,['标准','关闭电耦合','关闭 GoC 对 GrC 突触抑制','关闭 GoC 互抑与电耦合']))
SHORT=['标准','关电耦合','关 GrC 突触抑制','关互抑与电耦合']
MARK=dict(bsb='s',baseline='o',calibrated='D')
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':[family,'DejaVu Sans'],
    'font.size':10,'axes.titlesize':11,'axes.titleweight':'bold','axes.labelcolor':DIM,
    'axes.edgecolor':LIGHT,'axes.spines.right':False,'axes.spines.top':False,
    'axes.grid':False,'axes.unicode_minus':False,'xtick.color':DIM,'ytick.color':DIM,
    'xtick.labelsize':9,'ytick.labelsize':9,'text.color':INK,'axes.titlecolor':INK,
    'axes.axisbelow':True,'lines.linewidth':1.65,'axes.titlepad':9,'xtick.major.size':3,
    'ytick.major.size':3,'figure.facecolor':'white','savefig.facecolor':'white'})


def table(name):
    with (OUT/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def sheet(title,note,rows=2,cols=4,width=15,height=7.3,bottom=.13,top=.795,wspace=.29,hspace=.50):
    f,axs=plt.subplots(rows,cols,figsize=(width,height),squeeze=False)
    f.subplots_adjust(left=.07,right=.978,bottom=bottom,top=top,wspace=wspace,hspace=hspace)
    f.text(.054,.94,title,fontsize=17,weight='bold')
    f.text(.054,.887,note,fontsize=10.4,color=DIM)
    legend=[Line2D([],[],color=COLOR[v],label=NAME[v],marker=MARK[v],markersize=5) for v in VERSIONS]
    f.legend(handles=legend,loc='upper right',bbox_to_anchor=(.984,.982),frameon=False,ncol=3,columnspacing=1.45)
    return f,axs


def finish(f,key,caption):
    f.text(.054,.032,caption,fontsize=9.2,color=DIM)
    f.savefig(OUT/(key+'.png'),dpi=175)
    plt.close(f)


def rhythm():
    f,ax=sheet('同一频谱算法下的四组静息活动',
        '连续 4 秒  ·  每 2.5 毫秒计数  ·  Blackman 窗与原图平滑算法  ·  淡色区域为 5 至 10 Hz')
    for i,a in enumerate(ARMS):
        for j,(p,label) in enumerate([(GRC,'GrC'),(GOC,'GoC')]):
            g=ax[j,i]
            g.axvspan(5,10,color='#e2f1ee',zorder=-3)
            g.grid(axis='y',color=LIGHT,linewidth=.6)
            if not j:
                g.set_title(TITLE[a],pad=12)
            for v in VERSIONS:
                if v=='bsb' and a not in LONG:
                    continue
                with np.load(OUT/f'rest_{v}_{a}.npz') as d:
                    x,y=d[p+'_author_Hz'],d[p+'_author_smooth']
                take=(x>=3)&(x<=30)
                z=y/y[take].max()
                g.plot(x[take],z[take],color=COLOR[v],lw=1.6)
                z0=read_results(f'rest_{v}_{a}.json')['oscillations'][p]['author_smooth_theta_local']
                if z0:
                    g.plot(z0['Hz'],z[np.argmin(abs(x-z0['Hz']))],marker=MARK[v],
                           markeredgecolor='white',ms=6,mew=.6,color=COLOR[v])
            if not i:
                g.set_ylabel(label+'  相对谱强度')
            if j:
                g.set_xlabel('频率  (Hz)')
            g.set(xlim=(3,30),xticks=[5,10,15,20,25,30],ylim=(-.32,1.12),yticks=[0,.5,1])
    finish(f,'spectra','每条曲线以自身 3 至 30 Hz 的平滑最高值归一化。标记为最强 theta 局部峰。平滑可出现负值。右两组没有同条件 BSB 四秒档案。')


def dots(ax,rows,key,label,scale=1):
    ax.set_title(label,loc='left')
    ax.grid(axis='x',color=LIGHT,linewidth=.75)
    ax.set_yticks(np.arange(4),SHORT)
    ax.set_ylim(3.55,-.55)
    for i,a in enumerate(ARMS):
        for vi,v in enumerate(VERSIONS):
            r=rows.get((v,a))
            if r and r[key]!='':
                ax.plot(scale*float(r[key]),i+.19*(vi-1),marker=MARK[v],ms=6.5,color=COLOR[v],
                        mec='white',mew=.55,linestyle='none')
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))


def synchrony():
    f,ax=sheet('静息放电与 GoC 近邻同步',
        '距离小于 100 微米的非自身有向对  ·  每个源脉冲仅计一次命中  ·  保留未发放的目标细胞',
        cols=3,width=15.8,height=8.2,wspace=.56,hspace=.43,top=.80)
    f.subplots_adjust(left=.113)
    rows={(r['version'],r['arm']):r for r in table('rest.csv')}
    choices=[('gr_Hz','GrC 平均放电率  (Hz)',1),('go_Hz','GoC 平均放电率  (Hz)',1),
             ('near_raw','5 毫秒内重合率  (%)',100),('near_excess','扣除局部期望  (百分点)',100),
             ('direct_excess','原图直接相连对  (百分点)',100),('indirect_excess','原图间接相连对  (百分点)',100)]
    for g,(k,label,scale) in zip(ax.flat,choices,strict=True):
        dots(g,rows,k,label,scale)
        left,right=g.get_xlim()
        g.set_xlim(min(0,left),right+max(.03*right,.02))
    finish(f,'synchrony','下排固定源细胞每 50 毫秒内的脉冲数和目标时序，扣除箱内随机命中的期望。直接与间接始终使用原图分类，关闭电耦合后也保留这些标签。')


def corr():
    f,ax=sheet('GoC 近邻放电的亚毫秒结构',
        '每对单独标准化后取平均  ·  以原图是否存在直接电接触分层  ·  保留两组共同的几何位置和细胞编号',
        width=15.6,hspace=.39)
    for i,a in enumerate(ARMS):
        for j,(key,label) in enumerate([('direct','直接相连'),('indirect','间接相连')]):
            g=ax[j,i]
            g.axvline(0,color=LIGHT)
            g.axhline(0,color=LIGHT,lw=.8)
            if not j:
                g.set_title(TITLE[a])
            for v in VERSIONS:
                if v=='bsb' and a not in LONG:
                    continue
                with np.load(OUT/f'rest_{v}_{a}.npz') as d:
                    g.plot(d['observed_lag_ms'],d['observed_cc_'+key],color=COLOR[v])
            if not i:
                g.set_ylabel(label+'  平均 z 分数')
            if j:
                g.set_xlabel('时滞  (毫秒)')
            g.set(xlim=(-4,4),xticks=[-4,-2,0,2,4])
    lo=min(g.get_ylim()[0] for g in ax.flat)
    hi=max(g.get_ylim()[1] for g in ax.flat)
    for g in ax.flat:
        g.set_ylim(lo,hi)
    finish(f,'lags','按 0.5 毫秒计数，以 0.1 毫秒移动。只纳入可定义标准差的有向对。这里比较标准强度和阻断条件，论文图 4b 的增强电耦合条件另列。')


def psth_figure():
    f,ax=sheet('感觉刺激后的群体放电时程',
        '每 5 毫秒计数，按全部神经元与箱宽换算为 Hz  ·  浅色带表示主响应窗  ·  顶部短线为四根 MF 的五次共同输入',height=7.8,hspace=.42)
    for i,a in enumerate(ARMS):
        for j,(p,label) in enumerate([(GRC,'GrC'),(GOC,'GoC')]):
            g=ax[j,i]
            g.grid(axis='y',color=LIGHT,linewidth=.6)
            g.axvspan(0,40,color='#e8f2f3')
            for t in [0,4,8,14,20]:
                g.axvline(t,ymin=.946,ymax=1,color='#738399',lw=1.15)
            if not j:
                g.set_title(TITLE[a])
            for v in VERSIONS:
                if v=='bsb' and a=='no_gap':
                    if p==GRC:
                        continue
                    t,y=psth(archive(AUTH/'results_gap_knockout_go.npz')[GOC])
                else:
                    with np.load(OUT/f'burst_{v}_{a}.npz') as z:
                        t=z['psth_left_ms']
                        y=z[p+'_psth'].mean(0)
                g.stairs(y*200.,np.r_[t,t[-1]+5],baseline=None,lw=1.5,color=COLOR[v],
                         linestyle='--' if v=='bsb' and a!='control' else '-')
            if not i:
                g.set_ylabel(label+'  平均放电率  (Hz)')
            if j:
                g.set_xlabel('相对刺激起始  (毫秒)')
            g.set(xlim=(-45,145),xticks=[-40,0,40,80,120])
    for group in ax:
        peak=max(g.get_ylim()[1] for g in group)
        for g in group:
            g.set_ylim(0,peak*1.06)
    finish(f,'psth','实线为十次均值。虚线仅一份 BSB 示例。单关电耦合仅有图 4 的 GoC 记录可作旁证，缺少相应 GrC 序列。')


def paired():
    f,ax=sheet('同一次输入下的 GrC 招募变化',
        '每条细线连接同一输入种子在两个版本中的结果  ·  粗线与菱形表示十次均值  ·  深色横线为 BSB 公开记录',
        width=15.7,height=8,hspace=.53,top=.80)
    rows=table('trials.csv')
    effects=table('effects.csv')
    for i,a in enumerate(ARMS):
        for j,(key,label) in enumerate([('gr_active','活跃 GrC 数'),('gr_all_excess','扣除背景的 GrC 数')]):
            g=ax[j,i]
            if not j:
                g.set_title(TITLE[a],pad=11)
            g.grid(axis='y',color=LIGHT,lw=.6)
            vals={v:np.array([float(r[key]) for r in rows if r['version']==v and r['arm']==a]) for v in VERSIONS}
            for l,r in zip(vals['baseline'],vals['calibrated'],strict=True):
                g.plot([0,1],[l,r],color='#afbfca',lw=1,alpha=.87)
                g.scatter([0,1],[l,r],s=13,color=[COLOR[v] for v in ROOT],alpha=.64,edgecolors='none')
            g.plot([0,1],[vals[v].mean() for v in ROOT],color='#164e59',lw=2.2,marker='D',ms=6)
            if len(vals['bsb']):
                g.axhline(vals['bsb'].mean(),color=COLOR['bsb'],lw=1.45,ls='--' if i else '-')
            e,=[r for r in effects if r['arm_or_contrast']==a and r['measure']==key and r['comparison']=='version']
            g.set_xlabel('平均变化  {:+.0f}    [{:+.0f}, {:+.0f}]'.format(*[float(e[k]) for k in ('delta','lo95','hi95')]),fontsize=9)
            if not i:
                g.set_ylabel(label)
            g.set(xlim=(-.2,1.2),xticks=[0,1],xticklabels=['原始','校准'])
            g.yaxis.set_major_locator(MaxNLocator(5))
    finish(f,'recruitment','每列独立纵轴。上排为刺激后 40 毫秒内至少一次放电，下排再扣除刺激前 12 个等长窗口的均值。方括号为输入种子配对自举 95% 区间。BSB 虚线为单例。')


def dendrites():
    f,ax=sheet('受刺激树突数与颗粒细胞编码',
        '内区细胞按接受刺激的树突数分组  ·  零至四根的组内细胞数依次为 21,068、2,361、892、164 和 6',
        rows=3,width=15.7,height=9.8,top=.835,hspace=.34,bottom=.108)
    rows=table('dendrites.csv')
    for i,a in enumerate(ARMS):
        for j,(key,label,factor) in enumerate([('spikes','40 毫秒脉冲数',1),('p20','20 毫秒响应率  (%)',100),
                                                ('latency20_ms','条件首发时间  (毫秒)',1)]):
            g=ax[j,i]
            g.grid(axis='y',color=LIGHT,lw=.6)
            if not j:
                g.set_title(TITLE[a])
            for v in VERSIONS:
                pts=[(int(r['claws']),float(r[key])*factor) for r in rows if r['arm']==a and r['version']==v
                     and (j!=2 or r['claws']!='0') and r[key]]
                if pts:
                    g.plot(*zip(*pts),marker=MARK[v],ms=4.6,color=COLOR[v],
                           ls='--' if i and v=='bsb' else '-',lw=1.45)
            if not i:
                g.set_ylabel(label)
            if j==2:
                g.set_xlabel('受刺激树突数')
            g.set(xticks=[0,1,2,3,4],xlim=(-.24,4.24))
    for group in ax:
        peak=max(g.get_ylim()[1] for g in group)
        for g in group:
            g.set_ylim(-.03*peak,peak)
    finish(f,'encoding','时间只统计 20 毫秒内有响应且至少一根树突受刺激的细胞试次。零输入组的放电可能来自背景。虚线仅一份 BSB 阻断示例。')


if __name__=='__main__':
    check=read_results('validation.json')
    assert set(check['arms'])==set(ARMS)
    for make in (rhythm,synchrony,corr,psth_figure,paired,dendrites):
        make()
