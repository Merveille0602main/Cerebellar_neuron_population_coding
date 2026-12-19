"""Regenerate figures from extracted results, without access to Slurm."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from protocol import GRC,GOC,MF

HERE=Path(__file__).resolve().parent
FIG=HERE/'figures'
RESULT=HERE/'results'
BLUE='#2656AA'
TEAL='#008273'
SALMON='#C35631'
PLUM='#7552A2'
NAVY='#15283E'
MUTED='#506377'
GRID='#DDE6ED'
GREY='#8694A7'
BG='#F5F8FB'
font='Microsoft YaHei' if any(f.name=='Microsoft YaHei' for f in font_manager.fontManager.ttflist) else 'Noto Sans CJK SC'
plt.rcParams.update({'font.family':['DejaVu Sans',font],'font.size':10,'axes.labelsize':10,
                     'axes.labelcolor':MUTED,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.edgecolor':GRID,'axes.titlelocation':'left',
                     'xtick.color':MUTED,'ytick.color':MUTED,'text.color':NAVY,'axes.titlecolor':NAVY,
                     'legend.frameon':False,'xtick.major.size':0,'ytick.major.size':0,
                     'axes.unicode_minus':True,'lines.linewidth':2.1,'pdf.fonttype':42})


def load(folder,name):
    f=RESULT/folder/name
    v=json.loads(f.with_suffix('.json').read_text(encoding='utf8'))
    with np.load(f.with_suffix('.npz')) as z:
        return v,{k:z[k] for k in z}


def sheet(title,subtitle,eyebrow,height=8):
    fig=plt.figure(figsize=(12,height),facecolor='white')
    fig.text(.065,.953,eyebrow,fontsize=9,color=TEAL,fontweight='bold')
    fig.text(.065,.904,title,fontsize=19,fontweight='bold',fontfamily=font)
    fig.text(.065,.863,subtitle,fontsize=10.5,color=MUTED)
    return fig


def style(ax,title):
    ax.grid(axis='y',color=GRID,lw=.8)
    ax.set_axisbelow(True)
    ax.set_title(title,fontsize=12.5,fontweight='bold',pad=11)


def finish(fig,name,note):
    FIG.mkdir(exist_ok=True)
    fig.text(.065,.035,note,fontsize=9,color=MUTED)
    fig.savefig(FIG/(name+'.png'),dpi=170,facecolor='white')
    plt.close(fig)


def sync(folder):
    author=folder=='archive'
    k1='fig4_increased' if author else 'rest_control'
    k2='fig4_disabled' if author else 'rest_no_gap'
    a,x=load(folder,k1)
    b,y=load(folder,k2)
    label='增强电耦合' if author else '标准电耦合'
    caption=('作者数据，增强和关闭电耦合的两个独立存档，各取 2 秒。' if author else
             'full-v2 的同一组 MF 输入，标准电耦合与关闭电耦合各取 4 秒。')
    fig=sheet('GoC 毫秒级同步与电耦合',caption+'近邻的三维距离小于 100 µm，自身不计入。',
              '02    /    BSB  •  ARCHIVED SPIKES' if author else '02    /    FULL-V2  •  BRAINCELL',8.9)
    gs=fig.add_gridspec(2,2,left=.085,right=.955,bottom=.135,top=.772,wspace=.255,hspace=.56)
    ax=fig.add_subplot(gs[0,0])
    style(ax,'A    最大交叉相关与电距离')
    for d,key,c,t in [(x,'observed',BLUE,label),(y,'observed',SALMON,'关闭电耦合'),(x,'uniform',GREY,'随机时刻')]:
        ax.plot(d[key+'_dist_grid'],d[key+'_znear_trend'],color=c,label=t)
    ax.set_xlabel('电距离   ·   路径上接触数倒数之和')
    ax.set_ylabel('中心窗口最大 z 分数')
    ax.legend(fontsize=8.7,loc='best')
    ax=fig.add_subplot(gs[0,1])
    style(ax,'B    交叉相关曲线')
    for d,s,c,t in [(x,'direct',BLUE,'直接耦合'),(x,'indirect',PLUM,'间接耦合'),(y,'all_near',SALMON,'关闭电耦合')]:
        ax.plot(d['observed_lag_ms'],d['observed_cc_'+s],color=c,label=t)
    ax.axvline(0,c=GREY,lw=.85,ls='--')
    ax.set_xlim(-5,5)
    ax.set_ylabel('平均 z 分数')
    ax.set_xlabel('时差  (ms)')
    ax.legend(fontsize=8.3,ncol=3,loc='lower center',bbox_to_anchor=(.5,-.02))
    ax=fig.add_subplot(gs[1,0])
    style(ax,'C    近邻放电重合比例，按源脉冲数加权')
    for d,key,c,t in [(x,'observed',BLUE,label),(y,'observed',SALMON,'关闭电耦合'),(x,'uniform',GREY,'随机时刻')]:
        h=d[key+'_weighted']*100
        ax.plot(d[key+'_windows'],h,'o-',ms=3.3,color=c,label=t)
        ax.text(5.10,h[-1],f'{h[-1]:.1f}%',ha='left',va='center',fontsize=9,color=c)
    ax.set_xlabel('对称时间窗的半宽  (ms)')
    ax.set_xlim(-.1,6.15)
    ax.set_xticks(range(6))
    ax.set_ylabel('重合比例  (%)')
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8.7,loc='upper left')
    ax=fig.add_subplot(gs[1,1])
    style(ax,'D    水平面上的重合概率密度')
    ax.grid(False)
    scale=a['observed']['all_pairs_mean_fraction']
    if scale is not None and np.isfinite(x['observed_density']).all():
        img=ax.contourf(x['observed_kde_x'],x['observed_kde_z'],x['observed_density']*scale*1.e6,levels=12,cmap='viridis')
        cb=fig.colorbar(img,ax=ax,pad=.02,shrink=.92)
        cb.set_label('密度  (每平方毫米)')
        cb.outline.set_visible(False)
    else:
        ax.text(.5,.5,'有效重合不足',ha='center',transform=ax.transAxes)
    ax.set_aspect('equal',adjustable='box')
    ax.set_xlabel('横向位移  (µm)')
    ax.set_ylabel('纵向位移  (µm)')
    finish(fig,'sync_'+folder,'按真实 ID 配对。C 图中一个源脉冲对每个邻居最多计一次。D 图按所有异细胞对估计，积分按各对重合比例的均值归一化。')


def clamp():
    n=json.loads((HERE/'neuron_clamp.json').read_text())['clamp']['0.025']
    b=json.loads((HERE/'braincell_clamp.json').read_text())['0.025']
    names=['GrC  AMPA','GrC  NMDA','GoC  NMDA','GoC → GrC  GABA','GoC → GoC  3.2 nS','GoC → GoC  0.919 nS']
    new=['gl_gr_ampa','gl_gr_nmda','go_nmda','go_gr_gaba','go_go_explicit','go_go_default_g']
    old=['old_gr_ampa','old_gr_nmda','old_go_nmda','go_gr_gaba','full_v2_go_go','full_v2_go_go']
    fig=sheet('单突触电压钳核对','使用首脉冲后 100 ms 的电荷绝对值。兴奋性电流钳在 −70 mV，抑制性电流钳在 −40 mV。','00    /    MECHANISMS  •  SINGLE CONTACT',7)
    ax=fig.add_axes([.215,.21,.716,.52])
    yy=np.arange(len(new))[::-1]
    q=np.array([abs(b[k]['single']['charge_fC']) for k in old])
    z=np.array([abs(n[k]['single']['charge_fC']) for k in new])
    for j,l,r in zip(yy,q,z):
        ax.hlines(j,min(l,r),max(l,r),lw=2.3,color='#B4C2D3')
        ax.text(max(l,r)*1.1,j,f'{r/l:.2f} 倍',va='center',fontsize=9.5)
    ax.scatter(q,yy,marker='o',s=61,c=BLUE,label='full-v2  ·  BrainCell',zorder=5)
    ax.scatter(z,yy,marker='D',s=44,edgecolors=SALMON,facecolors='white',linewidths=1.8,
               label='历史参数候选  ·  NEURON',zorder=6)
    ax.set_yticks(yy,names)
    ax.tick_params(axis='y',pad=10)
    ax.set_xscale('log')
    ax.set_xlim(7.,550.)
    ax.set_xticks([10,20,50,100,200,400],['10','20','50','100','200','400'])
    ax.minorticks_off()
    ax.set_ylim(-.55,5.55)
    ax.grid(axis='x',color=GRID,lw=.8)
    ax.set_xlabel('电荷绝对值  (fC，对数轴)')
    ax.legend(loc='lower left',bbox_to_anchor=(.0,1.01),ncol=2)
    finish(fig,'clamp','GoC 互抑的两个候选值来自底层受体参数名的差异。两行共用同一个 full-v2 参考值。温度 32 ℃，时间步 0.025 ms。')


def rest(folder):
    author=folder=='archive'
    a,x=load(folder,'rest_control')
    b,y=load(folder,'rest_no_gap')
    label='BSB 作者的原始脉冲' if author else 'full-v2 的独立仿真'
    fig=sheet('静息放电和颗粒层振荡',label+'。每根 MF 的背景输入为独立的 4 Hz 泊松过程。所有群体都包含静默单位。',
              '01    /    BSB  •  ARCHIVED SPIKES' if author else '01    /    FULL-V2  •  BRAINCELL',9.25)
    gs=fig.add_gridspec(2,6,left=.074,right=.964,bottom=.14,top=.772,wspace=1.02,hspace=.61,
                        height_ratios=(.85,1.12))
    for i,(pop,name,ref) in enumerate([(MF,'MF',(4.2,2.6)),(GRC,'GrC',(.81,1.3)),(GOC,'GoC',(19,15))]):
        ax=fig.add_subplot(gs[0,i*2:i*2+2])
        style(ax,'ABC'[i]+'    '+name+' 放电率  (Hz)')
        v=np.array([ref,*[(s[pop]['mean'],s[pop]['SD']) for s in (a['initial500'],a['rate'],b['rate'])]])
        colors=[GREY,TEAL,BLUE,SALMON]
        ymax=(v[:,0]+v[:,1]).max()
        for t,(m,sd) in enumerate(v):
            ax.plot([t,t],[m-sd,m+sd],color=colors[t],lw=1.75)
            ax.scatter(t,m,s=48,color=colors[t],edgecolors='white',zorder=3)
            ax.text(t,m+sd+ymax*.044,f'{m:.2f}',ha='center',va='bottom',color=colors[t],fontsize=9.7)
        ax.axhline(0,color=GREY,ls=':',lw=.8)
        ax.set_xlim(-.53,3.53)
        ax.set_ylim(min(-.06*ymax,(v[:,0]-v[:,1]).min()-.06*ymax),1.25*ymax)
        ax.set_xticks(np.arange(4),['论文','前半秒','全 4 秒','无电耦合\n4 秒'],fontsize=8.2)
    for j,(pop,name) in enumerate([(GRC,'GrC'),(GOC,'GoC')]):
        ax=fig.add_subplot(gs[1,3*j:3*j+3])
        style(ax,'DE'[j]+'    '+name+' 群体频谱')
        ax.axvspan(5,10,color='#DFF3EB',alpha=.8,lw=0)
        ax.axvline(9.7,color=TEAL,ls='--',lw=1.1,label='论文 9.7 Hz')
        for d,rep,color,text in [(x,a,BLUE,'标准'),(y,b,SALMON,'无电耦合')]:
            f=d[pop+'_author_Hz']
            p=d[pop+'_author_smooth']
            peak=rep['oscillations'][pop]['author_smooth_max_3_30']
            if peak is not None:
                ax.plot(f,p,color=color,label=f"{text} {peak['Hz']:.2f} Hz")
                ax.scatter(peak['Hz'],peak['power'],s=36,color=color,edgecolor='white',zorder=3)
                theta=rep['oscillations'][pop]['author_smooth_theta_local']
                if text=='标准' and theta is not None:
                    ax.scatter(theta['Hz'],theta['power'],s=48,marker='D',color=TEAL,edgecolor='white',zorder=4)
                    ax.annotate(f"{theta['Hz']:.2f} Hz",(theta['Hz'],theta['power']),
                                xytext=(-6,9),textcoords='offset points',ha='right',fontsize=8.8,color=TEAL)
            else:
                ax.plot([],[],color=color,label=text+' 缺少有效峰')
        ax.set_xlim(3,30)
        ax.set_xticks([3,5,10,15,20,25,30])
        use=[d[pop+'_author_smooth'][(d[pop+'_author_Hz']>=3)&(d[pop+'_author_Hz']<=30)] for d in (x,y)]
        full=np.concatenate(use)
        if len(full) and full.max()>0:
            ax.set_ylim(min(0,full.min())-.03*full.max(),1.36*full.max())
        ax.set_ylabel('平滑谱功率  (相对单位)')
        ax.set_xlabel('频率  (Hz)')
        ax.legend(fontsize=8.2,ncol=2,loc='upper right',frameon=True,edgecolor='none',framealpha=.94)
    finish(fig,'rest_'+folder,'上图为均值和细胞间标准差。下图使用作者的方法，圆点为 3 至 30 Hz 内最大值，菱形为标准组在 5 至 10 Hz 内最强的局部峰。')


def windows(folder='archive'):
    study='BSB 作者标准组' if folder=='archive' else 'full-v2 标准组'
    data,grid=load(folder,'rest_windows_control')
    if data['interim'] or data['time_ms']!=[4000,8000]:raise ValueError('Need full 4 s')
    fig=sheet('同一细胞的放电率能否跨时间窗保持稳定',study+'，按真实细胞编号配对。上排为各半秒内的群体统计，下排比较每个细胞在前后两秒的放电率。',
              '01B    /    REST   •   '+('BSB' if folder=='archive' else 'FULL-V2'),9.)
    gs=fig.add_gridspec(2,3,left=.074,right=.962,bottom=.145,top=.772,wspace=.33,hspace=.60,
                        height_ratios=(.75,1.1))
    for i,(key,label) in enumerate([(MF,'MF'),(GRC,'GrC'),(GOC,'GoC')]):
        ax=fig.add_subplot(gs[0,i])
        r=data['by_population'][key]
        style(ax,'ABC'[i]+'    '+label+'    '+format(r['whole']['n'],',')+' 个单位')
        t=np.arange(.25,4.,.5)
        for name,color,lab in [('mean',BLUE,'均值'),('SD',SALMON,'跨细胞标准差')]:
            ax.plot(t,[b[name] for b in r['window']],color=color,marker='o',ms=4.,label=lab)
        ax.set(xlim=(0,4),xticks=[0,1,2,3,4],xlabel='背景起点后时间  (s)',ylabel='Hz')
        ax.set_ylim(0,ax.get_ylim()[1]*1.20)
        if not i:ax.legend(ncol=2,loc='upper left',bbox_to_anchor=(.0,1.06),fontsize=9,handlelength=1.3)
        ax=fig.add_subplot(gs[1,i])
        x=grid[key][:,:4].sum(1)/2.
        y=grid[key][:,4:].sum(1)/2.
        values,weights=np.unique(np.stack([x,y],axis=-1),axis=0,return_counts=True)
        c=r['first_second_half_correlation']
        style(ax,'DEF'[i]+'    '+label+'    相关系数 '+('无定义' if c is None else f'{c:.3f}'))
        lim=max(float(values.max()),1.)*1.07
        ax.plot([0,lim],[0,lim],color=GREY,lw=1.05,ls='--')
        ax.scatter(*values.T,s=16+22*np.log(weights),color=TEAL,alpha=.76,
                   linewidth=.5,edgecolor='white',zorder=3)
        ax.set(xlim=(-lim*.055,lim),ylim=(-lim*.055,lim),xlabel='前两秒  (Hz)',ylabel='后两秒  (Hz)')
        ax.grid(axis='x',color=GRID,lw=.8)
        for axis in [ax.xaxis,ax.yaxis]:axis.set_major_locator(MaxNLocator(nbins=5))
    finish(fig,'windows_'+folder,'下排虚线表示前后相等，重合点的面积随该位置的细胞数按对数增加。每个群体的分母包括静默单位。')


def quiet_start():
    q,raw=load('mechanism','quiet_control')
    fig=sheet('首次外源输入前，GoC 已经提前放电',
              '相同细胞 ID 与初始时刻。胞体电压按 1 毫秒抽样，放电时刻取自 0.025 毫秒分辨率的阈值事件。',
              '00    /    BSB  &  FULL-V2  •  UNSTIMULATED START',8.9)
    g=fig.add_gridspec(2,2,left=.08,right=.962,top=.764,bottom=.142,wspace=.27,hspace=.65)
    ts=np.arange(1,201)
    for i,(key,title,upto) in enumerate([('go','GoC 平均胞体电压',47),('gr','GrC 平均胞体电压',200)]):
        ax=fig.add_subplot(g[0,i])
        style(ax,'AB'[i]+'    '+title+'  (mV)')
        for src,c,text in [('archive',BLUE,'BSB 记录'),('model',SALMON,'full-v2')]:
            x=raw[key+'_'+src][:upto].astype(float)
            ax.plot(ts[:upto],x.mean(1),color=c,label=text)
            ax.fill_between(ts[:upto],*np.quantile(x,[.1,.9],axis=1),color=c,alpha=.16,lw=0)
        ax.set_xlim(0,upto)
        ax.set_xlabel('自仿真开始  (ms)')
        ax.legend(loc='upper left' if i==0 else 'center right',fontsize=8.7)
        if i==1:ax.ticklabel_format(axis='y',useOffset=False)
    ax=fig.add_subplot(g[1,0])
    style(ax,'C    每个 GoC 的首次放电')
    a=raw['go_archive_first']
    b=raw['go_model_first']
    order=np.argsort(a)
    for x,y,j in zip(a[order],b[order],range(1,len(a)+1)):
        ax.plot([j,j],[x,y],color=GRID,lw=.85,zorder=0)
    for y,c in [(a,BLUE),(b,SALMON)]:
        ax.scatter(np.arange(1,len(y)+1),y[order],s=10,color=c,lw=0)
        ax.text(2,y.min()-.75,f'平均 {y.mean():.2f} ms',fontsize=9,color=c)
    ax.set_ylim(min(b.min(),a.min())-1.4,max(b.max(),a.max())+.5)
    ax.set_xlabel('按 BSB 首发时刻排序的 GoC')
    ax.set_ylabel('首发时刻  (ms)')
    ax=fig.add_subplot(g[1,1])
    style(ax,'D    逐个胞体的平均绝对电压差  (mV)')
    labels=['0–10','10–25','25–50','50–100','100–200']
    for j,(p,name,c) in enumerate([(GOC,'GoC',PLUM),(GRC,'GrC',TEAL)]):
        vals=[w['mae_mV'] for w in q[p]['trace_windows'].values()]
        ax.bar(np.arange(5)+(j-.5)*.35,vals,width=.32,color=c,label=name)
    ax.set_xticks(np.arange(5),labels,fontsize=8.8)
    ax.set_xlabel('观察区间  (ms)')
    ax.legend(fontsize=9)
    finish(fig,'quiet_start','上排色带覆盖细胞间第 10 至 90 百分位。包括 70 个 GoC 和 15 个有连续记录的 GrC。该段用于检验启动过程，未计入静息放电率。')


def sensory(folder):
    author=folder=='archive'
    a,x=load(folder,'burst_control')
    n=a['repeats']
    label='BSB 作者公开的标准组' if author else 'full-v2 配对仿真'
    compare=(RESULT/folder/'burst_no_grc_gaba.json').is_file() and not author
    groups=[(a,x,BLUE,'标准')]
    if compare:
        b,y=load(folder,'burst_no_grc_gaba')
        groups.append((b,y,SALMON,'关闭 GoC 至 GrC'))
    fig=sheet('感觉刺激后的群体放电与颗粒细胞招募',
              label+f'，{n} 次输入。四根 MF 同步发出五个脉冲。阴影表示 20 毫秒刺激期，上排每箱 5 毫秒。',
              '03    /    BSB  •  ARCHIVED SPIKES' if author else '03    /    FULL-V2  •  BRAINCELL',9.4)
    gs=fig.add_gridspec(2,3,left=.072,right=.966,bottom=.15,top=.764,wspace=.32,hspace=.65,
                        height_ratios=(1.,1.03))
    for i,(pop,title) in enumerate([(MF,'MF'),(GRC,'GrC'),(GOC,'GoC')]):
        ax=fig.add_subplot(gs[0,i])
        style(ax,'ABC'[i]+'    '+title+' 平均放电率  (Hz)')
        ax.axvspan(0,20,color='#DFF3EB',lw=0)
        for v,data,color,tag in groups[:1] if i==0 else groups:
            t=data['psth_left_ms']
            y=data[pop+'_psth']*200.
            mean=y.mean(0)
            sd=y.std(0)
            col=TEAL if i==0 else color
            ax.step(t,mean,where='post',color=col,lw=1.8,label=tag)
            ax.fill_between(t,np.maximum(mean-sd,0.),mean+sd,step='post',color=col,alpha=.13,lw=0)
        ax.set_xlim(-42,126)
        ax.set_xticks([-40,0,40,80,120])
        ax.set_xlabel('相对刺激开始  (ms)')
        ax.set_ylim(bottom=0)
        if i==2 and compare:ax.legend(fontsize=8.2)
    for i,(metric,title) in enumerate([('spikes','40 毫秒内放电数'),('latency_ms_20','首发潜伏期  (ms)')]):
        ax=fig.add_subplot(gs[1,i])
        style(ax,'DE'[i]+'    '+title)
        for j,(v,data,color,tag) in enumerate(groups):
            rows=[v['grc_by_active_dendrites'][str(k)][metric] for k in range(5)]
            m=np.array([r['mean'] for r in rows],float)
            sd=np.array([r['SD'] for r in rows],float)
            ax.errorbar(np.arange(5)+(j-.5)*.14*compare,m,yerr=sd,marker='o',lw=1.5,
                        markersize=6,mec='white',color=color,label=tag,capsize=3)
        ax.set_xlim(-.42,4.42)
        ax.set_xticks(range(5))
        ax.set_xlabel('受刺激输入覆盖的树突数')
        ax.axhline(0,color=GREY,ls=':',lw=.9)
    ax=fig.add_subplot(gs[1,2])
    style(ax,'F    活跃 GrC 数量')
    for j,(v,data,color,tag) in enumerate(groups):
        values=v['activated_grc_40ms']
        trials=np.asarray(values['per_trial'])
        off=(np.linspace(-1,1,len(trials))*.095 if len(trials)>1 else 0.)
        ax.scatter(j+off,trials,color=color,s=26,alpha=.58,edgecolor='white',lw=.6)
        ax.plot([j-.16,j+.16],[values['mean']]*2,color=color,lw=2.)
        ax.errorbar(j+.27,[3390,8348][j],yerr=[431,1724][j],color=GREY,marker='D',
                    markersize=5,lw=1.4,capsize=3)
    ax.set_xticks([k+.11 for k in range(len(groups))],[g[-1] for g in groups],fontsize=9)
    ax.set_xlim(-.33,len(groups)-.46)
    ax.yaxis.set_major_locator(MaxNLocator(5,integer=True))
    ax.set_xlabel('灰色菱形为论文均值和标准差')
    fig.text(.065,.071,'A 至 C 的色带为试次间标准差。D、E 为同组细胞与试次的均值和标准差，首发潜伏期仅含前 20 毫秒内发放的观测。',
             fontsize=9,color=MUTED)
    finish(fig,'sensory_'+folder,'D、E 按作者标准去除边缘细胞，四根树突均受刺激的组仅有 6 个细胞。F 每个圆点为一次试验，计入全部细胞，横线为试次均值。')


def whole_pair():
    meta,values=load('mechanism','golgi_pair')
    fig=sheet('一次 GoC 互抑输入如何影响胞体放电',
              '真实接触位置，孤立突触后细胞。所有选中接触同步收到一次事件，图中时间相对到达时刻。',
              '00    /    MECHANISMS  •  GOLGI PAIRS',8.5)
    gs=fig.add_gridspec(2,2,left=.089,right=.96,bottom=.146,top=.767,wspace=.27,hspace=.57)
    t=values['time_ms']-meta['events_ms'][0]
    ids=values['names'].tolist()
    variants=[('control/quiet/empty','无输入',GREY),('GoCGABAAlpha1/q50/single','full-v2',BLUE),
              ('DBBS2GoCGABA/q50/single','候选 3.2 nS',SALMON),
              ('DBBS2GoCGABADefault/q50/single','候选 0.919 nS',TEAL)]
    ax=fig.add_subplot(gs[0,0])
    style(ax,'A    同一细胞对的总电导')
    for tag,name,color in variants[1:]:
        ax.plot(t,values['sum_nS'][:,ids.index(tag)],color=color,label=name)
    ax.set_xlim(-1,45)
    ax.set_ylim(bottom=0)
    ax.set_ylabel('所有接触的电导之和  (nS)')
    ax.set_xlabel('时间  (ms)')
    ax.legend(loc='upper right',fontsize=8.6)
    ax=fig.add_subplot(gs[0,1])
    style(ax,'B    同一细胞对的胞体电压')
    for tag,name,color in variants:
        ax.plot(t,values['soma_mV'][:,ids.index(tag)],color=color,label=name,lw=1.6)
    ax.set_xlim(-2,70)
    ax.set_ylabel('电压  (mV)')
    ax.set_xlabel('时间  (ms)')
    ax.legend(loc='upper center',bbox_to_anchor=(.425,.98),ncol=1,fontsize=8.1,frameon=True,edgecolor='none',framealpha=.93)
    ax=fig.add_subplot(gs[1,0])
    style(ax,'C    full-v2 三对连接的早期电压差')
    for key,color in [('q5',TEAL),('q50',BLUE),('q95',SALMON)]:
        tag='GoCGABAAlpha1/'+key+'/single'
        cfg=meta['targets'][key]
        label=f"{cfg['contacts']} 个接触，{cfg['post_branches']} 支树突"
        ax.plot(t,values['soma_mV'][:,ids.index(tag)]-values['soma_mV'][:,0],color=color,label=label)
    ax.set_xlim(-.15,10)
    ax.set_ylim(-1.9,.12)
    ax.set_xlabel('时间  (ms)')
    ax.set_ylabel('相对无输入的电压差  (mV)')
    ax.legend(fontsize=8.3,loc='upper right',frameon=True,edgecolor='none')
    ax=fig.add_subplot(gs[1,1])
    style(ax,'D    下一次胞体放电')
    cols=[*variants,('GoCGABAAlpha1/branches/single','每支留一处',PLUM)]
    for i,(tag,name,color) in enumerate(cols):
        delay=meta['conditions'][tag]['first_after_ms']
        val=delay if delay is not None else 70
        ax.hlines(i,0,val,color=color,lw=2.)
        ax.scatter(val,i,color=color,s=42,marker='o' if delay is not None else '>',zorder=3)
        ax.text(val+1.5,i,f'{val:.2f}' if delay is not None else '窗内未发',color=color,fontsize=8.5,va='center')
    ax.set_yticks(range(len(cols)),[c[1] for c in cols],fontsize=8.3)
    ax.set_ylim(len(cols)-.48,-.5)
    ax.set_xlim(0,88)
    ax.set_xticks([0,10,20,30,40,50,60,70])
    ax.set_xlabel('首次放电相对到达时刻  (ms)')
    finish(fig,'golgi_pair','A、B、D 使用 GoC 0 至 49 的 160 个接触。D 最后一行在原 31 支树突各保留一个接触。三对连接的树突位置也有差异。')


def solo():
    folder='mechanism/solo'
    setup=[('off','full-v2',SALMON),('on_ais','增加 Kv3.4',PLUM),
           ('on_nav','修正 Nav1.6',BLUE),('on_ais_nav','两项同时',TEAL)]
    cases=[(*load(folder,'solo_1_'+key),label,color) for key,label,color in setup]
    _,nrn=load(folder,'nrn_original802')
    _,gr=load(folder,'solo_1_on')
    fig=sheet('静息初值与通道分布影响首次放电','使用作者关闭电耦合组的相同初值。此时尚无 MF 输入。各候选均使用 0.025 毫秒步长。','BSB    /    单细胞复核       01',8.3)
    axes=fig.subplots(2,2)
    fig.subplots_adjust(left=.088,right=.956,top=.78,bottom=.135,wspace=.28,hspace=.54)
    a,b,c,d=axes.flat
    style(a,'A    GoC 首次放电前的轨迹')
    a.plot(np.arange(1162)*.025,nrn['reference_mV'][:1162],color=NAVY,lw=3.9,label='作者')
    for r,y,label,color in cases:
        n=round(r[GOC]['first_solo_ms']/.025)
        a.plot(np.arange(1,n+1)*.025,y[GOC+'_V'][:n],color=color,label=label,lw=1.7)
    a.set(xlim=(0,30),ylim=(-66,-58),xlabel='时间  (ms)',ylabel='胞体电位  (mV)')
    a.legend(loc='upper left',fontsize=8.3,ncol=2,columnspacing=1)
    style(b,'B    GoC 的首次放电时刻')
    b.axvline(29.025,lw=1.3,ls='--',color=NAVY)
    for i,(r,y,label,color) in enumerate(cases):
        t=r[GOC]['first_solo_ms']
        b.hlines(i,21,t,lw=2,color=GRID)
        b.scatter(t,i,s=65,c=color,zorder=3)
        b.text(t+.22,i,f'{t:.3f}',va='center',fontsize=9.2,color=color,fontweight='bold')
    b.set_yticks(np.arange(4),[x[2] for x in cases],fontsize=9)
    b.set(xlim=(21,31.4),ylim=(3.45,-.5),xlabel='时间  (ms)')
    b.text(29.24,.06,'作者',color=NAVY,fontsize=9)
    style(c,'C    与作者 GoC 轨迹的差值')
    for r,y,label,color in cases:
        t=np.arange(1,21)
        err=y[GOC+'_V'][39:800:40]-y[GOC+'_observed_ms'][:20]
        c.plot(t,err,color=color,label=label,lw=2)
    c.set(xlim=(0,20.5),xlabel='时间  (ms)',ylabel='模型减作者  (mV)')
    c.legend(fontsize=8.3,ncol=2,columnspacing=1,loc='upper left')
    style(d,'D    GrC 的树突持续抑制')
    d.plot(t,cases[0][1][GRC+'_observed_ms'][:20],color=NAVY,lw=4,label='作者')
    d.plot(t,cases[0][1][GRC+'_V'][39:800:40],color=SALMON,label='full-v2')
    d.plot(t,gr[GRC+'_V'][39:800:40],color=TEAL,lw=1.9,label='加持续抑制')
    d.set(xlim=(0,20.5),ylim=(-65.24,-63.33),xlabel='时间  (ms)',ylabel='胞体电位  (mV)')
    d.legend(fontsize=8.5,loc='upper left')
    finish(fig,'solo','A 放大阈下电位。B 虚线为作者首次跨阈时间。C、D 每毫秒采样。此处为孤立神经元的启动检验，未包含复发性突触传递。')


def volley():
    path=RESULT/'mechanism/solo/volley_axon.json'
    tag=path.stem if path.exists() else 'volley_axon_pilot'
    r,t=load('mechanism/solo',tag)
    n=len(r['ids'])
    ver=(n==70)
    if ver:assert r['ids']==list(range(70))
    cond=[('center_native','中点 · 918.807',TEAL),('arc_native','弧长 · 918.807',BLUE),
          ('center_explicit','中点 · 3200',PLUM),('arc_explicit','弧长 · 3200',SALMON)]
    fig=sheet('GoC 互抑的电导与突触位置','关闭电耦合。用同一轮轴突放电重放四种条件。误差窗为 30 至 90 毫秒，电导单位为 pS。',
              'BSB    /    首轮化学互抑       '+('70 个细胞' if ver else '6 个先导细胞'),8.7)
    a,b,c,d=fig.subplots(2,2).flat
    fig.subplots_adjust(left=.09,right=.96,top=.778,bottom=.134,wspace=.39,hspace=.58)
    style(a,'A    GoC 0 的胞体电位')
    tt=np.arange(3601)*.025
    a.plot(tt,t['reference'][0],color=NAVY,lw=4.5,label='作者')
    for k,l,col in cond[:3]:
        a.plot(tt,t[k][0],color=col,lw=1.8,label=l)
    a.set(xlim=(32,90),xlabel='时间  (ms)',ylabel='胞体电位  (mV)')
    yy=np.array([t[k][0,1280:] for k,l,col in cond])
    a.set_ylim(yy.min()-.12,yy.max()+.55)
    a.legend(fontsize=8,loc='upper right',ncol=2,columnspacing=.9)
    style(b,'B    每个细胞的平均绝对误差')
    for j,(k,l,col) in enumerate(cond):
        y=np.array([v['mae_30_90_mV'] for v in r['conditions'][k]])
        off=np.linspace(-.17,.17,len(y))
        b.scatter(y,j+off,s=14,color=col,alpha=.55,edgecolors='none')
        b.scatter(np.mean(y),j,marker='D',s=52,c=col,edgecolors='white',linewidths=.75,zorder=4)
    b.set_yticks(range(4),[l for _,l,_ in cond],fontsize=8.6)
    b.set(xscale='log',xlabel='平均绝对误差  (mV，对数坐标)',ylim=(3.5,-.5))
    b.grid(False)
    b.grid(axis='x',color=GRID,lw=.8)
    style(c,'C    全部受测 GoC 的电压误差随时间变化')
    for k,l,col in cond[::-1]:
        z=abs(t[k]-t['reference']).mean(0)
        c.semilogy(tt,np.maximum(z,1.e-9),color=col,lw=1.85,label=l)
    c.set(xlim=(30,90),ylim=(1.e-6,5.),xlabel='时间  (ms)',ylabel='平均绝对误差  (mV)')
    c.legend(fontsize=8,ncol=2,loc='lower right',columnspacing=.8)
    style(d,'D    其余 64 个细胞的核对' if ver else 'D    6 个先导细胞')
    use='other' if ver else 'all'
    d.axis('off')
    for x,title in zip([.0,.53,.79],['位置与电导','MAE  (mV)','RMSE  (mV)']):
        d.text(x,.86,title,transform=d.transAxes,color=MUTED,fontsize=9)
    for j,(k,l,col) in enumerate(cond):
        z=r['scores'][k][use]
        y=.68-.185*j
        d.axhline(y+.121,color=GRID,lw=.9)
        for x,s in zip([.0,.53,.79],[l,format(z['mae_mV'],'.6f'),format(z['rmse_mV'],'.6f')]):
            d.text(x,y,s,transform=d.transAxes,va='center',color=col,fontsize=10.2,fontweight='bold')
    d.set_ylim(0,1)
    finish(fig,'volley' if ver else 'volley_pilot','B 菱形为均值。D 的统计基于全部受测时间点。各细胞共享同一份重建网络，不能把它们当作不同动物的独立重复。')


def gap_effective():
    folder='mechanism/solo'
    r,x=load(folder,'coupled_scale')
    _,init=load(folder,'gap_initial')
    _,obs=load('archive','gap_first')
    with np.load(RESULT/'archive/gap_first_voltage.npz') as data:
        v=np.stack([data['results_gapx2.5_go_'+str(i)] for i in [0,14,28,42,56,69]])
    a,b,c,d=(fig:=sheet('图 4 的电耦合条件可以从启动记录检验','固定 70 个 GoC 和 1,041 个电接触。独立 NEURON 复算，初始 35 毫秒无外部脉冲。',
                    'BSB    /    电耦合与初值       02',8.65)).subplots(2,2).flat
    fig.subplots_adjust(left=.094,right=.955,top=.775,bottom=.132,wspace=.32,hspace=.54)
    t=np.arange(1401)*.025
    style(a,'A    两份关闭电耦合的存档')
    for y,col,label in [('oscillation_disabled',TEAL,'图 3 关闭组'),('fig4_disabled',PLUM,'图 4 关闭组')]:
        a.plot(t,init[y],color=col,label=label)
    a.set(xlim=(20,32),ylim=(-83,50),ylabel='胞体电位  (mV)',xlabel='时间  (ms)')
    a.legend(loc='upper left',fontsize=9)
    style(b,'B    两种钠通道初值的前 20 毫秒误差')
    ys=np.arange(2)
    for offset,col,label,key in [(-.17,TEAL,'图 3 关闭组','oscillation_disabled'),(.17,PLUM,'图 4 关闭组','fig4_disabled')]:
        err=[np.mean(abs(init[m][1:801]-init[key][1:801])) for m in ['nav_original','nav_steady']]
        b.scatter(err,ys+offset,s=74,c=col,label=label,zorder=3)
    b.set_yticks(ys,['历史 MOD','稳态初始化'],fontsize=9)
    b.set(xscale='log',xlim=(2.e-10,2.),ylim=(1.5,-.97),xlabel='平均绝对误差  (mV，对数坐标)')
    b.legend(loc='upper left',fontsize=8.5,ncol=2)
    b.grid(False)
    b.grid(axis='x',color=GRID,lw=.8)
    style(c,'C    增强组的逐细胞首次放电')
    std=obs['oscillations_4Hz']*.025
    enhanced=obs['results_gapx2.5_go']*.025
    computed=np.array(r['model_first_ticks'])*.025
    order=np.argsort(enhanced)
    c.scatter(range(70),std[order],s=17,c=GREY,label='标准记录')
    c.scatter(range(70),enhanced[order],s=30,facecolors='none',edgecolors=TEAL,label='增强记录')
    c.scatter(range(70),computed[order],s=9,marker='x',linewidths=.9,c=NAVY,label='每处 2.5 nS')
    c.set(xlim=(-2,72),xlabel='按增强组首发时间排序的 GoC',ylabel='首发时间  (ms)',ylim=(28.44,30.02))
    c.legend(fontsize=8.4,loc='upper left')
    style(d,'D    六个预选 GoC 的连续电压')
    for i,col in zip([0,1,2,3,4,5],[TEAL,BLUE,SALMON,PLUM,GREY,'#B89015']):
        j=[0,14,28,42,56,69][i]
        d.plot(t,v[i],color=col,lw=1.5,label=str(j))
        d.plot(t[::9],x['model'][j,::9],lw=0,marker='o',markersize=2.4,color=col)
    d.set(xlim=(27.9,30.95),ylim=(-80,63),xlabel='时间  (ms)',ylabel='胞体电位  (mV)')
    d.legend(ncol=6,columnspacing=1,loc='upper center',fontsize=8,handlelength=1.3)
    finish(fig,'gap_effective','C 中 70 个首发时间逐一吻合。D 的实线为作者记录，点为独立模拟。按原图增加电导足以解释初段轨迹，无法据此识别实际接触数。')


def pacing():
    folder='mechanism/solo'
    arms=[('baseline','原 full-v2',SALMON),('corrected','修正初值与 Kv3.4',TEAL),('neuron','NEURON',BLUE)]
    runs={k:load(folder,'pacemaker_'+k)[0] for k,l,col in arms}
    ref=np.array(runs['neuron']['author']['times_ms'])
    fig=sheet('GoC 自发起搏的频率适应与时间漂移','历史感觉阻断示例中，70 个 GoC 在 5.2 秒内产生完全相同的 51 个脉冲。以下按一条参考脉冲列比较。',
              'BSB    /    单细胞时间序列       03',8.45)
    gs=fig.add_gridspec(2,2,left=.096,right=.951,top=.785,bottom=.134,hspace=.55,wspace=.28,height_ratios=[.83,1.25])
    a,b,c=[fig.add_subplot(x) for x in [gs[0,:],gs[1,0],gs[1,1]]]
    style(a,'A    首次外源输入前的逐次放电')
    sets=[('作者',ref,NAVY)]+[(label,np.array(runs[k]['model']['times_ms']),col) for k,label,col in arms]
    for i,(label,series,col) in enumerate(sets):
        a.vlines(series/1000.,i-.265,i+.265,color=col,lw=1.55)
    a.set_yticks(range(4),[x[0] for x in sets],fontsize=8.6)
    a.set(xlim=(0,5.2),ylim=(3.5,-.5),xlabel='时间  (s)')
    a.grid(False)
    style(b,'B    放电间隔随时间拉长')
    for i,(label,series,col) in enumerate(sets):
        b.plot(series[1:]/1000.,np.diff(series),color=col,lw=3.8 if i==0 else 1.5,
               label=label,ls='--' if i==3 else '-')
    b.set(xlim=(0,5.25),xlabel='距初始化的时间  (s)',ylabel='相邻脉冲间隔  (ms)')
    b.legend(fontsize=8,loc='lower right')
    style(c,'C    按发放顺序配对的累积时间偏差')
    c.axhline(0,lw=.9,color=GREY)
    for label,series,col in sets[1:]:
        n=min(len(series),len(ref))
        c.plot(np.arange(1,n+1),series[:n]-ref[:n],label=label,color=col,lw=1.8)
    c.set(xlabel='配对脉冲序号',ylabel='模型减作者  (ms)')
    c.legend(loc='best',fontsize=8)
    finish(fig,'pacemaker','不含 MF 背景、感觉脉冲、GoC 化学互抑和电耦合。C 只取共同存在的序号，未对时间序列进行配准或拟合。')


def motif():
    r,x=load('mechanism','live_baseline')
    q,y=load('mechanism','live_candidate')
    assert r['ids']==q['ids'] and r['contacts']==q['contacts']
    names={'glomerulus_to_granule_ampa':'小球至 GrC   AMPA','glomerulus_to_granule_nmda':'小球至 GrC   NMDA',
           'glomerulus_to_golgi_ampa':'小球至 GoC   AMPA','glomerulus_to_golgi_nmda':'小球至 GoC   NMDA',
           'ascending_axon_to_golgi_ampa':'AA 至 GoC   AMPA','ascending_axon_to_golgi_nmda':'AA 至 GoC   NMDA',
           'parallel_fiber_to_golgi_ampa':'PF 至 GoC   AMPA','golgi_to_granule_gaba':'GoC 至 GrC   GABA',
           'golgi_to_golgi_gaba':'GoC 至 GoC   GABA'}
    assert set(names)==set(r['recordings'])==set(q['recordings'])
    fig=sheet('从四根 MF 追踪闭环内的信号','使用原始接触图的局部回路。仅刺激 MF。蓝色和橙色曲线分别表示 GrC 和 GoC 的胞体电位。',
              'BSB    /    功能路径核验       04',9.4)
    a,b,c,d=fig.subplots(2,2).flat
    fig.subplots_adjust(left=.106,right=.95,top=.795,bottom=.114,wspace=.47,hspace=.49)
    for ax,title,data in [(a,'A    原始 full-v2',x),(b,'B    合并候选机制',y)]:
        style(ax,title)
        for at in r['stimulation_ms']:ax.axvline(at,ls=':',lw=1.2,c=GREY,zorder=0)
        for pop,col in [(GOC,SALMON),(GRC,BLUE)]:
            v=data[pop+'_mV']
            ax.plot(np.arange(len(v))*r['dt_ms'],v,color=col,lw=1.1 if pop==GOC else 1.7,
                    alpha=.82 if pop==GOC else 1.)
        ax.set(xlim=(0,50),ylim=(-86,55),xlabel='时间  (ms)',ylabel='胞体电位  (mV)')
    style(c,'C    各通路电导峰值')
    yy=np.arange(len(names))
    for i,(key,label) in enumerate(names.items()):
        peaks=[z['recordings'][key]['total_peak_nS'] for z in [r,q]]
        if min(peaks)>0:c.hlines(i,min(peaks),max(peaks),lw=2,colors=GREY,zorder=1)
        for p,col,marker in zip(peaks,[NAVY,TEAL],['o','D']):
            if p>0:c.scatter(p,i,c=col,s=50,marker=marker,edgecolors='white',linewidths=.7,zorder=3)
    c.grid(False)
    c.grid(axis='x',color=GRID,lw=.8)
    c.set(xscale='log',ylim=(8.5,-1.75),xlabel='同一时刻该通路全部触点电导之和的峰值  (nS)')
    c.set_yticks(yy,list(names.values()),fontsize=8.05)
    c.legend(handles=[Line2D([],[],ls='',marker=m,c=col,label=l) for m,col,l in [('o',NAVY,'原始'),('D',TEAL,'候选')]],
        loc='upper center',ncol=2,fontsize=8.6,handletextpad=.3)
    style(d,'D    真实电接触的跨膜电位差与电流')
    for z,col,l in [(x,NAVY,'原始'),(y,TEAL,'候选')]:
        v=z['gap_pA']
        t=np.arange(len(v))*r['dt_ms']
        d.plot(t,v.mean(1),c=col,label=l,lw=1.65)
        d.fill_between(t,v.min(1),v.max(1),color=col,alpha=.12)
    d.set(xlim=(0,50),xlabel='时间  (ms)',ylabel='单个接触重建电流  (pA)')
    d.legend(loc='upper right',ncol=2,fontsize=8.5)
    finish(fig,'motif','虚线为 MF 脉冲。D 实线是三个电接触的均值，阴影为范围。电流按两个端点的电压差估算。局部刺激测试仅检查传递和计算。')


def replay():
    row,z=load('mechanism','grc_replay')
    metrics=row['condition_scores']
    modes=['base_merged','base_split','dbbs_merged','dbbs_split']
    labels=['原电导\n合并','原电导\n分开','候选电导\n合并','候选电导\n分开']
    fig=sheet('相同输入下的 GrC 放电与膜电位',
        '同一份作者存档的 15 个 GrC。固定 MF 输入、GoC 代理时间和接触，分别改变持续性抑制、兴奋性电导和受体状态共享方式。',
        '06   /   GRC    •    匹配输入重放',9.4)
    gs=fig.add_gridspec(2,3,left=.078,right=.965,bottom=.135,top=.752,hspace=.65,wspace=.42,
                        height_ratios=[.92,1.06])
    cases=[('tonic_off','无持续抑制',SALMON),('tonic_on','有持续抑制',BLUE)]
    for i,(field,title,unit) in enumerate([
            ('pre_MAE_mV','A    背景电压误差','平均绝对误差  (mV)'),
            ('count_MAE','B    刺激后放电数误差','平均绝对误差  (脉冲数)'),
            ('latency_MAE_ms','C    首发时间误差','平均绝对误差  (ms)')]):
        ax=fig.add_subplot(gs[0,i])
        style(ax,title)
        for j,(prefix,label,col) in enumerate(cases):
            values=[metrics[prefix+'_'+m][field] for m in modes]
            if field=='latency_MAE_ms':values=[v['mean'] if v['mean'] is not None else np.nan for v in values]
            bars=ax.bar(np.arange(4)+(-.19 if not j else .19),values,.35,color=col,label=label)
            ax.bar_label(bars,labels=[f'{v:.2f}' if np.isfinite(v) else '' for v in values],padding=2,
                         fontsize=7.2,color=col)
        ax.set_xticks(range(4),labels,fontsize=8.8)
        ax.set(ylabel=unit,ylim=(0,ax.get_ylim()[1]*1.20))
        if i==0:fig.legend(*ax.get_legend_handles_labels(),ncol=2,loc='center left',
                           bbox_to_anchor=(.075,.82),fontsize=9.)
    series=[('reference','作者记录',NAVY),('tonic_off_base_merged','原始重放',SALMON),
            ('tonic_on_dbbs_split','组合候选',TEAL)]
    for j,d in enumerate([1,2,4]):
        ax=fig.add_subplot(gs[1,j])
        i=np.flatnonzero(z['drive']==d)[0]
        style(ax,f'{"DEF"[j]}    {d} 根活跃树突    ID {z["ids"][i]}')
        x=np.arange(len(z['reference']))*.025-5.
        from protocol import BURST_MS,STIM
        for t in BURST_MS:ax.axvline(t-STIM,color=GREY,ls=':',lw=.75)
        for tag,label,c in series:
            ax.plot(x,z[tag][:,i],lw=1.25,color=c,label=label)
        ax.set(xlim=(-5,40),ylim=(-95,60),xticks=[0,10,20,30,40],
               xlabel='相对刺激起点时间  (ms)',ylabel='胞体电位  (mV)')
    fig.legend(*ax.get_legend_handles_labels(),ncol=3,loc='center right',bbox_to_anchor=(.966,.82),fontsize=9.)
    finish(fig,'replay','首发误差只用两侧都有脉冲的细胞。下排各取组内最小 ID，虚线为五个刺激时刻。开环重放不能回答全网干预的效果。')


def replay_cohort():
    data=json.loads((RESULT/'mechanism/replay_cohort.json').read_text(encoding='utf8'))
    first='tonic_off_base_merged'
    test='tonic_on_dbbs_split'
    follow=data['followup_nine']
    n=follow[first]['truth_spikes']
    traces=[t['condition_scores'] for t in data['trials'][1:]]
    fig=sheet('分开两类输入的状态后，逐脉冲匹配进一步改善',
        f'后九份 BSB 记录，每次重放同一组 15 个 GrC。剔除首份探索记录。40 毫秒内，作者记录共 {n} 个脉冲。',
        'GRANULE CELL   /   INPUT REPLAY     •     09 FOLLOW-UP RECORDS',7.25)
    grid=fig.add_gridspec(1,2,left=.09,right=.965,bottom=.20,top=.73,wspace=.52,width_ratios=[1.1,1])
    a=fig.add_subplot(grid[0,0])
    b=fig.add_subplot(grid[0,1])
    style(a,'A    同一细胞内，1 毫秒内匹配的脉冲数')
    x=np.arange(1,10)
    a.plot(x,[r[first]['author_spikes'] for r in traces],color=GREY,ls='--',label='作者总数')
    for key,col,label in [(first,SALMON,'原条件'),(test,TEAL,'三项合用')]:
        a.plot(x,[r[key]['matched']['1'] for r in traces],marker='o',ms=6,color=col,label=label)
    a.set_xticks(x)
    a.set_ylim(15,69)
    a.set_xlabel('后续记录序号',labelpad=8)
    a.set_ylabel('脉冲数')
    a.legend(ncol=3,loc='upper center',columnspacing=1,fontsize=9)
    style(b,'B    八种组合的一对一匹配 F1')
    names=list(follow)
    labels=[' / '.join(['持续开' if 'tonic_on' in k else '持续关',
                       '候选' if 'dbbs' in k else '原值','分开' if 'split' in k else '合并']) for k in names]
    vals=np.array([follow[k]['match_1ms_f1'] for k in names])
    b.barh(range(8),vals,color=[TEAL if k==test else SALMON if k==first else '#B3C5D9' for k in names],height=.58)
    b.set_yticks(range(8),labels,fontsize=9)
    b.invert_yaxis()
    b.grid(False,axis='y')
    b.grid(axis='x',color=GRID)
    b.set_xlim(0,1.10)
    b.set_xlabel('F1 分数',labelpad=8)
    for i,v in enumerate(vals):b.text(v+.02,i,f'{v:.3f}',ha='left',va='center',fontsize=9)
    finish(fig,'replay_cohort','B 的三个条件依次为持续抑制、兴奋性受体电导、同一 MF 的背景与刺激是否分开。F1 综合漏配与额外放电。上游脉冲取自作者仿真。')


def prior_windows(folder='archive',partial=False):
    path=RESULT/folder/('prior_windows_interim.json' if partial else 'prior_windows.json')
    report=json.loads(path.read_text(encoding='utf8'))
    archive=report['kind']=='archive'
    z=report['groups']
    arms=[('control','标准组',BLUE),('no_grc_gaba','关闭 GoC 至 GrC',SALMON)]
    if ('example_' if archive else '')+'no_goc_inhibition' in z:
        arms.append(('no_goc_inhibition','关闭 GoC 互抑和电耦合',TEAL))
    if not archive and 'no_gap' in z:arms.append(('no_gap','仅关闭电耦合',PLUM))
    cases=[(z[('example_' if archive else '')+k],name,col) for k,name,col in arms]
    title='作者公开的示例，背景时刻不同' if archive else 'full-v2 配对输入，按试次分别扣除背景后取均值'
    fig=sheet('哪些活动在刺激以前就已存在',title+'。每个时间窗长 40 毫秒，统计至少发放一次的 GrC。','BSB    /    感觉刺激与背景校正       05',8.6)
    a,b,c,d=fig.subplots(2,2).flat
    fig.subplots_adjust(left=.094,right=.956,top=.737,bottom=.14,wspace=.29,hspace=.57)
    style(a,'A    逐窗活跃细胞数')
    t=np.r_[np.array(report['pre_start_ms'])-report['post_start_ms'],0]+20
    a.axvspan(0,40,color=TEAL,alpha=.10)
    a.axvline(0,color=TEAL,linestyle=':',lw=1.2)
    for item,label,col in cases:
        y=item['all']
        values=np.c_[y['control_windows_by_trial'],y['stimulated_by_trial']]
        a.plot(t,values.mean(0),color=col,marker='o',ms=3.8,lw=1.8,label=label)
    a.set(xlim=(-490,40),xlabel='相对刺激起点的窗口中点  (ms)',ylabel='活跃 GrC 数量',ylim=(0,None))
    fig.legend(*a.get_legend_handles_labels(),ncol=len(cases),loc='center left',
               bbox_to_anchor=(.081,.817),fontsize=9.5)
    def bars(ax,items):
        pos=np.arange(len(items))
        ax.axhline(0,lw=.9,color=GREY)
        for j,(item,label,col) in enumerate(cases):
            values=[item[group][metric]['mean'] for _,group,metric in items]
            dx=.86/len(cases)
            r=ax.bar(pos+dx*(j-(len(cases)-1)/2),values,dx*.9,color=col,label=label)
            ax.bar_label(r,padding=3,labels=[f'{x:.0f}' for x in values],fontsize=8.1 if len(cases)<4 else 7.3,color=col)
        ax.set_xticks(pos,[x[0] for x in items],fontsize=8.9)
        hi,lo=ax.get_ylim()[1],ax.get_ylim()[0]
        ax.set_ylim(min(-.04*hi,lo-.10*hi),max(hi*1.3,200))
        ax.set_ylabel('GrC 数量')
    style(b,'B    刺激后总数与背景水平')
    bars(b,[('刺激后','all','mean_post'),('前 12 窗均值','all','mean_pre'),('两者之差','all','mean_excess')])
    style(c,'C    同一估计对基线窗的敏感性')
    bars(c,[('扣除前 12 窗均值','all','mean_excess'),('只扣除前一窗','all','last_window_excess')])
    style(d,'D    按是否直接收到刺激 MF 分组')
    bars(d,[('直接输入组','driven','mean_excess'),('无直接输入组','undriven','mean_excess')])
    note='C、D 为背景校正后的数量，D 使用前 12 窗均值。负值表示低于此前背景。'
    note+=('每个条件仅一份记录，不能据此推断干预效应。' if archive else '这些对比未单独扣除同一时刻的无刺激试次。')
    finish(fig,'prior_'+folder+('_interim' if partial else ''),note)


if __name__=='__main__':
    clamp()
    if (RESULT/'mechanism/quiet_control.npz').exists():quiet_start()
    if (RESULT/'mechanism/golgi_pair.npz').exists():whole_pair()
    if (RESULT/'mechanism/solo/solo_1_on_ais_nav.npz').exists():solo()
    if (RESULT/'mechanism/solo/volley_axon_pilot.npz').exists():volley()
    if (RESULT/'mechanism/solo/coupled_scale.npz').exists():gap_effective()
    if all((RESULT/f'mechanism/solo/pacemaker_{s}.json').exists() for s in ['baseline','corrected','neuron']):pacing()
    if (RESULT/'mechanism/live_candidate.npz').exists():motif()
    if (RESULT/'mechanism/grc_replay.npz').exists():replay()
    if (RESULT/'mechanism/replay_cohort.json').exists():replay_cohort()
    for src,tag in [('archive','fig4_disabled'),('full-v2','rest_no_gap')]:
        if (RESULT/src/'prior_windows.json').exists():prior_windows(src)
        if (RESULT/src/(tag+'.npz')).exists():sync(src)
        if (RESULT/src/'rest_no_gap.npz').exists():rest(src)
        if (RESULT/src/'rest_windows_control.npz').exists():windows(src)
        if (RESULT/src/'burst_control.npz').exists():sensory(src)
