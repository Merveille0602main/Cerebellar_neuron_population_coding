"""Publication-style paired panels from vetted event, voltage and Ca data."""
from cohort import *
import csv,os
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'build'/'mpl'))
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
for p in ['C:/Windows/Fonts/msyh.ttc','C:/Windows/Fonts/msyhbd.ttc']:
    if Path(p).is_file():fm.fontManager.addfont(p)
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','DejaVu Sans'],
   'axes.unicode_minus':False,'axes.labelcolor':'#202832','axes.labelsize':11,'axes.edgecolor':'#27333A',
   'xtick.color':'#2A3540','ytick.color':'#2A3540','xtick.labelsize':9.5,'ytick.labelsize':9.5,
   'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.85,
   'pdf.fonttype':42,'ps.fonttype':42,'path.simplify':False,'figure.facecolor':'white'})
RED='#E32328'
GRAY='#767B80'
INK='#142737'
TINT='#566979'
TEAL='#026F6A'
BLUE='#236893'
MUTE='#D6E1E6'
GOLD='#885010'
def label(fig,x,y,s,size=11,c=INK,bold=False,align='left'):
    fig.text(x,y,s,ha=align,va='center',color=c,fontsize=size,fontweight='bold' if bold else 'normal')
def rule(fig,y):
    fig.add_artist(Line2D([.029,.974],[y,y],color=MUTE,linewidth=.9,transform=fig.transFigure))
def ribbon(fig,y,name,detail,cal=False):
    color=TEAL if cal else INK
    bg='#E8F4F1' if cal else '#EDF3F7'
    fig.add_artist(Rectangle((.028,y-.017),.946,.034,facecolor=bg,edgecolor='none',transform=fig.transFigure))
    label(fig,.041,y,name,12.5,color,True)
    label(fig,.96,y,detail,10.2,color,False,'right')
def style(ax):
    ax.tick_params(length=3.6,width=.8,pad=3)
    ax.set_axisbelow(True)
def handle(col,t,marker='o',fill=True):
    return Line2D([],[],marker=marker,ls='none',color=col,markerfacecolor=col if fill else 'white',
        markersize=6,markeredgewidth=1.35,label=t)
def pairplot(fig,ax,x,vs,zoom=False):
    style(ax)
    if zoom:
        for a in PULSES:ax.vlines(a,-66,46,lw=.9,color='#22282E',ls=(0,(2.5,2)),zorder=1)
    for k,(v,col) in enumerate(zip(vs,[GRAY,RED])):
        ax.plot(x,v,color=col,lw=(1.10 if k==0 else 1.05) if zoom else (.85 if k==0 else .76),
                alpha=(.74 if k==0 else .98),zorder=k+2,solid_joinstyle='round',clip_on=True)
    ax.set_ylim(-70,50)
    if zoom:
        ax.set_xlim(490,570);ax.set_xticks([500,520,540,560])
        ax.set_yticks([-60,-40,-20,0,20,40]);ax.set_xlabel('时间（ms）',labelpad=6)
        ax.set_ylabel('胞体膜电位（mV）',labelpad=7)
    else:
        ax.set_xlim(0,1000);ax.set_xticks(range(0,1001,200));ax.set_yticks([-50,0,50])
        ax.tick_params(labelsize=8.5,length=3,pad=2)
def traces(data,only_bsb=False):
    fig=plt.figure(figsize=(15,13.1))
    label(fig,.029,.968,'图 5a    同一组颗粒细胞的胞体膜电位',20,INK,True)
    label(fig,.972,.968,'4 Hz 苔藓纤维背景     /     500 ms 起叠加 5 个刺激脉冲',11,TINT,False,'right')
    x=data['plotted_time_ms']
    for j,(tag,name,note) in enumerate([
        ('bsb','BSB  原始记录','作者选定的两条示例记录    ·    对照与阻断的背景脉冲不同'),
        ('calibrated','校准版  完整阻断','预先选定首个种子 318    ·    对照与阻断共用同一份背景输入')]):
        if j and only_bsb:break
        y=.923-j*.427
        ribbon(fig,y,name,note,j)
        volt=[data[tag+'_'+g] for g in ['full','control']]
        for k,num in enumerate(EX):
            base=y-.100-.084*k
            ax=fig.add_axes([.09,base,.491,.055])
            pairplot(fig,ax,x,[v[:,k] for v in volt])
            ax.set_title(f'{k+1} 根受刺激树突    ·    GrC {num}',fontsize=10,pad=3,color=INK)
            if k==3:
                ax.set_xlabel('时间（ms）',labelpad=6)
                ax.annotate('',xy=(500,-70),xytext=(500,-111),
                    arrowprops=dict(arrowstyle='-|>',color=INK,lw=1.1,mutation_scale=12),annotation_clip=False)
        fig.text(.041,y-.199,'胞体膜电位（mV）',rotation=90,ha='center',va='center',color=INK,fontsize=11.5)
        ax=fig.add_axes([.664,y-.276,.302,.214])
        sel=(x>=489.9)&(x<=570.1)
        pairplot(fig,ax,x[sel],[v[sel,3] for v in volt],True)
        ax.set_title('GrC 6002    ·    四根树突受刺激',fontsize=11.5,pad=10,color=INK)
        handles=[Line2D([],[],color=GRAY,lw=1.8,alpha=.8,label='GABA-A 完整阻断'),
                 Line2D([],[],color=RED,lw=1.8,label='标准对照'),
                 Line2D([],[],color='#252C33',lw=1.1,ls=':',label='MF 刺激脉冲')]
        fig.legend(handles=handles,loc='center',bbox_to_anchor=(.811,y-.35),ncol=3,frameon=False,
                   fontsize=10,handlelength=1.9,columnspacing=1.4,handletextpad=.55)
    rule(fig,.063)
    label(fig,.029,.043,'灰线同时移除 GrC 所受的相位性和持续性 GABA-A 抑制。右图竖线标出 500、504、508、514、520 ms 的感觉输入。',10.4,INK)
    label(fig,.029,.021,'两套模型沿用相同的细胞编号与刺激时刻。BSB 和校准版的泊松背景不同，单次波形仅供观察发放时序。',10,TINT)
    return fig

METRICS=['spikes_40ms','latency_ms','ca_uM']
NAMES=['脉冲数','首发潜伏期（ms）','树突内游离钙浓度（μM）']
WINDOWS=['刺激后 40 ms','刺激后 20 ms 内有放电的细胞','刺激后 500 ms 均值']
def axes_b(ax,k,lim):
    style(ax)
    ax.set_xticks([1,2,3,4]);ax.set_xlim(.50,4.5)
    ax.set_yticks([[0,2,4,6],[0,5,10],[0,.5,1,1.5,2]][k])
    ax.set_ylim(*lim)
    ax.set_xlabel('受刺激树突数',labelpad=6)
    ax.set_ylabel(NAMES[k],labelpad=6)
def series(table,key,k):
    return np.array([[float(table[key,METRICS[k],i][s]) for i in range(1,5)] for s in ('mean','sd')])
def errors(ax,y,sd,offset,col,marker='o',open_=False):
    ax.errorbar(np.arange(1,5)+offset,y,yerr=sd,fmt=marker,linestyle='none',color=col,
        elinewidth=1.32,markersize=5.3,markeredgewidth=1.28,mec=col,mfc='white' if open_ else col,
        capsize=6.3,capthick=1.35)
def groups(rows,diagnostic=False):
    d={(r['source'],r['metric'],int(r['drive'])):r for r in rows}
    fig=plt.figure(figsize=(15,10.75))
    if diagnostic:
        label(fig,.028,.961,'补充对照    持续性抑制的贡献',19.5,INK,True)
        label(fig,.97,.960,'上排为论文图 5b 读图值    /    下排为校准版同输入配对试验',10.7,TINT,False,'right')
    else:
        label(fig,.028,.961,'图 5b    受刺激树突数与颗粒细胞响应',19.5,INK,True)
        h=[handle(RED,'标准对照'),handle(GRAY,'GABA-A 完整阻断'),handle(INK,'论文读图值',fill=False)]
        fig.legend(handles=h,bbox_to_anchor=(.976,.96),loc='center right',frameon=False,ncol=3,
             handlelength=1.1,columnspacing=1.45,handletextpad=.5,fontsize=11)
    for j in (0,1):
        y=.91-j*.401
        if diagnostic:
            ribbon(fig,y,'BSB  论文图 5b' if not j else '校准版  三组配对',
                '红色为标准对照，灰色为完整阻断。空心点与误差条均从原图提取。' if not j else
                '红色为标准对照，蓝色方块为仅关相位性抑制，灰色为完整阻断。每组 10 次。',j)
        else:
            ribbon(fig,y,'BSB  原始记录与钙参考值' if not j else '校准版  配对记录',
                '放电与潜伏期取自 10 次对照、1 次完整阻断。钙浓度取自论文图 5b。' if not j else
                '标准对照和完整阻断各 10 次，每次使用配对的 MF 输入。',j)
        for k,l in enumerate([.081,.401,.724]):
            ax=fig.add_axes([l,y-.313,.244,.244])
            lim=[(-.2,7.5),(.3,11.7),(.05,2.5)][k]
            if k==1:lim=(0,11.7)
            for name in d:
                if name[1]==METRICS[k]:
                    x,s=series(d,name[0],k)
                    lim=(min(lim[0],(x-s).min()-.035),max(lim[1],(x+s).max()*1.045))
            axes_b(ax,k,lim)
            title=WINDOWS[k]
            if j==0 and not diagnostic and k==2:title+='    ·    读图估计'
            ax.set_title(title,fontsize=10.6,pad=10,color=GOLD if j==0 and k==2 and not diagnostic else TINT)
            dig=(j==0 and (diagnostic or k==2))
            prefix='paper' if dig else ('calibrated' if j else 'bsb')
            shift=.2 if j and diagnostic else .1
            errors(ax,*series(d,prefix+'_control',k),-shift,RED,open_=dig)
            if j and diagnostic:errors(ax,*series(d,'calibrated_partial',k),0,BLUE,marker='s')
            errors(ax,*series(d,prefix+'_full',k),shift,GRAY,open_=dig)
    rule(fig,.107)
    label(fig,.029,.083,'每组依次为 2,361、892、164、6 个 GrC。每个点表示细胞与试次合并后的均值，误差条为总体标准差。',10.4,INK)
    label(fig,.029,.056,'脉冲计数保留零响应。潜伏期只统计前 20 ms 放电者。校准版钙浓度按每个细胞四根树突等权平均。',10.2,TINT)
    note=('同一细胞在十次输入中重复测量。上排是论文汇总值，读图误差和试次差异都可能影响比较。' if diagnostic else
          '作者未公开全量钙记录。BSB 的灰色实心点来自一次公开示例，不能代替论文十次阻断的均值。')
    label(fig,.029,.029,note,10.2,GOLD)
    return fig

def publish():
    with np.load(OUT/'fig5a_data.npz') as z:data=dict(z)
    with (OUT/'fig5b_data.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    with PdfPages(OUT/'figure5_comparison.pdf',metadata=dict(Title='GrC • Figure 5a and 5b',Author='GrC paired analysis')) as pdf:
        for key,fig in [('fig5a',traces(data)),('fig5b',groups(rows)),('gaba_comparison',groups(rows,True))]:
            fig.savefig(OUT/(key+'.png'),dpi=215,facecolor='white')
            pdf.savefig(fig)
            plt.close(fig)
            print(key,flush=True)
if __name__=='__main__':publish()
