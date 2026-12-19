"""Summarize only validated held-out measurements, no synthetic conditions."""
from pathlib import Path
import csv, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT=Path(__file__).resolve().parent/'results'
def rows(name):
    with (ROOT/name).open(encoding='utf8') as f:return list(csv.DictReader(f))
r=json.loads((ROOT/'summary.json').read_text(encoding='utf8'))
assert all(a['complete'] and len(a['done'])==10 for a in r['arms'].values())
fonts={f.name for f in fm.fontManager.ttflist}
font=next(f for f in ('Microsoft YaHei','Noto Sans CJK SC','PingFang SC','SimHei','WenQuanYi Zen Hei') if f in fonts)
ink='#122D44'
grey='#577083'
teal='#007667'
rust='#B54824'
gold='#9C6F12'
light='#DCE5EA'
plt.rcParams.update({'font.family':font,'figure.facecolor':'white','axes.facecolor':'white',
    'font.size':10.5,'text.color':ink,'axes.edgecolor':light,'axes.labelcolor':grey,
    'xtick.color':grey,'ytick.color':ink,'axes.unicode_minus':False,'pdf.fonttype':42})
fig=plt.figure(figsize=(13.8,8.5))
fig.text(.054,.926,'颗粒层能否让线性读出器识别两路输入的一致性？',fontsize=21,weight='bold')
fig.text(.055,.879,'calibrated_v1   /   同一接线图   /   每组 10 个背景，每个背景 4 种组合   /   逐个留出完整背景',color=grey,fontsize=11.4)
def base(ax,label):
    for sp in ax.spines.values():sp.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color=light,linewidth=.75)
    ax.tick_params(length=0,pad=6)
    ax.set_xlabel(label,labelpad=6)
def heading(x,y,s):fig.text(x,y,s,fontsize=13.4,weight='bold')
def val(k):return r['readout'][k]['parity']['mse']
def fmt(x):
    return f'{x:.4f}' if x>.00005 or x==0 else f'{x:.2g}'
heading(.055,.806,'A    完整群体的留出误差')
a=fig.add_axes([.212,.525,.265,.236])
keys=['MF','GrC','no_grc_gaba','GrC_total','GrC_normalized','anatomical_threshold']
names=['原始 MF','完整 GrC','关闭突触抑制','仅用 GrC 总脉冲数','按总脉冲数归一化','接线加静态阈值']
colors=[grey,teal,rust,grey,teal,gold]
for i,k in enumerate(keys):
    y=len(keys)-i-1
    x=val(k)
    a.hlines(y,0,x,color=colors[i],lw=2)
    a.scatter(x,y,s=40,color=colors[i],zorder=3)
    a.annotate(fmt(x),(x,y),(8,0),textcoords='offset points',va='center',color=colors[i],fontsize=10.3)
a.set_yticks(np.arange(len(keys)),names[::-1])
a.set_xlim(-.035,max(map(val,keys))*1.27)
a.set_ylim(-.5,len(keys)-.5)
base(a,'均方误差，越低越好')
heading(.54,.806,'B    每个留出背景下，抑制带来多少改善？')
b=fig.add_axes([.607,.525,.324,.236])
f=rows('folds.csv')
effect=np.array([float(z['intact_advantage']) for z in f])
m=max(1e-7,abs(effect).max())*1.13
b.axvline(0,color=grey,lw=1)
for i,x in enumerate(effect):
    color=teal if x>0 else rust
    b.hlines(9-i,0,x,color=color,lw=2.3)
    b.scatter(x,9-i,s=24,color=color,zorder=4)
b.set_yticks(range(10),[z['seed'] for z in f][::-1],fontsize=8.8)
b.set_ylim(-.55,9.55)
b.set_xlim(min(-.08*m,effect.min()-.1*m),max(.08*m,effect.max()+.1*m))
b.xaxis.set_major_locator(MaxNLocator(nbins=5))
base(b,'关闭抑制的误差减去完整组误差，正值表示完整组更好')
heading(.055,.375,'C    同样只读 117 个细胞时，选择哪些细胞有多重要？')
c=fig.add_axes([.212,.153,.706,.172])
sub=rows('subsets.csv')
keys=['control_uniform','control_dual','no_grc_gaba_uniform','no_grc_gaba_dual']
names=['完整组 · 全网随机','完整组 · 双路汇聚细胞','关闭抑制 · 全网随机','关闭抑制 · 双路汇聚细胞']
upper=1.05
for i,k in enumerate(keys):
    x=np.array([float(z['mse']) for z in sub if z['group']==k])
    assert len(x)==256
    y=3-i
    color=teal if i<2 else rust
    lo,mid,hi=np.quantile(x,[.025,.5,.975])
    upper=max(upper,hi)
    c.hlines(y,lo,hi,color=color,lw=2.6)
    c.scatter(mid,y,s=54,color=color,edgecolor='white',linewidth=.9,zorder=4)
    c.annotate(fmt(mid),(hi,y),(8,0),textcoords='offset points',va='center',color=color)
c.set_yticks(np.arange(4),names[::-1])
c.axvline(1,color=grey,ls='--',lw=.9)
c.set_ylim(-.65,3.65)
c.set_xlim(-.025,upper*1.13)
base(c,'均方误差，圆点为中位数，横线为 256 次抽样的中央 95% 范围，虚线为 MF 基准')
fig.text(.055,.04,'双路汇聚细胞指在接线上能同时接收两组候选苔藓纤维的 889 个颗粒细胞。抽样范围只反映细胞选择带来的差异。',color=grey,fontsize=10.4)
fig.savefig(ROOT/'readout.png',dpi=170)
fig.savefig(ROOT/'readout.pdf')
