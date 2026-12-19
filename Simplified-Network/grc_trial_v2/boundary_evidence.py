"""Save retained detector events and a compact comparison figure from the dev run."""
import csv
import json
from pathlib import Path
import argparse
from xml.etree import ElementTree
import numpy as np
from check_pf_boundary import load, crossings, KEEPS, KINDS, GATES


def run(work,dest):
    meta,x=load(work,'dev')
    table=json.loads((dest/'summary.json').read_text())['banks']['dev']
    if table['traces_sha256']!=meta['traces_sha256']:raise ValueError('Different validation record')
    dt=meta['dt_ms']
    models=meta['models']
    bank=[c['name'] for c in meta['cases']]
    threshold=GATES['threshold_mV']
    with (dest/'detectors.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['model','case','site','count','poststep_indices','interpolated_ms'])
        for i,m in enumerate(models):
            for j,name in enumerate(bank):
                for k in [0,6]+list(range(8,8+min(13,m['keep']))):
                    a=x[:,i,j,k]
                    if not np.isfinite(a).all():raise ValueError('Nonfinite detector')
                    ticks,ms=crossings(a[:,None],dt,threshold)[0]
                    w.writerow([m['name'],name,meta['labels'][k],len(ticks),' '.join(map(str,ticks)),
                                ' '.join(f'{v:.9f}' for v in ms)])
    # The scope is explicitly restricted to the development bank here.
    model=[m['name'] for m in models].index('quadratic_13')
    j=bank.index('step10')
    tr=x[:,[0,model],j,20]
    ticks,trial=crossings(tr,dt,threshold)
    assert len(ticks[0])==len(trial[0])==3
    diff=(trial[0]-ticks[0])*dt
    print('step10 PF250',ticks,trial,'signed tick differences (ms)',diff)
    print('step10 AA63',crossings(x[:,[0,model],j,6],dt,threshold))
    np.savez_compressed(dest/'step10.npz',time_ms=dt*np.arange(len(tr)),site_labels=meta['labels'][:21],
        reference=x[:,0,j,:21],quadratic_13=x[:,model,j,:21])
    navy='#142e43'
    gray='#516879'
    teal='#006e73'
    red='#bf422e'
    line='#d5e1e7'
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="683" viewBox="0 0 1060 683">',
           '<rect width="1060" height="683" fill="#fff"/>',
           '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
    def text(x,y,s,size=16,color=navy,weight=400,anchor='start'):
        parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>')
    def segment(x,y,x2,y2,color=line,width=1):
        parts.append(f'<path d="M{x},{y} L{x2},{y2}" fill="none" stroke="{color}" stroke-width="{width}"/>')
    text(42,46,'PF 负载接回主动颗粒细胞后，哪些条件仍然通过？',25,navy,700)
    text(42,79,'单细胞开发集  ·  每格 25 个条件  ·  每个条件须同时通过事件、波形和树突钙检查',16,gray)
    for col,k in enumerate(KEEPS):
        text(330+col*145,122,f'保留 {k} 段',16,gray,500,'middle')
    labels=['原轨迹正对照','直接截断','非负电导 RC','线性记忆','二阶记忆']
    for r,(kind,label) in enumerate(zip(KINDS,labels)):
        y=136+r*40
        text(42,y+24,label,16,navy,600)
        for col,k in enumerate(KEEPS):
            n=table['models'][f'{kind}_{k}']['n_passed']
            X=330+col*145
            color='#e3ebef' if not r else ('#b8e1df' if n>=20 else '#f8d3c8' if n<8 else '#f7eada')
            parts.append(f'<rect x="{X-70}" y="{y}" width="140" height="36" rx="4" fill="{color}"/>')
            text(X,y+25,str(n),18,navy,650,'middle')
    text(42,375,'同样发放三次，末次输出时间仍有偏差',20,navy,700)
    segment(565,368,601,368,teal,3)
    text(612,374,'64 室参照',15)
    segment(745,368,781,368,red,3)
    text(791,374,'保留 13 段的二阶负载',15)
    text(42,407,'10 皮安持续阶跃，读取离分叉点 250 微米处的 PF 膜电位',15,gray)
    ymax=max(40.,np.ceil(tr.max()/20)*20)
    ymin=min(-80.,np.floor(tr.min()/20)*20)
    X=lambda t:96+894*t/120
    Y=lambda v:432+139*(ymax-v)/(ymax-ymin)
    for a in (-80,-40,0,40):
        segment(96,Y(a),990,Y(a))
        text(81,Y(a)+5,str(a),14,gray,400,'end')
    for t in range(0,121,20):
        segment(X(t),571,X(t),578,gray)
        text(X(t),597,str(t),14,gray,400,'middle')
    text(42,438,'mV',13,gray)
    text(1011,597,'ms',13,gray)
    for i,color in [(0,teal),(1,red)]:
        points=' '.join(f'{X(t*dt):.2f},{Y(v):.2f}' for t,v in enumerate(tr[:,i]))
        dash=' stroke-dasharray="5 2"' if i else ''
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.9" points="{points}"{dash}/>')
    text(42,641,'PF 检测时刻差（毫秒）',16,navy,600)
    for col,d in enumerate(diff):
        text(275+col*174,641,f'第 {col+1} 次   {d:+.3f}',16,red if abs(d)>.05 else teal,600)
    text(831,641,'允许偏差  0.050',15,gray)
    parts.append('</g></svg>')
    svg='\n'.join(parts)
    ElementTree.fromstring(svg)
    (dest/'boundary.svg').write_text(svg,encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--dest',type=Path,default=Path(__file__).parent/'results/boundary_test')
    a=p.parse_args()
    run(a.work,a.dest)
