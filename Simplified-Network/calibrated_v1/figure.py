"""Data-only SVG of the archived and recalculated spike-time deviations."""
from pathlib import Path
import json
import numpy as np
from html import escape
HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
REF=HERE.parent/'bsb_validation/results/mechanism/solo'
INK='#172c3b'
BLUE='#036e82'
RUST='#b85731'
PURPLE='#6d5995'
buf=[]

def text(x,y,s,size=16,color=INK,bold=False,anchor='start'):
    buf.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{600 if bold else 400}" text-anchor="{anchor}">{escape(str(s))}</text>')


def line(x,y,x2,y2,color,width=1):
    buf.append(f'<line x1="{x}" x2="{x2}" y1="{y}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>')


def panel(x,y,w,h,ticks,x_ticks,xrange,title,unit):
    text(x-30,y-52,title,18,bold=True)
    text(x-30,y-21,unit,13)
    def sx(v):return x+w*(v-xrange[0])/(xrange[1]-xrange[0])
    def sy(v):return y+h*(ticks[-1]-v)/(ticks[-1]-ticks[0])
    for v in ticks:
        line(x,sy(v),x+w,sy(v),'#8ba0ad' if v==0 else '#dce4e7',1.3 if v==0 else 1)
        text(x-11,sy(v)+5,v,13,anchor='end')
    for v in x_ticks:
        text(sx(v),y+h+20,v,13,anchor='middle')
    return sx,sy


def trace(xy,y,color,xvals=None):
    sx,sy=xy
    xs=range(1,len(y)+1) if xvals is None else xvals
    pts=' '.join(f'{sx(i):.2f},{sy(v):.2f}' for i,v in zip(xs,y))
    buf.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-linejoin="round" stroke-width="2.8"/>')


def draw():
    buf.clear()
    buf.extend(['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1180 845" width="1180" height="845">',
        '<title>GoC 自主起搏与闭环校准</title><rect width="1180" height="845" fill="white"/>',
        '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">'])
    text(46,48,'GoC 自主起搏与闭环校准',27,bold=True)
    text(46,81,'32 ℃   ·   步长 0.025 ms   ·   以作者存档为参照   ·   正值表示模型放电较晚',15)
    data=json.loads((OUT/'pace1.json').read_text())
    t=np.array(data['author_ms'])
    assert len(t)==51
    old,prev,nrn=[np.array(json.loads((REF/f'pacemaker_{tag}.json').read_text())['model']['times_ms'])[:51] for tag in ['baseline','corrected','neuron']]
    x=panel(92,188,450,198,[-250,-200,-150,-100,-50,0,50,100],[1,10,20,30,40,51],[1,51],
            'A    自主发放的累积偏差','与作者同序号脉冲的时差（ms）')
    now=np.array(data['model_ms'])
    for y,color in [(old,RUST),(prev,PURPLE),(now,BLUE)]:trace(x,y-t,color)
    text(93,432,'脉冲序号',13)
    text(222,432,'原始 full-v2',14,RUST,True)
    text(342,432,'仅初值和 AIS',14,PURPLE,True)
    text(486,432,'校准版',14,BLUE,True)
    x=panel(670,188,448,198,[0,.1,.2,.3,.4,.5],[1,10,20,30,40,51],[1,51],
            'B    校准版与独立 NEURON 重建','与作者同序号脉冲的时差（ms）')
    trace(x,nrn-t,PURPLE)
    trace(x,now-t,BLUE)
    text(670,432,'脉冲序号',13)
    text(829,432,'NEURON 8.0.2',14,PURPLE,True)
    text(1035,432,'校准版',14,BLUE,True)
    x=panel(92,552,450,175,[-.2,-.1,0,.1,.2],[0,10,20,30,40,50,60,69],[0,69],
            'C    70 个 GoC 闭环，前 200 ms','首发后各次脉冲与作者的时差（ms）')
    with np.load(REF/'coupled_center_200.npz') as z:ref=z['author']
    def fire(v):return np.flatnonzero((v[:-1]<-20)&(v[1:]>=-20))+1
    errors=[]
    for file,color in [('recurrent1',RUST),('phase',BLUE)]:
        with np.load(OUT/(file+'.npz')) as z:
            for i,(a,b) in enumerate(zip(z['v'],ref)):
                assert len(fire(a))==len(fire(b))
                for j,e in enumerate((fire(a)-fire(b))*.025):
                    if j==0:continue
                    if file=='phase':errors.append(e)
                    buf.append(f'<circle cx="{x[0](i)+3*(j-1)}" cy="{x[1](e)}" r="3.2" fill="{color}"/>')
    text(92,774,'细胞 ID',13)
    text(218,774,'原读出时序',14,RUST,True)
    text(367,774,'校正读出时序',14,BLUE,True)
    text(640,501,'D    局部实验的适用范围',18,bold=True)
    for y,label,value in [(551,'孤立细胞放电次数','51 / 51'),(598,'与作者的平均绝对时差',f'{abs(now-t).mean():.3f} ms'),
             (645,'闭环中首发同格的 GoC','70 / 70'),(692,'后续脉冲的平均绝对时差',f'{np.mean(np.abs(errors)):.3f} ms')]:
        text(640,y,label,16)
        text(1112,y,value,19,BLUE,True,anchor='end')
        line(640,y+13,1113,y+13,'#dce4e7')
    text(640,739,'A、B 为 5.2 秒无输入起搏，原始版另有两次多余放电。',14)
    text(640,771,'C 只画首发之后的 19 次放电。同一细胞的点稍作横移。',14)
    text(46,824,'数据来自单一模型的确定性对照。全网背景驱动和感觉试验单独验收。',14,'#50616c')
    buf.append('</g></svg>')
    (OUT/'calibration.svg').write_text('\n'.join(buf),encoding='utf8')

if __name__=='__main__':draw()
