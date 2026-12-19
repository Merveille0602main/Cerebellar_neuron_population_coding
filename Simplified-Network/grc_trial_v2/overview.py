"""Create the gate matrix directly from the six-bank results per model."""
import json
from pathlib import Path
import argparse


def draw(root):
    items=sorted(json.loads((root/'summary.json').read_text()).items(),key=lambda e:e[1]['cv'])
    assert len(items)==5
    fig=['<svg xmlns="http://www.w3.org/2000/svg" width="1300" height="695" viewBox="0 0 1300 695">',
         '<title>五种颗粒细胞降阶方案的逐组验收结果</title>',
         '<rect width="1300" height="695" fill="#fff"/>',
         '<g font-family="Arial, Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
    ink='#142F43'
    sub='#516678'
    def label(x,y,text,size=18,color=ink,weight=400,anchor='middle'):
        fig.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{color}">{text}</text>')
    def rect(x,y,w,h,fill):
        fig.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{fill}"/>')
    label(43,55,'颗粒细胞降阶后，哪些输入仍能保持放电和传导时序？',32,ink,700,'start')
    label(44,93,'对照为 calibrated_v1 的 64 房室 GrC。每格上行显示通过数与总数，下行显示轴突事件最大格点时差。',18,sub,400,'start')
    for i,name in enumerate(('开发刺激','新刺激与长阶跃','存档输入回放')):
        left=167+286*i
        rect(left,120,278,37,'#EDF2F6')
        label(left+139,145,name,19,ink,600)
        label(left+67,184,'25 μs',17,sub)
        label(left+210,184,'12.5 μs',17,sub)
    label(99,167,'房室数',18,ink,600)
    label(1145,148,'总通过数',18,ink,600)
    label(1145,181,'两档步长合计',16,sub)
    for i,(m,r) in enumerate(items):
        y=200+73*i
        label(100,y+39,r['cv'],24,ink,600)
        d=json.loads((root/m/'confirmation.json').read_text())['pairs']
        for j,bank in enumerate(('dev','challenge','archive')):
            for z,dt in enumerate((.025,.0125)):
                row=d[f'{bank}_{dt}_{m}']
                ok=row['passed']
                bg,fg=('#DEF3ED','#116455') if ok else ('#FCE8D9','#913B13')
                xx=167+286*j+143*z
                rect(xx,y,135,65,bg)
                label(xx+67,y+28,f"{row['n_passed']} / {row['n']}",20,fg,650)
                difference=round(1000*row['maxima']['max_detector_tick_time_error_ms'],3)
                extra=' *' if sum(row['count_mismatch_cases_sites'].values()) else ''
                label(xx+67,y+52,f'{difference:g} μs'+extra,16,fg)
        label(1145,y+29,f"{r['n_passed']} / 470",22,ink,650)
        label(1145,y+53,'全部通过' if r['passed'] else '未通过',17,'#116455' if r['passed'] else '#913B13',600)
    label(44,598,'绿色表示全部通过。橙色表示至少一项超限。轴突到达时差上限为 50 μs，另核对脉冲数、波形、静默电压与四爪钙积分。',17,sub,400,'start')
    label(44,631,'* 该组存在多发事件。时差只在事件数相同的序列上计算。存档输入来自 15 个 GrC 的 10 次记录，均做短窗开放环重放。',17,sub,400,'start')
    label(44,664,'60 室和 61 室属于首轮结果后的追加比较，沿用既有刺激。以上结果限于单细胞对照。',17,sub,400,'start')
    return '\n'.join(fig+['</g></svg>'])+'\n'


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,default=Path(__file__).resolve().parent/'results')
    root=cli.parse_args().root
    (root/'overview.svg').write_text(draw(root),encoding='utf8')
