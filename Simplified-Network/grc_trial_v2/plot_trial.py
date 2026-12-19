"""Plot one calibrated GrC development trial without resampling the waveforms.

Example: python -B plot_trial.py --raw results/raw --model taperKxM --out results/trial.svg
Supply the real candidate name in place of taperKxM. The 35-CV truncation
can live in an earlier output folder. Every trace requires its sidecar JSON.
"""
import argparse
from html import escape
from pathlib import Path

import numpy as np

from compare import GATES, OUT, crossings, read

DT = GATES['nominal_dt_ms']
KEY = f'dev_{DT}_'
INK, CUT, NEW = '#163255', '#c85024', '#007c70'
GREY, GRID, PALE = '#455f73', '#dce5eb', '#e2f4ef'
COLORS = (INK, CUT, NEW)


def inputs(raw, cut, model):
    """Use the same trace checks and interpolated crossings as compare.py."""
    files = (raw / (KEY + 'ref.npy'), cut, raw / (KEY + model + '.npy'))
    traces = [read(f.parent, f.stem) for f in files]
    ref = traces[0][0]
    if ref['n_cv'] != 64 or traces[1][0]['n_cv'] != 35 or ref['dt_ms'] != DT:
        raise ValueError('Expected the 64-CV reference and the 35-CV cut21 trial')
    i, = [j for j, case in enumerate(ref['cases']) if case['name'] == 'step10']
    if ref['cases'][i]['clamp'] != [[10, 90, 10]]:
        raise ValueError('The step10 protocol has changed')
    soma, pf, peaks = [], [], []
    for (meta, v), expected in zip(traces, ('ref', 'cut21', model)):
        if meta['model'] != expected:
            raise ValueError(f'Unexpected model for {expected}')
        for field in ('input_sha256', 'cases', 'dt_ms', 'duration_ms', 'labels',
                      'device', 'braincell', 'jax'):
            if meta[field] != ref[field]:
                raise ValueError(f'Unpaired {field} for {expected}')
        # The direct cut21 file is from the small bank alone. The confirmation
        # run includes unrelated, electrically isolated cases in the same scan.
        if (meta.get('joint_banks') == ref.get('joint_banks')
                and meta['receptor_rows'] != ref['receptor_rows']):
            raise ValueError('Different receptor rows within a common batch')
        y = np.asarray(v[:, i])[:, [meta['labels'].index(s) for s in ('soma', 'pf250')]]
        if not np.isfinite(y).all():
            raise ValueError(f'Nonfinite step10 voltage for {expected}')
        (_, ts), (_, tp) = crossings(y, DT, GATES['threshold_mV'])
        if len(ts) != 3 or len(tp) != 3:
            raise ValueError(f'{expected} has {len(ts)} somatic and {len(tp)} PF250 '
                             'events. Cannot plot a matched three-spike sequence.')
        soma.append(y[:, 0])
        peaks.append(ts[-1])
        pf.append(tp)
    times = np.arange(len(soma[0])) * DT
    zoom = (int(np.floor(min(peaks))) - 1, int(np.ceil(max(peaks))) + 2)
    delta = np.array(pf[1:]) - pf[0]
    return times, soma, zoom, delta, traces[-1][0]['n_cv']


def signed(value):
    text = f'{value:+.3f}'
    return ('0.000' if text in ('-0.000', '+0.000') else text).replace('-', '−')


def draw(raw, cut, model):
    t, soma, zoom, delta, ncv = inputs(raw, cut, model)
    tol = GATES['max_event_error_ms']
    title = '颗粒细胞房室简化后的放电时序'
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="820" '
           'viewBox="0 0 1320 820" role="img" aria-labelledby="title desc">',
           f'<title id="title">{title}</title>',
           f'<desc id="desc">10 pA 阶跃下，64 室参照、35 室截断和 {ncv} 室候选'
           f' {escape(model)} 的胞体波形及平行纤维 250 微米处的事件时差。</desc>',
           '<rect width="1320" height="820" fill="white"/>',
           '<g font-family="Arial, Microsoft YaHei, Noto Sans CJK SC, sans-serif">']

    def label(x, y, txt, size=17, color=GREY, anchor='start', weight=400):
        svg.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" '
                   f'font-size="{size}" font-weight="{weight}" fill="{color}">'
                   f'{escape(str(txt))}</text>')

    def line(x, y, a, b, color=GRID, width=1, dash='none'):
        svg.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{a:.2f}" y2="{b:.2f}" '
                   f'stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')

    def box(x, y, w, h, color):
        svg.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
                   f'fill="{color}"/>')

    def heading(x, y, tag, name):
        label(x, y, tag, 22, NEW, weight=700)
        label(x + 32, y, name, 22, INK, weight=700)

    label(44, 53, title, 34, INK, weight=700)
    label(45, 88, f'calibrated_v1   /   {model}   ·   开发集单细胞对照   ·   步长 {DT} ms', 17)
    styles = ((4.6, 'none'), (2.5, 'none'), (2.9, '7 4'))
    for x, text, color, (w, dash) in zip(
            (706, 904, 1100), ('64 室参照', '35 室截断', f'{ncv} 室候选'), COLORS, styles):
        line(x, 59, x+42, 59, color, w, dash)
        label(x+53, 65, text, 19, color, weight=600)
    line(44, 111, 1276, 111)
    heading(44, 150, 'A', '胞体膜电位（mV）')
    label(1275, 149, '灰色竖带标示下方放大区', anchor='end')

    def voltage(x, y, width, height, start, end, step, full=False):
        def X(ms):
            return x + width * (ms - start) / (end - start)

        def Y(mv):
            return y + height * (40 - mv) / 120

        if full:
            box(X(zoom[0]), y, X(zoom[1])-X(zoom[0]), height, '#e8eef4')
            line(X(10), y+4, X(100), y+4, '#8398a8', 2)
            for at in (10, 100):
                line(X(at), y+1, X(at), y+10, '#8398a8', 2)
            label(X(55), y-5, '10 pA 阶跃   ·   10 至 100 ms', 16, anchor='middle')
        for mv in (30, 0, -30, -60):
            line(x, Y(mv), x+width, Y(mv))
            label(x-14, Y(mv)+5, str(mv).replace('-', '−'), 16, anchor='end')
        line(x, y+height, x+width, y+height, GREY)
        for ms in range(start, end+1, step):
            line(X(ms), y+height, X(ms), y+height+6, GREY)
            label(X(ms), y+height+25, ms, 16, anchor='middle')
        label(x+width/2, y+height+53, '时间（ms）', 17, anchor='middle')
        keep = (t >= start) & (t <= end)
        for mv, color, (w, dash) in zip(soma, COLORS, styles):
            points = ' '.join(f'{a:.2f},{b:.2f}' for a, b in zip(X(t[keep]), Y(mv[keep])))
            svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" '
                       f'stroke-width="{w}" stroke-dasharray="{dash}" stroke-linejoin="round"/>')

    voltage(102, 185, 1152, 189, 0, int(t[-1]), 20, full=True)
    line(44, 448, 1276, 448)
    heading(44, 487, 'B', '胞体第三次放电放大（mV）')
    heading(663, 487, 'C', '平行纤维 250 μm 处的同序事件时差（ms）')
    voltage(102, 526, 478, 162, *zoom, step=max(1, (zoom[1]-zoom[0])//6))
    line(625, 469, 625, 740)

    left, right = 757, 1054
    lo = min(-3, int(np.floor(delta.min() - 0.1)))
    hi = max(0.35, float(delta.max()) + 0.15)

    def at_ms(v):
        return left + (right - left) * (v - lo) / (hi - lo)

    label(1150, 526, '截断', 17, CUT, 'end', 600)
    label(1260, 526, '候选', 17, NEW, 'end', 600)
    box(at_ms(-tol), 537, at_ms(tol)-at_ms(-tol), 151, PALE)
    stride = max(1, int(np.ceil((hi-lo)/4)))
    for tick in range(int(np.ceil(lo/stride))*stride, int(hi)+1, stride):
        line(at_ms(tick), 537, at_ms(tick), 688, GREY if tick == 0 else GRID)
        label(at_ms(tick), 713, str(tick).replace('-', '−'), 16, anchor='middle')
    for j, center in enumerate((563, 612, 661)):
        label(663, center+5, f'第 {j+1} 次', 17, INK)
        for val, color, offset, col in zip(delta[:, j], (CUT, NEW), (-7, 7), (1150, 1260)):
            xx = at_ms(val)
            line(at_ms(0), center+offset, xx, center+offset, color, 2)
            if color == CUT:
                box(xx-4.5, center+offset-4.5, 9, 9, color)
            else:
                svg.append(f'<circle cx="{xx:.2f}" cy="{center+offset}" r="5" fill="{color}"/>')
            label(col, center+6, signed(val), 18, color, 'end', 600)
    line(left, 688, right, 688, GREY)
    label((left+right)/2, 741, '相对 64 室参照的时差（ms）', 17, anchor='middle')
    line(44, 763, 1276, 763)
    threshold = str(GATES['threshold_mV']).replace('-', '−')
    label(44, 797, f'事件按 {threshold} mV 上穿线性插值。负值表示提前。'
          f'浅绿色区域表示时差绝对值不超过 {tol} ms。', 17)
    label(1276, 797, '单条件示例，完整验收见逐条件统计。', 16, GREY, 'end')
    svg.append('</g></svg>')
    return '\n'.join(svg) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=OUT/'raw')
    parser.add_argument('--cut', type=Path, default=OUT/'raw'/(KEY+'cut21.npy'))
    parser.add_argument('--model', required=True)
    parser.add_argument('--out', type=Path, default=OUT/'trial.svg')
    opts = parser.parse_args()
    svg = draw(opts.raw, opts.cut, opts.model)
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    opts.out.write_text(svg, encoding='utf-8')
    print(opts.out)
