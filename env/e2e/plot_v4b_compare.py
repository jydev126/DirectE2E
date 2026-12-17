"""Draw paired V4-B minus V4 differences from v4b_compare.py with no plotting dependencies."""
import csv
from math import ceil
from pathlib import Path
from xml.sax.saxutils import escape

SRC = Path('eval_results/e2e/navsim_v4b_road_margin/paired_v4.csv')
OUT = Path('figure/e2e/navsim_epdms_navtest/v4b_vs_v4.svg')
INK, GRAY = '#152d42', '#486074'
COLORS = {'default': '#a85314', 'calibrated': '#006b83'}
PANELS = [
    ('navtest   /   PDMS', 'pdms', ['PDMS', 'NC', 'DAC', 'DDC', 'EP', 'TTC', 'Comfort']),
    ('navtest   /   EPDMS', 'epdms', ['EPDMS', 'NC', 'DAC', 'DDC', 'TLC', 'EP', 'TTC', 'LK', 'HC', 'EC']),
    ('navhard   /   原始帧', 'stage1', ['EPDMS', 'NC', 'DAC', 'DDC', 'TLC', 'EP', 'TTC', 'LK', 'HC', 'EC']),
    ('navhard   /   加权后继', 'stage2', ['EPDMS', 'NC', 'DAC', 'DDC', 'TLC', 'EP', 'TTC', 'LK', 'HC', 'EC']),
]


def draw(rows, out):
    data = {(r['scope'], r['metric'], r['method']): [float(r[k]) for k in ('lo', 'delta_pp', 'hi')]
            for r in rows if r['ref'] == 'v4'}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 860" width="1600" height="860">',
           '<rect width="1600" height="860" fill="#fff"/>',
           '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">']

    def label(x, y, text, size=17, color=INK, weight=400, align='start'):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{align}" '
                   f'font-size="{size}" font-weight="{weight}">{escape(text)}</text>')

    def line(x, y, x2, y2, color, width=1):
        svg.append(f'<path d="M{x} {y}L{x2} {y2}" stroke="{color}" stroke-width="{width}"/>')

    label(32, 49, 'V4-B 第 7 轮与 V4 第 8 轮的同场景分差', 32, weight=700)
    label(32, 86, '差值单位为百分点，正值表示 V4-B 得分更高。横线为按日志配对重采样的 95% 区间。', 19, GRAY)
    for i, (m, title) in enumerate([('default', '默认 0.20 m'), ('calibrated', '标定 0.00 m')]):
        x = 1150 + i*220
        line(x, 55, x+38, 55, COLORS[m], 3)
        svg.append(f'<circle cx="{x+19}" cy="55" r="6" fill="{COLORS[m]}"/>')
        label(x+50, 62, title, 20, COLORS[m], 600)
    for j, (title, scope, names) in enumerate(PANELS):
        x = 24+390*j
        center = x+201
        span = max(abs(z) for name in names for m in COLORS for z in data[scope, name, m])
        limit = max(1, ceil(span*2)/2)
        label(x+8, 145, title, 23, weight=600)
        line(x+8, 159, x+366, 159, '#bdcbd6')
        svg.append(f'<rect x="{x}" y="209" width="376" height="55" rx="6" fill="#edf4f8"/>')
        for sign in (-1, 0, 1):
            pos = center+sign*108
            line(pos, 202, pos, 211+len(names)*56, '#99aebb' if sign == 0 else '#e2ebf0')
            label(pos, 190, f'{sign*limit:+g}' if sign else '0', 16, GRAY, align='middle')
        for k, name in enumerate(names):
            y = 236+56*k
            label(x+8, y+6, name, 17, weight=600 if k == 0 else 400)
            for m, dy in zip(COLORS, (-11, 11)):
                low, value, high = data[scope, name, m]
                left, dot, right = [round(center+z*108/limit, 2) for z in (low, value, high)]
                line(left, y+dy, right, y+dy, COLORS[m], 2.5)
                svg.append(f'<circle cx="{dot}" cy="{y+dy}" r="5" fill="{COLORS[m]}"/>')
                label(x+370, y+dy+5, f'{value:+.2f}', 16, COLORS[m], 500, 'end')
    label(32, 648, 'navhard 双阶段总分差', 21, weight=600)
    for m, y in zip(COLORS, (690, 728)):
        lo, value, hi = data['scene', 'EPDMS', m]
        label(32, y, ('默认' if m == 'default' else '标定')+f'    {value:+.3f}   [{lo:+.3f}, {hi:+.3f}]', 19, COLORS[m], 600)
    line(32, 788, 1568, 788, '#bdcbd6')
    label(32, 826, '各列刻度不同。navtest 含 136 份日志、12,146 帧。navhard 含 76 份日志、225 个双帧场景，按每条链的两阶段得分乘积汇总。', 18, GRAY)
    svg.append('</g></svg>')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(svg)+'\n')


if __name__ == '__main__':
    with SRC.open() as stream:
        draw(csv.DictReader(stream), OUT)
