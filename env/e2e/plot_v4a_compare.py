"""Paired log intervals from v4a_compare.py. No simulator or model required."""
import csv
from math import ceil
from pathlib import Path

SRC = Path('eval_results/e2e/navsim_v4a_bnfix_frozen/paired_v4.csv')
OUT = Path('figure/e2e/navsim_epdms_navtest/v4a_vs_v4.svg')
INK, GRAY = '#193249', '#536b7e'


def draw(rows):
    data = {(r['scope'], r['metric']): tuple(float(r[k]) for k in ('lo', 'delta_pp', 'hi'))
            for r in rows if r['delta_pp']}
    chart = ['<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="830" viewBox="0 0 1320 830">',
             '<rect width="1320" height="830" fill="white"/>',
             '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">']

    def text(x, y, value, size=17, color=INK, weight=400, anchor='start'):
        chart.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                     f'font-weight="{weight}" text-anchor="{anchor}">{value}</text>')

    text(36, 49, 'V4-A 第 9 轮相对 V4 第 8 轮的分差', 31, weight=700)
    text(36, 84, '单位为百分点。正值表示 V4-A 得分更高。横线为按日志配对自举的 95% 区间，各图刻度独立。', 19, GRAY)
    speed = [('全部帧', ''), ('低于 0.5', '_lt0.5'), ('0.5 至不足 5', '_0.5-5'),
             ('5 至不足 10', '_5-10'), ('10 至不足 12', '_10-12'), ('至少 12', '_ge12')]
    panels = []
    for scope in ('pdms', 'epdms'):
        panels.append(('navtest  /  '+scope.upper()+'  ·  起点速度（m/s）',
                       [(label, data[scope+suffix, scope.upper()]) for label, suffix in speed]))
    panels.append(('navhard  /  阶段与后继偏移（m）', [
        (label, data[s, 'EPDMS']) for label, s in [('双阶段', 'scene'), ('第一阶段', 'stage1'),
        ('加权第二阶段', 'stage2'), ('等权  低于 0.5', 'stage2_small'),
        ('等权  0.5 至不足 1', 'stage2_mid'), ('等权  至少 1', 'stage2_large')]]))
    panels.append(('navhard  /  加权第二阶段分项', [
        (label, data['stage2', code]) for label, code in [('无责任碰撞', 'NC'), ('道路合规', 'DAC'),
        ('进度', 'EP'), ('碰撞时间', 'TTC'), ('车道保持', 'LK'), ('跨帧舒适度', 'EC')]]))
    for j, (title, points) in enumerate(panels):
        x, y = 36+j%2*644, 139+j//2*335
        text(x, y, title, 21, weight=600)
        limit = max(1, ceil(max(abs(z) for _, v in points for z in v)))
        for sign in (-1, 0, 1):
            pos = x+289+sign*120
            chart.append(f'<path d="M{pos} {y+40}v231" stroke="{GRAY if not sign else "#dae4eb"}"/>')
            text(pos, y+30, f'{sign*limit:+}' if sign else '0', 15, GRAY, anchor='middle')
        for i, (label, (lo, delta, hi)) in enumerate(points):
            cy = y+61+38*i
            color = '#0a706b' if lo > 0 else '#b34b1a' if hi < 0 else GRAY
            left, dot, right = [x+289+120*z/limit for z in (lo, delta, hi)]
            text(x, cy+5, label)
            chart.append(f'<path d="M{left} {cy}H{right}" stroke="{color}" stroke-width="3"/>')
            chart.append(f'<circle cx="{dot}" cy="{cy}" r="5" fill="{color}"/>')
            text(x+600, cy+5, f'{delta:+.2f}  [{lo:+.2f}, {hi:+.2f}]', 15, color, 500, 'end')
    text(36, 804, 'navtest 共 136 个日志、12,146 帧。navhard 共 76 个日志、225 个双帧场景。等权切片只用于诊断。', 17, GRAY)
    chart.append('</g></svg>')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text('\n'.join(chart)+'\n')


if __name__ == '__main__':
    with SRC.open() as stream:
        draw(csv.DictReader(stream))
