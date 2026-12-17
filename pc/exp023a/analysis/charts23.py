"""Portable charts for EXP-023A. Only aggregate or scalar per-frame measurements."""
import json
from math import log10
from pathlib import Path


def lod_figure(rows):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 424" width="1040" height="424" role="img">',
             '<title>EXP-023A | 原尺寸双链与单链，以及 256² 同尺寸单链对照</title>',
             '<desc>FR 下单链在高 LOD 持续下降，256² 的联合训练对照没有同样的下降。</desc>',
             '<rect width="1040" height="424" fill="#f7fafb" rx="16"/>',
             '<g font-family="system-ui, sans-serif" font-size="15" fill="#263c48">']

    def label(x, y, text, extra=''):
        parts.append(f'<text x="{x}" y="{y}" {extra}>{text}</text>')

    def line(x1, y1, x2, y2, col='#d9e4e8', sw=1):
        parts.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{col}" stroke-width="{sw}"/>')

    panels = [
        ('原尺寸  ·  同一套投影方法', 'native',
         [('B0', 'FR', '双链 B0 · FR', '#1b5faa'), ('G2', 'FR', '单链 G2 · FR', '#be461b')]),
        ('256²  ·  同一套单链架构', '256',
         [('G2', 'B2', '联合训练 B2', '#087764'), ('G2', 'FR', '重新投影 FR', '#be461b')])]
    for k, (title, size, series) in enumerate(panels):
        left = 61+k*511
        label(left, 36, title, 'font-size="20" font-weight="650"')
        for y in range(20, 49, 4):
            pos = 363-(y-20)*9
            label(left-10, pos+5, str(y), 'text-anchor="end"')
            line(left, pos, left+420, pos)
        for x in range(6):
            pos = left+84*x
            line(pos, 111, pos, 363, '#e1e9ed')
            label(pos, 387, str(x), 'text-anchor="middle"')
        label(left, 99, 'PSNR (dB)', 'fill="#526875" font-size="13"')
        label(left+210, 411, 'LOD', 'text-anchor="middle"')
        for j, (arch, arm, name, color) in enumerate(series):
            x = left+204*j
            line(x, 65, x+26, 65, color, 4)
            label(x+36, 70, name)
            xy = [(left+84*r['lod'], 363-(r['vulkan_db']-20)*9)
                  for r in rows if (r['size'], r['arch'], r['arm']) == (size, arch, arm)]
            points = ' '.join(f'{x:.1f},{y:.2f}' for x,y in xy)
            parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" '
                         'stroke-linejoin="round" stroke-width="3.4"/>')
            for x, y in xy[::8]:
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.2f}" r="4.3" fill="{color}"/>')
    return '\n'.join(parts + ['</g></svg>', ''])


def viewer(tables, clips):
    keep = ('scene', 'summary', 'quality', 'coverage', 'profiles', 'lod', 'stages', 'attributes')
    data = {k: tables[k] for k in keep}
    data['frames'] = {t: {k: [-10*log10(max(1e-12, f['target_mse'])) for f in r['frames']]
                          for k, r in arms.items() if 'frames' in r and not k.endswith('_old')}
                      for t, arms in clips.items()}

    def compact(value):
        if isinstance(value, dict):
            return {k: compact(v) for k, v in value.items()}
        if isinstance(value, list):
            return [compact(v) for v in value]
        return round(value, 6) if isinstance(value, float) else value

    text = json.dumps(compact(data), ensure_ascii=True, allow_nan=False, separators=(',', ':'))
    template = Path(__file__).with_name('viewer23.html.in').read_text(encoding='utf-8')
    return template.replace('__DATA23__', text.replace('<', r'\u003c'))
