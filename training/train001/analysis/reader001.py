"""Build the offline report. Requires pandoc and the tables created by report001.py."""
import csv
import json
from pathlib import Path
import posixpath
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main(output):
    figures = HERE/'pilot'
    body = subprocess.check_output(['pandoc','-f','gfm','-t','html5','--wrap=none',
                                    str(HERE.parent/'REPORT.md')],encoding='utf8')
    body = body.replace('<table>','<div class="table"><table>').replace('</table>','</table></div>')
    base = 'https://github.com/L1nkkkk/ntc_learning/'
    def link(m):
        path = m[1]
        kind = 'tree' if path.endswith('/') else 'blob'
        target = posixpath.normpath('training/train001/'+path)
        return f'href="{base}{kind}/training/{target}"'
    body = re.sub(r'href="(?!https?://)([^"]+)"',link,body)
    def art(m):
        if m[1]=='lod':
            return '@@EXPLORER@@'
        return '<figure>'+(figures/(m[1]+'.svg')).read_text('utf8')+'</figure>'
    body = re.sub(r'<p><img src="analysis/pilot/(\w+)\.svg"[^>]*></p>',art,body)
    if body.count('@@EXPLORER@@')!=1 or '<img ' in body:
        raise ValueError('Check pandoc figure output')
    with (figures/'lod.csv').open(encoding='utf8') as f:
        curves = {}
        for row in csv.DictReader(f):
            if row['domain']=='held':
                curves.setdefault(row['recipe'],[]).append([float(row['G2']),float(row['B0'])])
    assert sorted(curves)==['R1','R2','S1','S2'] and all(len(v)==41 for v in curves.values())
    template = (HERE/'viewer001.html.in').read_text('utf8')
    start,end = body.split('@@EXPLORER@@')
    page = template.replace('@@START@@',start).replace('@@END@@',end).replace('@@DATA@@',json.dumps(curves))
    output.write_text(page,encoding='utf8',newline='\n')


if __name__=='__main__':
    main(Path(sys.argv[1]))
