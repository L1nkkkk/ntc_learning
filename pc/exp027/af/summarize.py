"""Validate probe completeness and report unmodified phase contrast and leakage."""
import csv, math, sys, json
from pathlib import Path
root=Path(__file__).resolve().parent
paths="lod_af1 grad_af1 scaled_af4 clamped_af4 view_scaled_af4 view_original_af4 clamped_original_af4 manual2_af1".split()
angles=[0]*7+[45,90]
ratios=[1,2,3,4,6,8,16,4,4]
def results(root):
 samples={}
 with (root/'samples.csv').open(encoding='utf-8') as f:
  for r in csv.DictReader(f):
   key=r['path'],int(r['k']),int(r['pattern']),int(r['phase'])
   if key in samples:raise ValueError(key)
   samples[key]=[float(r[i]) for i in ['red','x_stripe','y_stripe']]
 if len(samples)!=8*6*9*16:raise ValueError(len(samples))
 for name in paths:
  for k in range(6):
   for p in range(9):
    phase=[samples[name,k,p,j] for j in range(16)]
    if not all(math.isfinite(v) and -0.001<=v<=1.001 for row in phase for v in row):raise ValueError(phase)
    if name=='lod_af1' and any(abs(r-1)>.001 or abs(x-float(bool(i&2)))>.001 or abs(y-float(bool(i&8)))>.001 for i,(r,x,y) in enumerate(phase)):raise ValueError('LOD control')
    r,x,y=zip(*phase)
    yield [name,k,p,ratios[p],angles[p],1-min(r),max(x)-min(x),max(y)-min(y)]
if __name__=='__main__':
 dst=Path(sys.argv[1]) if len(sys.argv)>1 else root
 rows=list(results(dst))
 with (dst/'summary.csv').open('w',newline='') as f:
  w=csv.writer(f,lineterminator='\n')
  w.writerow(['path','level','pattern','ratio','angle_deg','max_leak','x_contrast','y_contrast'])
  for row in rows:w.writerow(row[:5]+[round(n,7) for n in row[5:]])
 print((dst/'device.json').read_text())
 for name in paths:
  pts=[r for r in rows if r[0]==name]
  print('%-25s leak > .01: %2d/54, at ratio <= 4: %d/36; max: %.4f'%(name,sum(r[5]>.01 for r in pts),sum(r[5]>.01 and r[3]<=4 for r in pts),max(r[5] for r in pts)))
  print('  k=1, major X, ratio 4 / 8 / 16: (leak, X and Y contrast)',[tuple(round(t,4) for t in r[5:]) for r in pts if r[1]==1 and r[2] in [3,5,6]])
