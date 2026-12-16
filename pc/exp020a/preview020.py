"""Export one lossless A/B player from an already completed, local EXP-020A job."""
import argparse
import base64
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def player(title,labels,arrays,fps):
    frames,h,w,c = arrays[0].shape
    if any(a.dtype!=np.uint8 or a.shape!=(frames,h,w,3) for a in arrays):
        raise ValueError('Incompatible RGB8 sequence')
    encoded = [base64.b64encode(a.tobytes()).decode('ascii') for a in arrays]
    template = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>EXP-020A · A/B</title><style>
body{background:#141819;color:#ebefed;max-width:1160px;margin:4vh auto;padding:12px;font:15px system-ui}
main{display:flex;gap:6px;text-align:center;justify-content:center;margin:24px 0}section{flex:1;min-width:0}
canvas{display:block;width:min(100%,var(--width));margin:8px auto;image-rendering:pixelated}
input{width:100%;accent-color:#a3e2cd}button{background:#283435;color:white;border:1px solid #607575;padding:8px;border-radius:6px;margin:4px}small{color:#acdbce}</style>
<small>EXP-020A　/　本机渲染</small><h2 id="title"></h2>
<main></main><input aria-label="帧" type=range min=0 value=0><p></p>
<button id="play">播放 / 暂停</button><button id="size">1× / 2×</button><button id="show">揭晓</button>
<script>
const [title,labels,w,h,n,hz,encoded]=DATA;
const data=encoded.map(s=>atob(s)), order=Math.random()<.5?[0,2,1]:[0,1,2];
document.querySelector('#title').textContent=title;
const slider=document.querySelector('input');slider.max=n-1;
const panes=order.map((i,j)=>{
 const s=document.createElement('section');
 s.innerHTML='<span>'+['超采样参考','A','B'][j]+'</span><canvas></canvas>';
 document.querySelector('main').append(s);const c=s.lastChild;c.width=w;c.height=h;
 return [c.getContext('2d'),new ImageData(w,h),data[i]];
});
let index=0,dir=1,run=false,scale=1;
function zoom(){document.body.style.setProperty('--width',w*scale/devicePixelRatio+'px')}
function draw(){
 slider.value=index;
 document.querySelector('p').textContent=(index+1)+' / '+n+'　·　'+hz+' fps';
 for(const [ctx,p,x] of panes){
  for(let i=0,k=index*w*h*3;i<p.data.length;i+=4){
   p.data[i]=x.charCodeAt(k++);p.data[i+1]=x.charCodeAt(k++);p.data[i+2]=x.charCodeAt(k++);p.data[i+3]=255;
  }
  ctx.putImageData(p,0,0)
 }
}
slider.oninput=()=>{run=false;index=+slider.value;draw()};
document.querySelector('#play').onclick=()=>run=!run;
document.querySelector('#size').onclick=()=>{scale=3-scale;zoom()};
document.querySelector('#show').onclick=()=>document.querySelectorAll('span').forEach((s,i)=>{if(i)s.textContent=['','A','B'][i]+' · '+labels[order[i]]});
zoom();draw();setInterval(()=>{if(!run)return;if(index==0)dir=1;if(index==n-1)dir=-1;index+=dir;draw()},1000/hz);
</script>"""
    return template.replace('=DATA;', '='+json.dumps([title,labels,w,h,frames,fps,encoded])+';')


def main():
    meta = json.loads((ROOT/'data/run.json').read_text(encoding='utf8'))
    o = meta['protocol']
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--material',choices=o['names'],default=o['names'][0])
    p.add_argument('--scene',choices=o['scenes'],default='push')
    p.add_argument('--pair',type=int,choices=range(1,len(o['pairs'])+1),default=1)
    p.add_argument('--taa',action='store_true')
    a = p.parse_args()
    pair = o['pairs'][a.pair-1]
    mode = 'taa' if a.taa else 'off'
    work = ROOT.parent/'runs/exp020a/full'/meta['session']/a.material
    images = []
    for arm in pair:
        with np.load(work/arm/(a.scene+'.npz'),allow_pickle=False) as z:
            if not images:
                images.append(z['reference'])
            elif not np.array_equal(images[0],z['reference']):
                raise ValueError('Inconsistent reference clips')
            images.append(z[mode])
    html = player(f'{a.material} · {a.scene} · TAA {mode}',['ref',*pair],images,o['fps'])
    path = work/f'{a.scene}-{a.pair}-{mode}.html'
    path.write_text(html,encoding='utf8')
    print(path)


if __name__=='__main__':
    main()
