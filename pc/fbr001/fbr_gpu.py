"""Godot 4.7.2 Vulkan readback. This is a correctness probe, not a speed benchmark."""
from pathlib import Path
import os
import subprocess
import shutil
import numpy as np
from fbr_model import PC, SMALL, SHA, require, post, points
from fbr_fit import atomic, read, put
from fbr_codec import endpoints, interpolate, from_payload

PROBE = PC/'exp021b/probe.gd'
ENGINE = '4.7.2.stable.official.ed1daf0bf'
TEMPLATE = r"""#version 450
layout(local_size_x=64) in;
layout(set=0,binding=0) uniform sampler2D features;
layout(set=0,binding=2,std430) readonly buffer Weights { float w[]; };
layout(set=0,binding=3,std430) readonly buffer Points { vec4 pts[]; };
layout(set=0,binding=4,std430) writeonly buffer Values { float y[]; };
vec4 read4(vec2 uv,float lod) {
    return (textureLod(features, uv, lod)-0.5)*(255.0/256.0);
}
void main() {
    uint id=gl_GlobalInvocationID.x;
    vec2 uv=pts[id].xy;
    float lod=clamp(pts[id].z,0.0,LAST);
    vec4 b=read4(uv,max(lod,SPLIT));
    vec4 r=vec4(0.0);
    if(lod<SPLIT) r=read4(uv,min(lod,DETAIL))*clamp(SPLIT-lod,0.0,1.0);
    float v[9];
    for(int j=0;j<9;++j){
        int k=9*j;
        v[j]=dot(r,vec4(w[k],w[k+1],w[k+2],w[k+3]))
                      +dot(b,vec4(w[k+4],w[k+5],w[k+6],w[k+7]))+w[k+8];
    }
    // w=0 is the raw correctness check. Historical comparisons need the actual GPU post.
    if(pts[id].w>0.5) {
        for(int j=0;j<9;++j) v[j]=clamp(v[j],0.0,1.0);
        vec3 n=vec3(v[3],v[4],v[5])*2.0-1.0;
        n=.5+.5*n/max(length(n),1.e-6);
        v[3]=n.x; v[4]=n.y; v[5]=n.z;
    }
    for(int j=0;j<9;++j) y[9u*id+uint(j)]=v[j];
}
"""


def shader(layout):
    return (TEMPLATE.replace('LAST',str(float(layout.last))).replace('SPLIT',str(float(layout.k)))
            .replace('DETAIL',str(float(layout.k-1))))


def executable(arg):
    base = Path(os.environ.get('LOCALAPPDATA','.'))/'LFNTC/exp021a/tools'
    path = arg or next(base.rglob('Godot_v4.7.2-stable_win64_console.exe'),None) or shutil.which('godot')
    require(path and Path(path).is_file(),'provide --godot <4.7.2 console exe>')
    version = subprocess.check_output([str(path),'--version'],timeout=40,text=True).strip()
    require(version==ENGINE,'unexpected Godot version: '+version)
    return Path(path).resolve()


def inputs(layout=SMALL):
    reg = points(16,5310)
    v = np.arange(32,dtype='f4')/32
    zeros = np.zeros_like(v)
    wrap = np.vstack([np.stack(pair,1) for pair in [(zeros,v),(v,zeros+1),(v-1,v+1),(v+1,v-1)]])
    uv = np.concatenate((reg,wrap))
    lods = np.r_[np.arange(layout.rows)/8,layout.k-1/4096,layout.k+1/4096]
    pts = np.zeros((len(lods),len(uv),4),'<f4')
    pts[:,:,:2] = uv
    pts[:,:,2] = lods[:,None]
    # Same UV/lod request as a uniform dispatch, with branches changing every lane.
    k = layout.k*8
    ix = np.resize([4,12,k-12,k-4,k,k+4,k+20,layout.rows-1],len(uv))
    mixed = pts[ix,np.arange(len(uv))]
    return uv,lods,np.vstack((pts.reshape(-1,4),mixed)),ix


def check(out,ref,ix):
    require(out.shape[0]==ref.size+ref.shape[1]*9 and np.isfinite(out).all(),'invalid Vulkan output')
    all_rows = out.reshape(-1,len(ix),9)
    diff = float(abs(all_rows[-1]-all_rows[ix,np.arange(len(ix))]).max())
    require(diff<1e-4,'mixed lanes mismatch')
    stats = dict(mixed_max=diff)
    for name,p,q in [('raw',all_rows[:-1],ref),('post',post(all_rows[:-1]),post(ref))]:
        for tag,sl in [('regular',slice(None,256)),('wrap',slice(256,None))]:
            d = np.abs(p[:,sl]-q[:,sl])
            arr = np.column_stack((d.mean((1,2)),np.percentile(d,99,axis=(1,2)),d.max((1,2))))
            require(arr[:,0].max()<=.005 and arr[:,1].max()<=.025,
                    f'{tag} {name} readback error (MAE, p99, max) {arr.max(0)}')
            stats[name+'_'+tag] = arr.tolist()
    return stats


def run(exe, folder, payload, production, layout=SMALL, history=None):
    SIDE,DIMS,CHAIN = layout.side,layout.dims,layout.chain
    SHADER = shader(layout)
    folder = folder.resolve()
    folder.mkdir(parents=True,exist_ok=True)
    uv,lods,pts,ix = inputs(layout)
    regular = len(pts)
    if history is not None:
        pts = np.vstack((pts,history.pts))
    g,w = from_payload(payload,layout)
    ref = interpolate(endpoints(g,w,uv,layout),lods)
    atomic(folder/'project.godot',b'config_version=5\n[application]\nconfig/name="FBRProbe"\n')
    atomic(folder/'chain.bc7',payload[:CHAIN])
    atomic(folder/'head.f16',payload[CHAIN:])
    atomic(folder/'pts.f32',pts.tobytes())
    for name in ('result.json','values.f32'):
        (folder/name).unlink(missing_ok=True)
    put(folder/'req.json',dict(out=folder.as_posix(),shader=SHADER,
        chains=[dict(file=(folder/'chain.bc7').as_posix(),side=SIDE,mips=len(DIMS))],
        weights=(folder/'head.f16').as_posix(),points=(folder/'pts.f32').as_posix()))
    log = folder/'godot.log'
    cmd = [str(exe),'--path',str(folder),'--rendering-driver','vulkan','--rendering-method',
           'forward_plus','--audio-driver','Dummy','--script',str(PROBE),'--',str(folder/'req.json')]
    with log.open('wb') as file:
        cp = subprocess.run(cmd,stdout=file,stderr=subprocess.STDOUT,timeout=150)
    require(cp.returncode==0 and (folder/'result.json').is_file() and
            'ERROR:' not in log.read_text('utf8',errors='replace'),f'Godot failed, inspect {log}')
    info = read(folder/'result.json')
    require(info['driver'].lower()=='vulkan' and info['method']=='forward_plus'
            and info['layout']==[[SIDE,len(DIMS),CHAIN]] and info['probes']==len(pts)
            and (not production or '5060 ti' in info['gpu'].lower()),'wrong Vulkan binding/device')
    out = np.fromfile(folder/'values.f32','<f4').astype(float)
    require(len(out)==9*len(pts),'GPU output length')
    historical = history.measure(out[regular*9:],g,w,layout) if history else None
    return dict(historical=historical,device=info,byte_sha=SHA(payload),shader=SHA(SHADER.encode()),lods=lods.tolist(),
                **check(out[:regular*9],ref,ix))
