"""Fresh common warm starts, arm-specific Adam resets, resumable in-arm checkpoints."""
import io
import json
import math
import time
import numpy as np
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import torch
import fbr_model as m


def jsonbytes(data):
    return (json.dumps(data,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def atomic(path,buf):
    path.parent.mkdir(parents=True,exist_ok=True)
    stage = path.with_name(path.name+'.part')
    stage.write_bytes(buf)
    stage.replace(path)


def put(path,obj):
    atomic(path,jsonbytes(obj))


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def signature(data):
    return m.SHA(jsonbytes(data))


def fingerprint(g,w):
    return m.SHA(g.tobytes()+w.tobytes())


def sync(device):
    if torch.device(device).type=='cuda':
        torch.cuda.synchronize(device)


def configure(device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def data_device(phys,device):
    return m.tensor(np.vstack([a.reshape(-1,9) for a in phys]),device)


def fit(folder,key,physical,device,arm,seed,start,steps,emit,layout=m.SMALL):
    """Final NPZ is local only. A partial .pt keeps the optimizer and absolute step."""
    folder.mkdir(parents=True,exist_ok=True)
    result,done,cp = folder/'end.npz',folder/'fit.json',folder/'resume.pt'
    g,w = start
    origin = fingerprint(g,w)
    ident = signature([key,arm,seed,steps,origin,layout.describe()])
    if done.exists():
        info = read(done)
        with np.load(result,allow_pickle=False) as z:
            a,b = z['g'],z['w']
        m.require(info['identity']==ident and info['final']==fingerprint(a,b),'incompatible completed fit')
        return (a,b),info
    warm = arm=='warm'
    model = m.Model(g,w,device,arm=='F',layout)
    frozen = m.SHA(g[layout.off[layout.k]:].tobytes()+w[:,4:].tobytes())
    opt = torch.optim.Adam([{'params':[p for p in (model.detail,model.base) if p.requires_grad]},
                            {'params':[p for p in (model.wr,model.wb,model.bias) if p.requires_grad]}],
                            lr=.001,eps=1.e-8,foreach=False)
    uv = m.stream(seed,warm,steps,layout)
    uv_key = m.SHA(uv.tobytes())
    batches = m.tensor(uv,device)
    dims = m.constants(device,layout)
    obs = m.stencils(m.tensor(m.points(32,5304),device),dims)
    obs_x = m.target(physical,obs)
    begin,trace,elapsed = 0,[],0.
    if cp.is_file():
        state = torch.load(cp,map_location='cpu',weights_only=True)
        m.require(state['identity']==ident and state['uv']==uv_key,'resume fingerprint mismatch')
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['adam'])
        begin,trace,elapsed = state['step'],state['trace'],state['elapsed']
        m.require(0<begin<=steps and trace[-1]['step']==begin,'resume cursor')
        emit(f'{arm} resumed at {begin}/{steps}')
    if not trace:
        trace.append(dict(step=0,**m.diagnostic(model,obs,obs_x,arm)))
    if torch.device(device).type=='cuda':
        torch.cuda.reset_peak_memory_stats(device)
    sync(device)
    mark = time.perf_counter()
    report = mark
    for i in range(begin,steps):
        opt.zero_grad(set_to_none=True)
        st = m.stencils(batches[i],dims)
        x = m.target(physical,st)
        y,h = model(st,arm=='G')
        loss = m.losses(y,h,x,arm)
        loss.backward()
        ratio = .5+.5*math.cos(math.pi*i/(steps if warm else max(1,steps-1)))
        for group,initial in zip(opt.param_groups,(.014,.009) if warm else (.002,.001)):
            group['lr'] = initial*((.07+.93*ratio) if warm else (.05+.95*ratio))
        opt.step()
        with torch.no_grad():
            model.detail.clamp_(-m.LIMIT,m.LIMIT)
            if arm!='F':
                model.base.clamp_(-m.LIMIT,m.LIMIT)
        s = i+1
        checkpoint = s in {steps//4,steps//2,steps*3//4,steps}
        if checkpoint or s%64==0 or time.perf_counter()-report>20:
            val = float(loss.detach().cpu())
            m.require(math.isfinite(val),f'non-finite loss {arm} step {s}')
            if checkpoint:
                trace.append(dict(step=s,loss_before=val,**m.diagnostic(model,obs,obs_x,arm)))
                elapsed += time.perf_counter()-mark
                temp = cp.with_suffix('.writing')
                torch.save(dict(model=model.state_dict(),adam=opt.state_dict(),identity=ident,
                                step=s,trace=trace,elapsed=elapsed,uv=uv_key),temp)
                temp.replace(cp)
                mark = time.perf_counter()
            emit(f'{arm} {s}/{steps} loss={val:.6g}')
            report = time.perf_counter()
    a,b = model.arrays()
    m.require(np.isfinite(a).all() and np.isfinite(b).all(),'invalid final state')
    fixed = m.SHA(a[layout.off[layout.k]:].tobytes()+b[:,4:].tobytes())
    if arm=='F':
        m.require(fixed==frozen,'frozen base changed')
    info = dict(identity=ident,arm=arm,initial=origin,final=fingerprint(a,b),steps=steps,
                uv=uv_key,base_initial=frozen,base_final=fixed,trace=trace,seconds=elapsed,
                peak_allocated=torch.cuda.max_memory_allocated(device) if torch.device(device).type=='cuda' else 0)
    payload = io.BytesIO()
    np.savez(payload,g=a,w=b)
    atomic(result,payload.getvalue())
    put(done,info)
    cp.unlink(missing_ok=True)
    return (a,b),info
