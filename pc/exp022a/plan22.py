"""Protocol shared by the runner and the offline archive verifier."""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'exp021b'
sys.path[:0] = [str(OLD/'replay'), str(OLD)]
import run_b4 as old
from common21 import (MATS, TRACKS, ENGINE, PIN, DEST as ARCHIVE, WORK as CACHE,
                      Session, atomic, progress, read, require, save, serialized, sha)
import shader22 as sh

WORK = HERE.parent/'runs/exp022a'
DEST = HERE/'data'
PARENT = 'b64b340511ba4a7c6ff475305f9d970bb37c67e04c8a4f0acf48e0aa9c713128'
FILES = ('probes', 'quality', 'timings')
EXACT = sh.AF1[2:]


def digest(value):
    return sha(serialized(value))


def version():
    src = sorted(p for p in HERE.iterdir() if p.suffix in ('.py', '.gd') and not p.name.startswith('test_'))
    return digest(dict(base=old.revision(), code={p.name:sha(p.read_bytes().replace(b'\r\n', b'\n')) for p in src}))


def arch(arm):
    return 'B0' if arm == 'V0' else 'G2'


def schedule(arms, rounds):
    # Each forward/reverse pair balances precedence for every pair of arms.
    seq = list(arms)
    rows = []
    for i in range(rounds//2):
        k = (i*len(seq)//(rounds//2)) % len(seq)
        row = seq[k:] + seq[:k]
        rows.extend([row, row[::-1]])
    return rows


def protocol(smoke):
    af = {'1': ['pull'] if smoke else ['pull','pan','ground','glint'],
          '4': ['ground'] if smoke else ['ground','glint']}
    return dict(size=[160,96] if smoke else [2560,1440], frames=3 if smoke else 120,
                uv=128 if smoke else 4096, tracks=af, rounds=2 if smoke else 12,
                warm=3 if smoke else 60, warm_time=3 if smoke else 120, timed=4 if smoke else 300,
                rd_warm=1 if smoke else 8, rd_rounds=2 if smoke else 18,
                patterns=list(sh.PATTERNS), arms={'1':list(sh.AF1),'4':list(sh.AF4)},
                rd=list(sh.RD), video=None if smoke else 'cvvdp 0.5.7 standard_fhd 30fps',
                limits=dict(identical_mae=.005,identical_p99=.025,repeat=45,port=35,exact=50))


def planned(meta):
    p = meta['protocol']
    for af, tracks in p['tracks'].items():
        for track in tracks:
            yield int(af), track, p['arms'][af]


def orders(meta):
    p = meta['protocol']
    for af, arms in p['arms'].items():
        for i, row in enumerate(schedule(arms,p['rounds'])):
            for arm in row:
                yield int(af), i, arm


def scene_key(af, track):
    return f'af{af}-{track}'


def frame_arms(af, arms):
    controls = ['stock','repeat','imported'] if af == 1 else []
    return ['mask', *controls, 'reference', 'V1','repeat_g2', *[v for v in arms if v!='V1']]


def actual(name):
    return {'repeat':'stock', 'repeat_g2':'V1'}.get(name,name)


def target(name):
    return ('stock' if name in ('repeat','imported') else
            'V1' if name=='repeat_g2' else 'reference')


def scene_source(name, af):
    name = actual(name)
    if name == 'stock':
        return ''
    if name == 'mask':
        return sh.mask(af)
    if name in ('reference', 'imported'):
        return sh.base.spatial(name,af)
    return sh.spatial(name, af)


def layout(arm, grid):
    side = grid//64
    tail = [side,side,side.bit_length(),96]
    desc = dict(tex_c=tail, tex_n=tail, tex_m=tail,
                atlas=[grid,grid,grid.bit_length(),144])
    if arm=='V0':
        desc['coarse'] = [grid//2,grid//2,grid.bit_length()-1,144]
    return desc


def spirv_stats(blob):
    """Count half arithmetic in the module, not just an FP16 storage declaration."""
    words = np.frombuffer(blob,dtype='<u4').tolist()
    require(words[:1]==[0x07230203] and len(words)>5,'Bad SPIR-V header')
    types, count, index = set(), 0, 5
    while index<len(words):
        length, code = divmod(words[index],65536)
        require(0 < length <= len(words)-index, 'Bad SPIR-V length')
        args = words[index+1:index+length]
        if (code==22 and args[1]==16) or (code==23 and args[1] in types):
            types.add(args[0])
        if code in (129,131,133,142,148) and args[0] in types:
            count += 1
        index += length
    return dict(sha=sha(blob),half_ops=count)


def summary(out, ref):
    require(out.shape==ref.shape and out.shape[0]==41 and out.shape[-1]==9,'Probe shape')
    require(np.isfinite(out).all() and out.min()>=-1e-5 and out.max()<=1.00001,'Invalid probe')
    d = np.abs(out-ref)
    return [dict(lod=i/8,mae=float(e.mean()),p99=float(np.quantile(e,.99)),peak=float(e.max()))
            for i,e in enumerate(d)]


def probes(uv):
    pts = np.zeros((41,uv,4),'<f4')
    from models21 import points
    pts[:,:,:2] = points(uv).numpy()
    pts[:,:,2] = np.arange(41)[:,None]/8
    return pts.tobytes()


def footprint(frame):
    # 8x8 mixed blocks are a spatial proxy only. No assumption about warp mapping.
    valid = frame[...,0]>40
    zero = (frame[...,1]>127) & valid
    frac = (frame[...,2]>127) & valid
    h,w = valid.shape
    def any8(x):
        return x.reshape(h//8,8,w//8,8).any((1,3))
    return dict(target=int(valid.sum()), zero=int(zero.sum()), fractional01=int(frac.sum()),
                tiles=int(any8(valid).sum()), mixed=int((any8(zero)&any8(valid & ~zero)).sum()),
                sha=sha(frame.tobytes()))
