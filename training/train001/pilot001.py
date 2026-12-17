"""TRAIN-001 pilot. Frozen inputs, exact budget and local session boundaries."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = HERE.parent / 'runs/train001/pilot'
DEST = HERE / 'data/pilot'
HISTORY = ROOT / 'pc/exp021b/data/b2'
RECEIPT = '7a399ab89736fe6badd134b1d837ae83a192b4bc6ce06931cd4d9a1a177fcc40'
NAME = 'tile_simple_floor'
ARCHS = ('G2', 'B0')
sys.path.insert(0, str(ROOT / 'pc/exp021b'))
import run_exp021b as cli  # historical worker's exact import order
from common21 import (ENGINE, Session, atomic, progress, read,
                      require, save, serialized, sha, source_id)
from models21 import load_tps, points, ref, stratified
from plan020 import config
from plan001 import budget, variants
import torch


def digest(value):
    return sha(serialized(value))


def history():
    manifest, raw = (read(HISTORY / (k + '.json')) for k in ('manifest', 'raw'))
    require(digest(manifest) == RECEIPT and digest(raw) == manifest['raw'], 'Changed B2 archive')
    return manifest['run'], {r['model']['arm']: r for r in raw['models'] if r['model']['name'] == NAME}


def revision():
    return digest(dict(base=source_id(), files={
        p.name: sha(p.read_bytes().replace(b'\r\n', b'\n'))
        for p in sorted(HERE.glob('*.py')) if not p.name.startswith(('test_', 'summarize'))}))


def protocol(smoke):
    opt = config(smoke)
    opt['codec'].update(probes=128 if smoke else 4096, side=64 if smoke else 256)
    hist = {'B0_256': 64, 'G2_256': 64, 'B0_226': 57} if smoke else {
        'B0_256': 256, 'G2_256': 256, 'B0_226': 226}
    return dict(name=NAME, history=hist, main=128 if smoke else 1024,
                grids={'G2': 128, 'B0': 113} if smoke else {'G2': 1024, 'B0': 913},
                training=opt['training'], init_seed=opt['init_seed'], codec=opt['codec'],
                knots=[1, 2, 4, 8] if smoke else [375, 750, 1500, 3000],
                permutation_seed=11001, validation_seed=3101, validation_side=16 if smoke else 128,
                bootstrap_seed=3102, bootstrap_reps=32 if smoke else 2000, regions=16,
                refresh_seed=3103, refresh_same_fraction=.5, reproduce_db=.05,
                margins=dict(q35=.044, lod0=.10, intra=.10, cross=.10, p95=.20))


def tensor_hash(*tensors):
    h = sha256()
    for t in tensors:
        h.update(t.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def memory():
    """Process RSS/peak and physical RAM where available. Never infer VRAM from RAM."""
    if sys.platform == 'win32':
        import ctypes as ct
        from ctypes import wintypes as wt

        class Counters(ct.Structure):
            _fields_ = [('size', wt.DWORD), ('faults', wt.DWORD)] + [
                (k, ct.c_size_t) for k in ('peak', 'rss', 'a', 'b', 'c', 'd', 'e', 'f')]

        class Status(ct.Structure):
            _fields_ = [('size', wt.DWORD), ('load', wt.DWORD)] + [
                (k, ct.c_uint64) for k in ('total', 'free', 'a', 'b', 'c', 'd', 'e')]

        ram, proc = Status(), Counters()
        ram.size, proc.size = ct.sizeof(ram), ct.sizeof(proc)
        kernel = ct.windll.kernel32
        kernel.GetCurrentProcess.restype = wt.HANDLE
        ok = ct.windll.psapi.GetProcessMemoryInfo(wt.HANDLE(kernel.GetCurrentProcess()),
                                                   ct.byref(proc), proc.size)
        require(ok and kernel.GlobalMemoryStatusEx(ct.byref(ram)), 'Windows memory counters')
        return dict(rss=proc.rss, process_peak=proc.peak, total=ram.total, free=ram.free)
    try:
        import psutil
        vm = psutil.virtual_memory()
        return dict(rss=psutil.Process().memory_info().rss, total=vm.total, free=vm.available)
    except ImportError:
        return {}


def snapshot(device):
    result = dict(host=memory())
    if device == 'cuda':
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        result.update(free=free, total=total, allocated=torch.cuda.memory_allocated(),
                      reserved=torch.cuda.memory_reserved())
    return result


@contextmanager
def phase(log, name, device, folder=None):
    start = snapshot(device)
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    try:
        yield
    except BaseException as e:
        if folder is not None:
            save(folder/'failure.json', dict(phase=name, error=type(e).__name__, start=start,
                 seconds=time.perf_counter()-begin, prior=log,
                 peak_allocated=torch.cuda.max_memory_allocated() if device == 'cuda' else 0,
                 peak_reserved=torch.cuda.max_memory_reserved() if device == 'cuda' else 0))
        raise
    if device == 'cuda':
        torch.cuda.synchronize()
    item = dict(phase=name, seconds=time.perf_counter()-begin, start=start, end=snapshot(device))
    if device == 'cuda':
        item.update(peak_allocated=torch.cuda.max_memory_allocated(),
                    peak_reserved=torch.cuda.max_memory_reserved())
    log.append(item)


class Pilot:
    godot = Session.godot

    def __init__(self, args, smoke):
        # Reuse the 021B installation and inventory checks, keeping its historical code frozen.
        base = Session(args, smoke)
        old, self.previous = history()
        self.smoke, self.device, self.gpu = smoke, base.device, base.gpu
        self.project, self.exe = base.project, base.exe
        self.width, self.height = base.width, base.height
        self.p = p = protocol(smoke)
        if not smoke:
            require(base.meta['inputs'] == old['inputs'], 'TPS hashes differ from B2')
            require(base.meta['protocol'] == old['protocol'], 'Training settings differ from B2')
            require(p['grids']['B0'] == variants(1024)[2]['grid'], 'Changed matched grid')
            g,b = (budget(p['main'],a,p['grids'][a])['total'] for a in ARCHS)
            require(abs(g/b-1)<=.0025,'Matched byte gap')
        self.opts = base.opts
        self.meta = dict(experiment='TRAIN-001-pilot', smoke=smoke, source=revision(),
                         b2=RECEIPT, protocol=p, runtime={k: base.meta[k] for k in
                         ('engine','torch','cuda','python','os','packages','device','inputs','driver','tps')
                         if k in base.meta})
        self.key = digest(self.meta)
        self.path = WORK/('smoke' if smoke else 'full')/self.key[:16]
        self.blank = self.path/'project'
        atomic(self.blank/'project.godot', b'config_version=5\n[application]\nconfig/name="TRAIN001"\n')
        self.dest = self.path/'verified' if smoke else DEST
        progress(f"TRAIN-001 {self.key[:16]} on {self.gpu}, available memory {snapshot(self.device)}")


def make_sets(s):
    """Keep fit, selection, validation and post-lock evaluation disjoint."""
    c, p = s.p['codec'], s.p
    mat, levels = load_tps(s, NAME, p['main'])
    phys = [ref.raw_to_physical_tensor(x, mat).to(s.device) for x in levels[:6]]
    seen, fingerprints, data = set(), {}, {}

    def add(label, uv, steps):
        ids = set(map(tuple, uv.tolist()))
        require(len(ids) == len(uv) and ids.isdisjoint(seen), 'UV overlap '+label)
        seen.update(ids)
        fingerprints[label] = tensor_hash(uv)
        uv = uv.to(s.device)
        data[label] = (uv, torch.stack([ref.sample_gt_lod(phys, uv, j/steps, mat)
                                      for j in range(5*steps+1)])) if steps else uv

    add('holdout', points(c['probes']), 0)
    for key, side, seed, tag in (
            ('train', c['train_side'], c['train_seed'], 'train'),
            ('select', c['select_side'], c['select_seed'], 'select'),
            ('wide', c['select_side']*2, c['select_seed'], 'select'),
            ('validation', p['validation_side'], p['validation_seed'], 'validate')):
        uv = stratified(side, ref.protocol_uv_seed(NAME, seed, 'exp018-'+tag))
        add(key, uv, 8 if key == 'validation' else 2)
    return dict(mat=mat, levels=levels, phys=phys, hashes=fingerprints, **data)


def holdout(data):
    uv = data['holdout']
    return uv, torch.stack([ref.sample_gt_lod(data['phys'], uv, j/8, data['mat'])
                           for j in range(41)])


def cached(s, folder, label, action):
    path = folder/(label+'.json')
    if not path.exists():
        payload = action()
        save(path, dict(session=s.key, value=payload, digest=digest(payload)))
    row = read(path)
    require(row['session']==s.key and digest(row['value'])==row['digest'], 'Bad checkpoint '+str(path))
    return row['value']
