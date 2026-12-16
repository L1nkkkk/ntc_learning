"""EXP-020A motion and EXP-017A/B matched-resolution trials, one fixed batch."""
from pathlib import Path

from plan018 import protocol as quant_protocol
from inputs018 import old, ref

HERE = Path(__file__).resolve().parent
WORK = HERE.parent/'runs/exp020a'
DEST = HERE/'data'
TABLES = ('models','levels','quality','frames','perception','samples','timings','memory')
FILES = ('run.json', *(t+'.csv' for t in TABLES))
SCENES = ('push','pan','glint','ground','ground_af4')
TIMER = ('ramp','mixed_50','ground','ground_af4')
# Two immutable EXP-018 imports. Every other arm starts from the same recipe.
SPECS = {
    'B0_018': ('B0',256), 'G2_018': ('G2',256),
    'B0_256': ('B0',256), 'G2_256': ('G2',256), 'B0_226': ('B0',226),
    'G2_240': ('G2',240), 'B0_212': ('B0',212),
    'G2_224': ('G2',224), 'B0_197': ('B0',197),
    'G2_192': ('G2',192), 'B0_169': ('B0',169)}
PAIRS = [('B0_018','G2_018')] + [('B0_256',f'G2_{n}') for n in (256,240,224,192)] + [
    ('B0_226','G2_256'),('B0_212','G2_240'),('B0_197','G2_224'),('B0_169','G2_192')]


def config(smoke):
    opt = quant_protocol(smoke)
    train = dict(old.protocol(smoke)['train'],max_train_mip=5)
    if smoke:
        train.update(steps=4)
    small = [32,32,48,48,43,45,40,42,37,36,33]
    specs = {k:[arch,small[i] if smoke else side] for i,(k,(arch,side)) in enumerate(SPECS.items())}
    return dict(smoke=smoke, arms=specs, pairs=[list(p) for p in PAIRS],
                scenes=list(SCENES),timers=list(TIMER), training=train,
                codec={k:opt[k] for k in ('train_side','select_side','train_seed','select_seed',
                    'batch_seed','batch','steps','lr_codes','lr_head','qat_eps','refit_eps',
                    'probes','side','candidates','max_dispatch_error','channel_counts')},
                init_seed=1701, frame_size=[40,32] if smoke else [192,112],
                frames=3 if smoke else 49, ss=2 if smoke else 4, fps=30,
                display='standard_fhd',history=.875, gpu_size=[96,48] if smoke else [2560,1440],
                warmup=1 if smoke else 3, batch=1 if smoke else 4, rounds=2 if smoke else 12,
                lod='source LOD = logical index, no automatic size bias',
                names=['synthetic_mat'] if smoke else list(ref.MATERIALS))


def photo_frames(o,arm,scene):
    if arm not in ('B0_018','G2_018','reference'):
        return [round((o['frames']-1)*(6/7 if scene=='push' else .5))]
    return sorted(set([0, int((o['frames']-1)*.5), round((o['frames']-1)*6/7), o['frames']-1]))


def counts(o):
    from plan018 import sizes
    n, k = len(o['names']), len(o['arms'])
    videos = n*k*len(SCENES)*2
    return dict(models=n*k,levels=n*sum(len(sizes(a,s)) for a,s in o['arms'].values()),
                quality=n*k*41,frames=videos*o['frames'],perception=videos,
                samples=n*sum(len(photo_frames(o,a,s)) for a in [*SPECS,"reference"] for s in SCENES),
                timings=(len(TIMER)*n+2)*len(PAIRS)*2*o['rounds'],memory=n*k)
