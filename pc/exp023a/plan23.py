"""Frozen inputs, experimental design and output identities for EXP-023A."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'exp022a'))
import plan22 as base
import projection23 as proj
from plan22 import MATS, ARCHIVE, old, progress, require, save, read, sha, digest, atomic

WORK = HERE.parent/'runs/exp023a'
DEST = HERE/'data'
PREVIOUS = '6ec9f1758dab23873d2efda254915134ff18f4ccaea9f3bf29671cd914be94c7'
ARCHS = ('B0', 'G2')
SHADERS = dict(B0='V0', G2='V2')
SMALL = ('L', 'R', 'N', 'NR', 'F', 'FR')
NATIVE = ('L', 'R', 'F', 'FR')
REPLAY = ('old', 'L', 'R', 'F', 'FR')
STAGES = ('float', 'clipped', 'u8', 'bc7', 'refit')
FILES = ('models', 'quality')


def version():
    return digest(dict(base=base.version(), files={
        p.name: sha(p.read_bytes().replace(b'\r\n', b'\n'))
        for p in HERE.glob('*.py') if not p.name.startswith('test_')}))


def protocol(smoke):
    p = base.protocol(smoke)
    return dict(size=p['size'], frames=p['frames'], warm=p['warm'], uv=p['uv'],
                steps=4 if smoke else proj.STEPS, band=16 if smoke else proj.BAND,
                samples=proj.SAMPLES, q=proj.QUANTILE, ridge=proj.RIDGE, limit=proj.LIMIT,
                small=list(SMALL), native=list(NATIVE), stages=list(STAGES), replay=list(REPLAY),
                shaders=SHADERS, af=1, tracks=p['tracks']['1'], video=p['video'],
                codec='alpha_fast', refit_steps=6 if smoke else 128)


def cases(smoke):
    for native in (False, True):
        for item in (MATS[:1] if smoke else MATS):
            side = (128 if smoke else item['side']) if native else (64 if smoke else 256)
            for arch in ARCHS:
                for arm in (NATIVE if native else SMALL):
                    yield item['name'], side, arch, arm


def label(arch, arm):
    return f'{arch}_{arm}'


def native_models(rows):
    return {(r['model']['name'], r['model']['arch'], r['model']['stage']): r['model']
            for r in rows if r['model']['side'] in (128, 1024, 2048, 4096)}


def sources(dest):
    table = {}
    for stage in ('b2', 'b3'):
        for row in read(dest/stage/'raw.json')['models']:
            m = row['model']
            if stage == 'b2' and m['arm'] not in ('B0_256', 'G2_256'):
                continue
            table[stage, m['name'], m['side'], m['arch']] = m
    return table


def anchor(dest, smoke):
    prev = read(dest/'b3/manifest.json')
    if smoke:
        return old.verified_prefix(dest, True, prev['session'])
    import verify22
    result = verify22.verify(base.DEST, quiet=True)
    require(result == PREVIOUS, 'Unexpected EXP-022A receipt')
    return result
