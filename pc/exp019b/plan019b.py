"""Frozen EXP-019B factors. Keep EXP-019A cases and input/GL paths unchanged."""
from dataclasses import replace
import random

from plan019a import SCENES, SOURCES, orders, protocol as previous_protocol

GROUP = 'group_rank2'
LEVEL = 'level_rank2'
TWICE = 'group_twice'
FOLDED = 'switch_vec4'
NEW = (GROUP, LEVEL, TWICE)
COMPARE = (FOLDED, *NEW)
LABELS = (*SOURCES, *COMPARE)
TABLES = ('models', 'quality', 'bounds', 'dispatch', 'timings')
# Keep checks off the 1/8 sweep, including both sides of every interior integer.
EDGE_LODS = sorted([i + sign/1024 for i in range(6) for sign in (-1,1) if 0 < i+sign/1024 < 5]
                   + [i+5/16 for i in range(5)])


def protocol(smoke):
    prior = previous_protocol(smoke)
    keep = ('stage', 'channel_counts', 'probes', 'side', 'size', 'warmup', 'batch', 'rounds',
            'gl_limits', 'max_fold_error', 'max_dispatch_error', 'max_reference_db', 'timer', 'scenes')
    return dict({k:prior[k] for k in keep}, experiment='EXP-019B', variants=list(LABELS),
                blocks=1 if smoke else 3, scene_list=list(SCENES),
                offgrid_lods=EDGE_LODS, offgrid_uvs=64 if smoke else 512,
                weights='EXP-016 deployed FP16 in FP32 UBO. Only switch_vec4 expands at load time.',
                selection='group_rank2 vs switch_vec4 and B0_shared, paired within each block',
                order='randomized scene pairs, alternating layout order, 16-round Williams per block')


def cases(pool):
    # The three interventions are GLSL-only. Even the objects for head, model and textures are shared.
    variants = {key:pool[key] for key in (*SOURCES, FOLDED)}
    variants.update({key:replace(pool['rank2'], label=key) for key in NEW})
    return variants


def jobs(material, opts):
    """Within a material, keep each layout pair adjacent, alternating its direction."""
    pairs = [('tiled_01', 'mixed_01'), ('tiled_50', 'mixed_50')]
    single = [(name,) for name in SCENES if not name.startswith(('mixed_', 'tiled_'))]
    rng = random.Random('exp019b/' + material)
    flips = [rng.randrange(2) for pair in pairs]
    for block in range(opts['blocks']):
        suite = f'block_{block+1}'
        groups = single + [pair[::-1] if (flip+block)%2 else pair for flip,pair in zip(flips,pairs)]
        rng.shuffle(groups)
        scenes = [name for group in groups for name in group]
        for position, scene in enumerate(scenes):
            yield suite, position, scene


def expected_timings(material, opts):
    for suite, position, scene in jobs(material, opts):
        for repeat, order in enumerate(orders(material, suite, scene, LABELS, opts['rounds'])):
            for slot, name in enumerate(order):
                yield suite, position, scene, repeat, slot, name
