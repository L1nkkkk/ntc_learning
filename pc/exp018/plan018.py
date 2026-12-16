"""Predeclared matched budgets for both architectures. Settings are part of the resume key."""
from bc7_018 import PROFILES

ARCH = {'B0':'shared', 'G2':'rank2'}
SHADER = {'B0':'B0_shared', 'G2':'group_rank2'}
PRE = ('float','u8','direct','rotate')
PICKS = ('pick_feature','pick_int','pick_cont')
REFITS = {'fit_base':'refit', 'fit_rotate':'rotate_locked', 'fit_pick':'pick_cont'}
STAGES = (*PRE,'refit','rotate_locked','qat_mid','qat_all',*PICKS,*REFITS)
CANDIDATES = (*PROFILES,'qat_all')
TABLES = ('models','quality','pairs','levels','optimization')


def protocol(smoke):
    return dict(side=32 if smoke else 256, probes=128 if smoke else 4096,
                train_side=32 if smoke else 256, select_side=16 if smoke else 128,
                steps=6 if smoke else 128, batch=256 if smoke else 4096,
                train_seed=1801, select_seed=1802, batch_seed=1803, lr_codes=.18, lr_head=.0006,
                stages=list(STAGES), encoders=list(PROFILES), candidates=list(CANDIDATES),
                rotation_control='alpha_fast mode45_channel0 3 -> 0', qat_eps=1e-10, refit_eps=1e-8,
                shaders=SHADER, source='EXP-016 joint', lods=[i/8 for i in range(41)],
                objective='0.2 LOD0 + 0.8 (integer mean or 50:50 integer/midpoint means), raw lerp then postprocess',
                optimizer='Adam, cosine to 10%, FP16 deployed heads, fixed BC7 headers and P bits during STE',
                sweep='one pass, chain then ascending mip, colors 0..3, strict improvement',
                channel_counts=[9,10], max_reference_db=.01, max_dispatch_error=.005)


def sizes(arch, side):
    return {(chain,j):side>>(chain+j) for chain in range(2 if arch=='B0' else 1)
            for j in range(side.bit_length()-chain)}


def active(key, mid=False):
    # B0 auxiliary level 0 is also sampled at LOD 0.
    return sum(key) in ((2,3) if mid else range(6))


def counts(smoke):
    n = 1 if smoke else 3
    m = n*2*len(STAGES)
    # 9 + 17 levels in the formal 256^2 case, 6 + 11 in smoke.
    levels = sum(len(sizes(a,protocol(smoke)['side'])) for a in ARCH)
    return dict(models=m, quality=m*41, pairs=len(STAGES)*(36 if smoke else 114),
                levels=levels*n*len(STAGES), optimization=n*2*(len(PROFILES)+2+len(PICKS)+len(REFITS)))
