"""CPU algebra check on synthetic inputs. No experiment weights, GPU or timing."""
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'ntc_lab/src'))
from models016 import Head


@torch.no_grad()
def fold(rank):
    """Materialize two affine maps per group, after loading deployed low-rank weights."""
    out = Head('direct6', rank.channels)
    delta = rank.B @ rank.A
    for i in range(6):
        group, sign = i // 2, (i % 2) - .5
        out.W[i].copy_(rank.W[group] + sign*delta[group])
        out.b[i].copy_(rank.b[group] + sign*rank.c[group])
    return out.eval()


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(16)
    for c in (9, 10):
        rank = Head('rank2', c)
        for p in rank.parameters():
            p.uniform_(-.5, .5, generator=generator)
        rank = rank.deployed()
        full = fold(rank)
        z = torch.rand(3,1024,8, generator=generator)-.5

        def sweep(h):
            raw = [h(z[i//2],i) for i in range(6)]
            return torch.stack([torch.lerp(raw[j//8], raw[min(j//8+1,5)], (j%8)/8)
                                for j in range(41)])

        target = sweep(rank)
        dense = sweep(full)
        torch.testing.assert_close(dense, target, rtol=0, atol=2e-6)
        print(f'{c} channels, synthetic raw outputs: max |FP32 fold - rank2| '
              f'{(dense-target).abs().max().item():.6g}, '
              f'max |repacked FP16 fold - rank2| {(sweep(full.deployed())-target).abs().max().item():.6g}')


if __name__ == '__main__':
    main()
