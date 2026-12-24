"""Exploratory CPU-only BC7 control. No formal LF2-002 weights or data are written."""
import argparse
import csv
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import plan002 as p
import fit002 as f


def metrics(mse):
    db = -10*np.log10(np.maximum(mse, 1e-12))
    i = np.arange(41)
    interior = i % 8 != 0
    return db[interior].mean(), db[interior & (8 < i) & (i < 24)].mean(), db[0], db[16]


def probe(name, assets):
    torch.set_num_threads(1)
    p.ASSETS.ASSETS = Path(assets)
    s = SimpleNamespace(device='cpu', smoke=False, key='cpu_recheck', cfg=p.recipe(False))
    x = p.source(s, 'screen', name)
    args = x.args
    args.p['codec']['side'] = 256
    cfg = s.cfg['screen']
    start = p.old.new(args, x.mat, 0, 'diagnostic')
    engine = p.Engine([start], 'flat')
    for _ in range(cfg['warm']):
        engine.step()
    model = p.net.Teacher('xr2', 256)
    bank = torch.cat([t.detach().reshape(-1, 4) for t in list(start.model.grids)[:6]])
    model.initialize(bank, start.model.head.state_dict(), s.cfg['init'])
    opt = f.optimizer(model, s.cfg)
    rng = torch.Generator().manual_seed(s.cfg['stream'])
    data = p.old.enc.datasets(args, x.mat, p.old.source(args, name)[1])
    uv, truth = x.reserve, f.targets(x, x.reserve)
    p.codec.distinct(uv, *[a[0] for a in data[:3]])
    for step in [0, cfg['knots'][-1]]:
        for i in range(step):
            f.train_step(model, opt, x, rng, s.cfg, cfg['batch'], i, step)
        # Round-trip into the existing XR2 encoder. The optimizer owns a separate model.
        with torch.no_grad():
            for src, dst in zip(model.grids(), start.model.grids):
                dst.copy_(src)
            start.model.head.load_state_dict(model.head.state_dict())
            orig = p.codec.endpoints(p.old.ARM, p.old.grids(start), start.model.head, uv)
            torch.testing.assert_close(orig, model.endpoints(uv), atol=2e-6, rtol=1e-5)
        payload, head, rec = p.old.enc.deploy(args, start, p.old.ARM, data, 'serial', True)
        decoded = p.codec.unpack(payload, start.dims, 'cpu')
        ev = p.codec.profile(p.old.ARM, x.mat, decoded, head, uv, truth)
        for phase, values in [*rec['mse'].items(), ('final_reserved', ev)]:
            yield [name, step, phase, *metrics(values)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('assets', type=Path, help='EXP-025 assets directory')
    parser.add_argument('output', type=Path, help='new CSV outside formal data')
    parser.add_argument('--names', nargs='+', default=p.recipe(False)['main']['names'])
    options = parser.parse_args()
    with options.output.open('x', newline='', encoding='utf8') as out:
        wr = csv.writer(out, lineterminator='\n')
        wr.writerow(['material', 'added_steps', 'phase', 'q35', 'mid14', 'lod0', 'lod2'])
        for name in options.names:
            for row in probe(name, options.assets):
                wr.writerow(row)
                out.flush()
