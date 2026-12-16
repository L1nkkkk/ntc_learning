"""Post-hoc CPU control for the EXP-015 L3 difference term. No fitting or archive writes."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ntc_lab/src"))

import torch
from ntc_lab.exp008_infra import (apply_decoder_postprocess, build_physical_gt_mip_chain_phys,
                                 sample_physical_gt_trilinear)
from ntc_lab.exp009_engine import build_channel_weights
from ntc_lab.exp009_tasks0_1 import _make_tiny_material
from ntc_lab.exp014_models import make_model


def probe():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    mat = _make_tiny_material(32)
    physical = build_physical_gt_mip_chain_phys(mat, device=torch.device("cpu"))
    uv = torch.rand((1024, 2), generator=torch.Generator().manual_seed(123))
    w = build_channel_weights(mat)
    w = (w / w.mean()).view(1, mat.num_channels)
    print("arch,start,max_output_difference,delta_loss,max_abs_delta_gradient")
    for arch in ("B0", "G2"):
        model = make_model(arch, 32, mat.num_channels).train()
        model.qat_enable = False
        for i in range(5):
            model.zero_grad(set_to_none=True)
            feat = model._effective_grids()
            gt, pred = [], []
            for j in (i, i+1):
                raw = model.decode_integer_lod_raw(uv, j, eff_grids=feat)
                p = apply_decoder_postprocess(raw, mat, apply_clamp=True, normalize_normal=True, ste_clamp=True)
                pred.append(p)
                gt.append(sample_physical_gt_trilinear(physical, uv, float(j), mat))
            diff = pred[0] - pred[1]
            delta = ((diff - (gt[0]-gt[1])).square()*w).mean()
            delta.backward()
            maximum = max(t.grad.abs().max().item() for t in model.parameters() if t.grad is not None)
            distance = diff.detach().abs().max().item()
            print(f"{arch},{i},{distance:.8g},{delta.item():.8g},{maximum:.8g}")
            tied = arch == "G2" and i%2 == 0
            if (not delta.item() > 0 or (tied and (distance > 1e-7 or maximum > 1e-7))
                    or (not tied and (distance <= 1e-7 or maximum <= 1e-7))):
                raise ValueError(f"Unexpected dependence at {arch} {i}->{i+1}")


if __name__ == "__main__":
    probe()
