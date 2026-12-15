"""EXP-010. Centered channel attenuation on the EXP-009 G2 sampling path."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .exp009_infra import SCAG2Model

CENTERS = ("zero", "mean", "learned", "group")


class CenteredSCA8(SCAG2Model):
    """Shared u in [0,1]. The odd feature is x - alpha*u*(x - center).

    Implement the correction W @ (alpha*u*center) in the bias. This reuses
    both continuous paths and the exact fixed-center ASTC block Jacobian.
    """

    def __init__(self, size: int, channels: int, *, center: str, alpha: float, seed: int = 0):
        if center not in CENTERS or not 0 < alpha <= 1:
            raise ValueError(f"Expected center in {CENTERS} and 0 < alpha <= 1")
        super().__init__(size, size, channels, variant="V4_G2_SCA8", seed=seed)
        self.variant = "C-SCA8-" + center
        self.center_kind = center
        self.alpha = float(alpha)
        # Do not allocate an unused center for the last unpaired even mip.
        n = self.num_levels // 2 if center == "group" else int(center != "zero")
        if center == "learned":
            self.sca_center = nn.Parameter(torch.zeros(n, 8))
        else:
            self.register_buffer("sca_center", torch.zeros(n, 8))
        with torch.no_grad():
            self.sca_raw.fill_(min(0.05 / self.alpha, 0.5))
            self.refresh_center_(initialize=True)

    @torch.no_grad()
    def refresh_center_(self, *, initialize: bool = False) -> None:
        """Snapshot actual grids. Never recompute inside a candidate decode."""
        if self.center_kind == "zero" or (self.center_kind == "learned" and not initialize):
            return
        # Match the frozen pilot: equal weights for (0,1), (2,3), (4,5).
        groups = self.num_levels // 2
        if self.center_kind != "group":
            groups = min(groups, 3)
        means = torch.stack([self.grids[i].mean((0, 1)) for i in range(2 * groups)])
        means = means.reshape(groups, 8)
        self.sca_center.copy_(means if self.center_kind == "group" else means.mean(0, keepdim=True))

    @torch.no_grad()
    def project_modulation_(self) -> None:
        # Project the parameter itself after Adam. An out-of-range parameter
        # behind a forward clamp can lose all gradient at the identity.
        self.sca_raw.clamp_(0, 1)
        if self.center_kind == "learned":
            self.sca_center.clamp_(self.quant_spec.quant_min, self.quant_spec.quant_max)
        elif self.grids[0].requires_grad:
            self.refresh_center_()

    def _scale_from_raw(self, raw):
        return 1.0 - self.alpha * raw

    def center_at(self, group: int) -> torch.Tensor:
        if self.center_kind == "zero":
            return torch.zeros_like(self.sca_raw)
        return self.sca_center[group if self.center_kind == "group" else 0]

    def _bias_for_lod(self, lod_int: int):
        if lod_int % 2 == 0 or self.center_kind == "zero":
            return self.b
        return self.b + self.W @ (self.alpha * self.sca_raw * self.center_at(lod_int // 2))

    def _bias_interp(self, l0, l1, t):
        b0, b1 = self._bias_for_lod(l0), self._bias_for_lod(l1)
        return b0 + t * (b1 - b0)

    def decoder_param_count(self):
        # Include fixed centers in the all-FP16 reference payload too.
        return self.W.numel() + self.b.numel() + 8 + self.sca_center.numel()

    def export_deployment_params(self):
        params = super().export_deployment_params()
        params["center"] = self.sca_center.detach().cpu().numpy().astype(np.float16)
        params["meta_center_kind"] = np.array([self.center_kind])
        params["meta_alpha"] = np.array([self.alpha], dtype=np.float32)
        return params

    @torch.no_grad()
    def pack_modulation(self) -> bytes:
        """8 normalized u bytes then 0/1/N rows of 8 signed-feature center codes."""
        u = (255 * self.sca_raw).round().clamp(0, 255)
        spec = self.quant_spec
        c = ((self.sca_center - spec.quant_min) / spec.step).round().clamp(0, 255)
        return torch.cat((u, c.flatten())).to(torch.uint8).cpu().numpy().tobytes()

    @torch.no_grad()
    def load_modulation_(self, data: bytes) -> None:
        if len(data) != 8 + self.sca_center.numel():
            raise ValueError("Wrong C-SCA8 modulation length")
        v = self.sca_raw.new_tensor(list(data))
        self.sca_raw.copy_(v[:8] / 255)
        c = v[8:] * self.quant_spec.step + self.quant_spec.quant_min
        self.sca_center.copy_(c.reshape_as(self.sca_center))
