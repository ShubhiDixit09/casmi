#!/usr/bin/env python3
"""V7-XInst-Phys Model Kit: Cross-Instrument Invariant + Multi-Spectrum Quality-Gated
High-Resolution Mass-Defect + Cascade NL Physics + 5L/256d Bond-Aware 2D GNN.

Inherits the proven V6GraphPhys exact float32 physics engine (15.6 mDa mass-defect Fourier,
Kendrick CH2 phase, 23 direct + 23 cascade NL RBFs, 11-dim elemental formula/RDBE head,
5L/256d Bond-Aware 2D GNN, bidirectional Peak<->Atom MaxSim) and adds:
  1. Learned Multi-Spectrum Quality-Gated Attention Head (`spec_quality_head`):
     scores each spectrum's structural informativeness so multi-spectrum molecules
     (mixed +/- modes, adducts, CEs; mean 3.0 spectra/mol in test.parquet) fuse via
     attention weights instead of naive uniform averaging.
  2. Gradient-Reversal Instrument Domain Discriminator (`inst_disc`, training-only):
     explicitly penalizes `is_tims` predictability from `z_glob`, preventing the
     catastrophic `timsTOF -> synthetic enveda-180` shortcut.
  3. Zero fp16 quantization corruption: all physics constants remain `persistent=False`
     exact float32 buffers, and `_build_physics_features` runs under `autocast(enabled=False)`.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

import v6_phys_kit as kit6
import v6_xphys_kit as kit6x


class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lam: float):
        ctx.lam = float(lam)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lam * grad_output, None


def grad_reverse(x: torch.Tensor, lam: float) -> torch.Tensor:
    return _GradReverseFn.apply(x, lam)


class V7GraphXInst(kit6.V6GraphPhys):
    """V6GraphPhys + Multi-Spectrum Quality Gate + Training-Only GRL Instrument Discriminator."""

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        d = int(cfg["width"])
        emb = int(cfg["embedding"])
        # 1. Learned per-spectrum structural informativeness gate (bounded in [-3, +3])
        self.spec_quality_head = nn.Sequential(
            nn.Linear(d, d // 4),
            nn.GELU(),
            nn.Linear(d // 4, 1),
        )
        nn.init.zeros_(self.spec_quality_head[-1].weight)
        nn.init.zeros_(self.spec_quality_head[-1].bias)
        # 2. Training-only instrument domain discriminator (predicts is_tims from z_glob via GRL)
        self.inst_disc = nn.Sequential(
            nn.Linear(emb, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
        )
        self._last_spec_quality: torch.Tensor | None = None

    def encode_spectra(self, x: torch.Tensor, lengths: torch.Tensor, meta: torch.Tensor, adduct: torch.Tensor):
        z_glob, p_tok, p_w, peak_valid, aux_fp, _, _ = self.encode_spectra_with_quality(x, lengths, meta, adduct)
        return z_glob, p_tok, p_w, peak_valid, aux_fp

    def encode_spectra_with_quality(
        self, x: torch.Tensor, lengths: torch.Tensor, meta: torch.Tensor, adduct: torch.Tensor
    ):
        """Returns (z_glob, p_tok, p_w, peak_valid, aux_fp, formula_pred, quality_logit)."""
        p_feat, m_feat = self._build_physics_features(x, lengths, meta)
        tokens = self.peak_in(p_feat)
        cls = (
            self.cls_tok.expand(x.shape[0], -1, -1)
            + self.meta_in(m_feat).unsqueeze(1)
            + self.adduct_emb(adduct).unsqueeze(1)
        )
        tokens = torch.cat([cls, tokens], dim=1)
        pad_mask = torch.arange(x.shape[1] + 1, device=x.device).unsqueeze(0) > lengths.unsqueeze(1)
        h_all = self.s_norm(self.transformer(tokens, src_key_padding_mask=pad_mask))
        h_cls = h_all[:, 0]
        h_peaks = h_all[:, 1:]
        peak_pad = pad_mask[:, 1:]
        peak_valid = ~peak_pad

        pl = self.s_attn_pool(h_peaks).squeeze(-1).masked_fill(peak_pad, -1e4)
        pw_glob = torch.softmax(pl, dim=-1)
        has_p = (lengths > 0).float().unsqueeze(-1)
        h_pool = torch.bmm(pw_glob.unsqueeze(1), h_peaks).squeeze(1) * has_p
        h_s = self.s_pool_merge(torch.cat([h_cls, h_pool], dim=-1))

        z_glob = F.normalize(self.spec_glob(h_s), dim=-1)
        p_tok = F.normalize(self.peak_tok_proj(h_peaks), dim=-1)
        p_w = torch.softmax(self.peak_tok_weight(h_peaks).squeeze(-1).masked_fill(peak_pad, -1e4), dim=-1)
        aux_fp = self.aux_fp_head(h_s)
        form_pred = self.formula_head(h_s)
        q_logit = 3.0 * torch.tanh(self.spec_quality_head(h_s).squeeze(-1) / 3.0)
        self._last_formula_pred = form_pred
        self._last_spec_quality = q_logit
        return z_glob, p_tok, p_w, peak_valid, aux_fp, form_pred, q_logit

    def predict_instrument_grl(self, z_glob: torch.Tensor, grl_lambda: float) -> torch.Tensor:
        return self.inst_disc(grad_reverse(z_glob, grl_lambda)).squeeze(-1)


class V7SpecXInst(kit6x.V6SpecPhys):
    """Orthogonal Companion: V6SpecPhys (Sparse Taut-R2 Morgan Tower) + Quality Gate + GRL Instrument Discriminator."""

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        d = int(cfg.get("width", 256))
        emb = int(cfg.get("embedding", 256))
        self.spec_quality_head = nn.Sequential(
            nn.Linear(d, d // 4),
            nn.GELU(),
            nn.Linear(d // 4, 1),
        )
        nn.init.zeros_(self.spec_quality_head[-1].weight)
        nn.init.zeros_(self.spec_quality_head[-1].bias)
        self.inst_disc = nn.Sequential(
            nn.Linear(emb, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
        )
        self._last_spec_quality: torch.Tensor | None = None

    def encode_spectra(self, x: torch.Tensor, lengths: torch.Tensor, meta: torch.Tensor, adduct: torch.Tensor):
        z, fp_logits, _, _ = self.encode_spectra_with_quality(x, lengths, meta, adduct)
        return z, fp_logits

    def encode_spectra_with_quality(
        self, x: torch.Tensor, lengths: torch.Tensor, meta: torch.Tensor, adduct: torch.Tensor
    ):
        """Returns (z_glob, fp_logits, formula_pred, quality_logit)."""
        p_feat, m_feat = self._build_physics_features(x, lengths, meta)
        tokens = self.peak_in(p_feat)
        cls = (
            self.cls_tok.expand(x.shape[0], -1, -1)
            + self.meta_in(m_feat).unsqueeze(1)
            + self.adduct_emb(adduct).unsqueeze(1)
        )
        tokens = torch.cat([cls, tokens], dim=1)
        pad_mask = torch.arange(x.shape[1] + 1, device=x.device).unsqueeze(0) > lengths.unsqueeze(1)
        h_all = self.norm(self.transformer(tokens, src_key_padding_mask=pad_mask))
        h_cls = h_all[:, 0]
        h_peaks = h_all[:, 1:]
        peak_pad = pad_mask[:, 1:]
        logits = self.attn_pool(h_peaks).squeeze(-1).masked_fill(peak_pad, -1e4)
        w = torch.softmax(logits, dim=-1)
        has_peaks = (lengths > 0).float().unsqueeze(-1)
        h_pool = torch.bmm(w.unsqueeze(1), h_peaks).squeeze(1) * has_peaks
        h = self.pool_merge(torch.cat([h_cls, h_pool], dim=-1))
        z = F.normalize(self.spec_proj(h), dim=-1)
        fp_logits = self.fp_head(h)
        form_pred = self.formula_head(h)
        q_logit = 3.0 * torch.tanh(self.spec_quality_head(h).squeeze(-1) / 3.0)
        self._last_formula_pred = form_pred
        self._last_spec_quality = q_logit
        return z, fp_logits, form_pred, q_logit

    def predict_instrument_grl(self, z_glob: torch.Tensor, grl_lambda: float) -> torch.Tensor:
        return self.inst_disc(grad_reverse(z_glob, grl_lambda)).squeeze(-1)
