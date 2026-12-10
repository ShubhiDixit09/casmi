"""Self-contained model & feature kit for V6-X_PHYS (Mass-Defect + Cascade NL Physics Peak Transformer + Sparse Taut-R2 Morgan Tower).

Orthogonal companion to V6GraphPhys (8.29M 2D GNN, val1000=0.71298, enveda-np=0.6335, kozy Pure=0.3660):
  - Shares the exact AMP-safe float32 high-resolution MS2 physics encoder (15.6 mDa smooth mass-defect Fourier,
    Kendrick CH2 phase, 23 direct precursor NL RBFs sigma=6mDa, 23 cascade top-16 fragment->fragment NL RBFs,
    exact precursor mass-defect phases, persistent=False exact float32 constants) + 11-dim Formula/RDBE head.
  - Replaces the 2D GNN with a lean sparse 2048-bit tautomer-canonical Morgan R2 Molecule Tower (~4.8M params,
    ~9.7 MB fp16, 10x faster inference, exact calibrated sparse neural_fp scale matching x1full/v80!).
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

import v6_phys_kit as kit6


class V6SpecPhys(nn.Module):
    """High-Resolution Mass-Defect + Cascade NL Physics Peak Transformer + Sparse Taut-R2 Morgan Tower (~4.8M params)."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        d = int(cfg.get("width", 256))
        emb = int(cfg.get("embedding", 256))
        fp_bits = int(cfg.get("fp_bits", kit6.FP_BITS_V4))
        n_adducts = int(cfg.get("n_adducts", len(kit6.ADDUCTS_V4) + 1))
        n_freq = int(cfg.get("n_freq", 10))
        n_md_freq = int(cfg.get("n_md_freq", 6))
        self.nl_sigma = float(cfg.get("nl_sigma", 0.006))
        self.cascade_topk = int(cfg.get("cascade_topk", 16))
        dropout = float(cfg.get("dropout", 0.12))

        self.register_buffer("freq", (2.0 ** torch.arange(n_freq, dtype=torch.float32)), persistent=False)
        self.register_buffer("md_freq", (2.0 ** torch.arange(n_md_freq, dtype=torch.float32)), persistent=False)
        self.register_buffer("nl_masses", torch.tensor(kit6.CURATED_NL_MASSES, dtype=torch.float32), persistent=False)
        n_nl = len(kit6.CURATED_NL_MASSES)

        in_peak_dim = 4 + 4 * n_freq + 4 * n_md_freq + 2 + 2 * n_nl
        self.peak_in = nn.Sequential(
            nn.Linear(in_peak_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.meta_in = nn.Sequential(
            nn.Linear(4 + 6, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.adduct_emb = nn.Embedding(n_adducts, d)
        self.cls_tok = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.cls_tok, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=int(cfg.get("heads", 8)),
            dim_feedforward=d * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=int(cfg.get("layers", 4)), enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d)
        self.attn_pool = nn.Linear(d, 1)
        self.pool_merge = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.spec_proj = nn.Linear(d, emb)
        self.fp_head = nn.Linear(d, fp_bits)
        self.formula_head = nn.Linear(d, kit6.FORMULA_DIM)

        mh = int(cfg.get("mol_hidden", 512))
        self.molecule = nn.Sequential(
            nn.Linear(fp_bits, mh),
            nn.LayerNorm(mh),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mh, emb),
        )
        self._last_formula_pred: torch.Tensor | None = None

    @torch.no_grad()
    def _build_physics_features(
        self, x: torch.Tensor, lengths: torch.Tensor, meta: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            mf = meta.float()
            B, P, _ = xf.shape
            valid = torch.arange(P, device=xf.device).unsqueeze(0) < lengths.unsqueeze(1)
            valid_f = valid.float()
            vf3 = valid_f.unsqueeze(-1)

            a = xf[:, :, [0, 3]].unsqueeze(-1) * self.freq.float() * math.pi
            coarse = torch.cat([a.sin().flatten(2), a.cos().flatten(2)], dim=-1) * vf3

            mz_da = xf[:, :, 0] * 1000.0
            nl_da = xf[:, :, 3] * 1000.0
            md_mz = mz_da - torch.round(mz_da)
            md_nl = nl_da - torch.round(nl_da)
            b = torch.stack([md_mz, md_nl], dim=-1).unsqueeze(-1) * (self.md_freq.float() * (2.0 * math.pi))
            md_feat = torch.cat([b.sin().flatten(2), b.cos().flatten(2)], dim=-1) * vf3

            km = mz_da * kit6._KENDRICK_CH2
            kmd = (km - torch.round(km)) * (2.0 * math.pi)
            km_feat = torch.stack([kmd.sin(), kmd.cos()], dim=-1) * vf3

            nl_m = self.nl_masses.float()
            inv_s = 1.0 / self.nl_sigma
            diff_dir = (nl_da.unsqueeze(-1) - nl_m.view(1, 1, -1)) * inv_s
            nl_dir = torch.exp(-0.5 * (diff_dir * diff_dir).clamp_max(50.0)) * vf3

            k_par = min(self.cascade_topk, P)
            it_sqrt = xf[:, :, 1] * valid_f
            top_w, top_idx = torch.topk(it_sqrt, k=k_par, dim=1)
            par_mz = torch.gather(mz_da, 1, top_idx)
            dm = par_mz.unsqueeze(1) - mz_da.unsqueeze(2)
            diff_cas = (dm.unsqueeze(-1) - nl_m.view(1, 1, 1, -1)) * inv_s
            rbf_cas = torch.exp(-0.5 * (diff_cas * diff_cas).clamp_max(50.0))
            rbf_cas = rbf_cas * top_w.view(B, 1, k_par, 1)
            nl_cas = rbf_cas.max(dim=2).values * vf3

            p_feat = torch.cat([xf, coarse, md_feat, km_feat, nl_dir, nl_cas], dim=-1)

            prec_da = mf[:, 0] * 1000.0
            pmd = prec_da - torch.round(prec_da)
            pkm = prec_da * kit6._KENDRICK_CH2
            pkmd = pkm - torch.round(pkm)
            has_prec = (prec_da > 1.0).float().unsqueeze(-1)
            p_ang1 = pmd * (2.0 * math.pi)
            p_ang2 = pmd * (4.0 * math.pi)
            pk_ang = pkmd * (2.0 * math.pi)
            prec_phys = torch.stack(
                [p_ang1.sin(), p_ang1.cos(), p_ang2.sin(), p_ang2.cos(), pk_ang.sin(), pk_ang.cos()],
                dim=-1,
            ) * has_prec
            m_feat = torch.cat([mf, prec_phys], dim=-1)
            return p_feat, m_feat

    def encode_spectra(self, x: torch.Tensor, lengths: torch.Tensor, meta: torch.Tensor, adduct: torch.Tensor):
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
        self._last_formula_pred = self.formula_head(h)
        return F.normalize(self.spec_proj(h), dim=-1), self.fp_head(h)

    def encode_molecules(self, fp: torch.Tensor):
        return F.normalize(self.molecule(fp), dim=-1)
