"""Modular Per-Defect Gated Attention-MIL & Cosine Decision Layer for SigLIP2-Large-512.

Implements the Hydrogen Council (#101-#103) architecture:
- Spatial & orientation-preserving ``ViewGemPooler`` (Global + H-halves + W-halves + 2x2 quadrants)
- Independent ``ModularDefectHead`` with Gated Attention-MIL (Ilse et al. 2018) and
  L2-normalized Cosine Classifier with learnable per-class bias (Chen et al. 2019)
- ``Siglip2DecisionHead`` supporting O(1) head addition for future defect classes
- ``VisualDecisionCompiler`` emitting Evidence-First ``VisualCritique``-compatible dicts
  with conformal ambiguity bands, Mahalanobis/MeanEnergy OOD flags, and VLM escalation.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

CANONICAL_VIEWS: tuple[str, ...] = (
    "HERO_3Q",
    "FRONT",
    "BACK",
    "LEFT",
    "RIGHT",
    "TOP",
    "MACRO_DETAIL",
    "WIREFRAME",
)

VISUAL_DEFECT_CLASSES: tuple[str, ...] = (
    "wrong_orientation",
    "limb_stump_truncate",
    "part_truncate",
    "melted_clay_surface",
    "scale_squash",
    "seam_tear",
    "missing_material",
    "glare_blowout",
    "uv_border_flash",
)

_CRITICAL_DEFECTS: frozenset[str] = frozenset(
    {
        "wrong_orientation",
        "limb_stump_truncate",
        "part_truncate",
        "missing_material",
    }
)

_DEFECT_SUGGESTED_FIXES: dict[str, str] = {
    "wrong_orientation": "Rotate the asset to face +Y/-Y canonical forward and upright +Z orientation.",
    "limb_stump_truncate": "Extend or reconstruct truncated limb geometry so extremities are complete.",
    "part_truncate": "Restore clipped or truncated structural parts at mesh boundaries.",
    "melted_clay_surface": "Sharpen surface creases, hard edges, and high-frequency geometric detail.",
    "scale_squash": "Normalize non-uniform axis scaling to restore true anatomical/object proportions.",
    "seam_tear": "Merge coincident boundary vertices and close open UV/mesh seam tears.",
    "missing_material": "Assign Principled BSDF materials and textures to all unassigned faces.",
    "glare_blowout": "Reduce specular/metallic roughness blowout or clamp emissive/albedo highlights.",
    "uv_border_flash": "Add UV island bleed/margin padding to eliminate border texel flashing.",
}


def _signed_gem_2d(x: torch.Tensor, p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute numerically stable signed GeM pooling over spatial dims (H, W).

    Args:
        x: Tensor of shape ``[B, V, h, w, D]``.
        p: Scalar or broadcastable exponent tensor clamped ``>= 1.0``.
        eps: Small constant for numerical stability near zero.

    Returns:
        Pooled tensor of shape ``[B, V, D]``.
    """
    p_clamped = p.clamp(min=1.0).to(dtype=torch.float32)
    x_f32 = x.to(dtype=torch.float32)
    mag = x_f32.abs().clamp(min=eps).pow(p_clamped).mean(dim=(2, 3))
    # Preserve sign of the dominant activation while keeping exact mean when p == 1.
    if torch.all(p_clamped == 1.0):
        return x_f32.mean(dim=(2, 3)).to(dtype=x.dtype)
    signed_sum = (x_f32.sign() * x_f32.abs().clamp(min=eps).pow(p_clamped)).mean(dim=(2, 3))
    out = signed_sum.sign() * signed_sum.abs().clamp(min=eps).pow(1.0 / p_clamped)
    # Zero out where input was identically zero
    zero_mask = mag <= eps
    out = torch.where(zero_mask, torch.zeros_like(out), out)
    return out.to(dtype=x.dtype)


class ViewGemPooler(nn.Module):
    """Spatial & orientation-preserving GeM pooler over per-view patch tokens.

    Pools ``[B, V, N_patches, D]`` across 9 spatial regions (1 global, 2 H-halves,
    2 W-halves, 4 quadrants), projects ``9 * D -> out_dim`` with LayerNorm, and
    adds a learnable per-view ID embedding.
    """

    NUM_REGIONS: int = 9

    def __init__(
        self,
        in_dim: int = 1024,
        out_dim: int = 256,
        num_views: int = len(CANONICAL_VIEWS),
        init_p: float = 3.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.num_views = int(num_views)
        self.eps = float(eps)

        self.p = nn.Parameter(torch.full((self.NUM_REGIONS,), float(init_p)))
        self.proj = nn.Linear(self.NUM_REGIONS * self.in_dim, self.out_dim)
        self.norm = nn.LayerNorm(self.out_dim)
        self.view_embed = nn.Embedding(self.num_views, self.out_dim)

    def extract_region_features(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Compute 9-region GeM pooled features of shape ``[B, V, 9 * D]``."""
        if patch_tokens.ndim != 4:
            raise ValueError(
                f"Expected patch_tokens with 4 dims [B, V, N_patches, D], got {tuple(patch_tokens.shape)}"
            )
        bsz, num_views, n_patches, dim = patch_tokens.shape
        if dim != self.in_dim:
            raise ValueError(f"Expected patch dim {self.in_dim}, got {dim}")
        side = math.isqrt(n_patches)
        if side * side != n_patches or side < 2:
            raise ValueError(
                f"N_patches ({n_patches}) must be a square >= 4 so it can reshape to [H, W]."
            )

        grid = patch_tokens.view(bsz, num_views, side, side, dim)
        h_mid = side // 2
        w_mid = side // 2

        regions = (
            grid,                                      # 0: Global
            grid[:, :, :h_mid, :, :],                  # 1: Top half
            grid[:, :, h_mid:, :, :],                  # 2: Bottom half
            grid[:, :, :, :w_mid, :],                  # 3: Left half
            grid[:, :, :, w_mid:, :],                  # 4: Right half
            grid[:, :, :h_mid, :w_mid, :],             # 5: Top-Left quadrant
            grid[:, :, :h_mid, w_mid:, :],             # 6: Top-Right quadrant
            grid[:, :, h_mid:, :w_mid, :],             # 7: Bottom-Left quadrant
            grid[:, :, h_mid:, w_mid:, :],             # 8: Bottom-Right quadrant
        )
        pooled = [
            _signed_gem_2d(region, self.p[idx], eps=self.eps)
            for idx, region in enumerate(regions)
        ]
        return torch.cat(pooled, dim=-1)

    def forward(
        self,
        patch_tokens: torch.Tensor,
        view_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pool patch tokens to per-view embeddings of shape ``[B, V, out_dim]``."""
        num_views = patch_tokens.shape[1]
        if num_views > self.num_views:
            raise ValueError(
                f"Input has {num_views} views, exceeding configured num_views={self.num_views}."
            )

        region_feats = self.extract_region_features(patch_tokens)
        view_embs = self.norm(self.proj(region_feats))

        if view_ids is None:
            view_ids = torch.arange(num_views, device=patch_tokens.device, dtype=torch.long)
        view_pos = self.view_embed(view_ids)
        if view_pos.ndim == 2:
            view_pos = view_pos.unsqueeze(0)
        return view_embs + view_pos


class ModularDefectHead(nn.Module):
    """Independent Gated Attention-MIL + Cosine Classifier head for a single defect."""

    def __init__(
        self,
        in_dim: int = 256,
        hidden_dim: int = 128,
        dropout: float = 0.25,
        cosine_scale: float = 16.0,
        init_bias: float = -2.5,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.cosine_scale = float(cosine_scale)

        # Gated Attention-MIL (Ilse et al. 2018)
        self.attn_v = nn.Linear(self.in_dim, self.hidden_dim)
        self.attn_u = nn.Linear(self.in_dim, self.hidden_dim)
        self.attn_w = nn.Linear(self.hidden_dim, 1, bias=False)

        # Feature projection + L2-normalized cosine prototype
        self.norm = nn.LayerNorm(self.in_dim)
        self.fc = nn.Linear(self.in_dim, self.hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(float(dropout))

        self.prototype = nn.Parameter(torch.empty(self.hidden_dim))
        nn.init.normal_(self.prototype, mean=0.0, std=0.02)
        self.bias = nn.Parameter(torch.tensor(float(init_bias)))

    def forward(self, view_embs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-sample defect logit ``[B]`` and view attention ``[B, V]``."""
        if view_embs.ndim != 3:
            raise ValueError(
                f"Expected view_embs with 3 dims [B, V, D], got {tuple(view_embs.shape)}"
            )
        gated = torch.tanh(self.attn_v(view_embs)) * torch.sigmoid(self.attn_u(view_embs))
        attn_scores = self.attn_w(gated).squeeze(-1)  # [B, V]
        attn = F.softmax(attn_scores, dim=-1)  # [B, V]

        z_mil = torch.bmm(attn.unsqueeze(1), view_embs).squeeze(1)  # [B, in_dim]

        feat = self.drop(self.act(self.fc(self.norm(z_mil))))  # [B, hidden_dim]
        z_norm = F.normalize(feat, p=2, dim=-1)
        w_norm = F.normalize(self.prototype, p=2, dim=-1)
        logit = self.cosine_scale * (z_norm * w_norm).sum(dim=-1) + self.bias
        return logit, attn


class Siglip2DecisionHead(nn.Module):
    """Modular multi-defect decision network over SigLIP2-Large-512 view features."""

    def __init__(
        self,
        defect_names: Sequence[str] = VISUAL_DEFECT_CLASSES,
        in_dim: int = 1024,
        view_dim: int = 256,
        hidden_dim: int = 128,
        num_views: int = len(CANONICAL_VIEWS),
        dropout: float = 0.25,
        cosine_scale: float = 16.0,
        init_bias: float = -2.5,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.view_dim = int(view_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_views = int(num_views)
        self.dropout = float(dropout)
        self.cosine_scale = float(cosine_scale)
        self.init_bias = float(init_bias)

        self.view_pooler = ViewGemPooler(
            in_dim=self.in_dim,
            out_dim=self.view_dim,
            num_views=self.num_views,
        )
        self.heads = nn.ModuleDict()
        for name in defect_names:
            self.add_defect_head(name)

    @property
    def defect_names(self) -> tuple[str, ...]:
        """Return ordered defect head names."""
        return tuple(self.heads.keys())

    def add_defect_head(self, name: str) -> ModularDefectHead:
        """Append a new independent defect head at O(1) cost without altering existing heads."""
        if name in self.heads:
            raise ValueError(f"Defect head '{name}' already exists.")
        head = ModularDefectHead(
            in_dim=self.view_dim,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
            cosine_scale=self.cosine_scale,
            init_bias=self.init_bias,
        )
        # Match device/dtype of view_pooler if already moved
        ref_param = next(self.view_pooler.parameters(), None)
        if ref_param is not None:
            head = head.to(device=ref_param.device, dtype=ref_param.dtype)
        self.heads[name] = head
        return head

    def forward(
        self,
        patch_tokens: torch.Tensor,
        pooler_outputs: torch.Tensor,
        view_ids: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Run ViewGemPooler + independent defect heads + asset-level pooling.

        Args:
            patch_tokens: ``[B, V, N_patches, D]`` patch tokens from SigLIP2 vision tower.
            pooler_outputs: ``[B, V, D]`` native SigLIP2 pooler outputs per view.
            view_ids: Optional ``[V]`` or ``[B, V]`` view indices.

        Returns:
            Dict with ``logits`` (``dict[str, Tensor[B]]``),
            ``view_attns`` (``dict[str, Tensor[B, V]]``),
            and ``h_asset`` (``Tensor[B, D]``).
        """
        if pooler_outputs.ndim != 3:
            raise ValueError(
                f"Expected pooler_outputs with 3 dims [B, V, D], got {tuple(pooler_outputs.shape)}"
            )
        view_embs = self.view_pooler(patch_tokens, view_ids=view_ids)
        logits: dict[str, torch.Tensor] = {}
        view_attns: dict[str, torch.Tensor] = {}
        for name, head in self.heads.items():
            logit, attn = head(view_embs)
            logits[name] = logit
            view_attns[name] = attn

        h_asset = pooler_outputs.mean(dim=1)
        return {
            "logits": logits,
            "view_attns": view_attns,
            "h_asset": h_asset,
        }


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _log1pexp(x: float) -> float:
    if x > 0.0:
        return x + math.log1p(math.exp(-x))
    return math.log1p(math.exp(x))


class VisualDecisionCompiler:
    """Deterministic compiler ``g(e, r_hat) -> dict`` producing VisualCritique-compatible JSON."""

    def __init__(
        self,
        defect_names: Sequence[str] = VISUAL_DEFECT_CLASSES,
        temperatures: Mapping[str, float] | Sequence[float] | None = None,
        conformal_bands: (
            Mapping[str, tuple[float, float]]
            | tuple[Sequence[float], Sequence[float]]
            | None
        ) = None,
        mahalanobis_threshold: float | None = None,
        energy_threshold: float | None = None,
        prompt_mismatch_threshold: float = 0.5,
        prompt_mismatch_ambiguous_band: tuple[float, float] = (0.35, 0.65),
        view_names: Sequence[str] = CANONICAL_VIEWS,
    ) -> None:
        self.defect_names: tuple[str, ...] = tuple(defect_names)
        self.view_names: tuple[str, ...] = tuple(view_names)
        self.mahalanobis_threshold = mahalanobis_threshold
        self.energy_threshold = energy_threshold
        self.prompt_mismatch_threshold = float(prompt_mismatch_threshold)
        self.prompt_mismatch_ambiguous_band = (
            float(prompt_mismatch_ambiguous_band[0]),
            float(prompt_mismatch_ambiguous_band[1]),
        )

        self.temperatures: dict[str, float] = self._normalize_temperatures(temperatures)
        self.conformal_bands: dict[str, tuple[float, float]] = self._normalize_bands(
            conformal_bands
        )

    def _normalize_temperatures(
        self, temperatures: Mapping[str, float] | Sequence[float] | None
    ) -> dict[str, float]:
        if temperatures is None:
            return {name: 1.0 for name in self.defect_names}
        if isinstance(temperatures, Mapping):
            return {
                name: max(float(temperatures.get(name, 1.0)), 1e-4)
                for name in self.defect_names
            }
        if len(temperatures) != len(self.defect_names):
            raise ValueError(
                f"Expected {len(self.defect_names)} temperatures, got {len(temperatures)}."
            )
        return {
            name: max(float(t), 1e-4) for name, t in zip(self.defect_names, temperatures)
        }

    def _normalize_bands(
        self,
        bands: (
            Mapping[str, tuple[float, float]]
            | tuple[Sequence[float], Sequence[float]]
            | None
        ),
    ) -> dict[str, tuple[float, float]]:
        if bands is None:
            return {name: (0.35, 0.65) for name in self.defect_names}
        if isinstance(bands, Mapping):
            return {
                name: (
                    float(bands.get(name, (0.35, 0.65))[0]),
                    float(bands.get(name, (0.35, 0.65))[1]),
                )
                for name in self.defect_names
            }
        tau_low, tau_high = bands
        if len(tau_low) != len(self.defect_names) or len(tau_high) != len(self.defect_names):
            raise ValueError("Conformal band sequences must match defect_names length.")
        return {
            name: (float(lo), float(hi))
            for name, lo, hi in zip(self.defect_names, tau_low, tau_high)
        }

    def compile(
        self,
        logits: Mapping[str, float] | Sequence[float],
        view_attns: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
        *,
        mahalanobis_distance: float | None = None,
        mean_energy: float | None = None,
        prompt_mismatch_prob: float = 0.0,
    ) -> dict[str, Any]:
        """Compile per-head logits, attentions, and OOD signals into a VisualCritique dict."""
        if not isinstance(logits, Mapping):
            if len(logits) != len(self.defect_names):
                raise ValueError(f"Expected {len(self.defect_names)} logits, got {len(logits)}.")
            logits_map = dict(zip(self.defect_names, logits))
        else:
            logits_map = dict(logits)

        if not isinstance(view_attns, Mapping):
            if len(view_attns) != len(self.defect_names):
                raise ValueError(
                    f"Expected {len(self.defect_names)} view_attns, got {len(view_attns)}."
                )
            attns_map = dict(zip(self.defect_names, view_attns))
        else:
            attns_map = dict(view_attns)

        defects: list[dict[str, Any]] = []
        ambiguous_heads: list[str] = []
        defect_probs: dict[str, float] = {}
        energy_terms: list[float] = []

        for name in self.defect_names:
            raw_logit = float(logits_map[name])
            temp = self.temperatures[name]
            scaled = raw_logit / temp
            prob = _sigmoid(scaled)
            defect_probs[name] = prob
            energy_terms.append(_log1pexp(scaled))

            tau_low, tau_high = self.conformal_bands[name]
            attn_vec = [float(a) for a in attns_map[name]]
            best_view_idx = max(range(len(attn_vec)), key=lambda i: attn_vec[i])
            primary_view = (
                self.view_names[best_view_idx]
                if best_view_idx < len(self.view_names)
                else f"VIEW_{best_view_idx}"
            )

            if prob >= tau_high:
                severity = (
                    "critical"
                    if (prob >= 0.85 or name in _CRITICAL_DEFECTS)
                    else "major"
                )
                defects.append(
                    {
                        "view": primary_view,
                        "severity": severity,
                        "category": name,
                        "description": (
                            f"Detected {name.replace('_', ' ')} "
                            f"(p={prob:.3f}, tau_high={tau_high:.3f}) in {primary_view}."
                        ),
                        "suggested_fix": _DEFECT_SUGGESTED_FIXES.get(name, ""),
                    }
                )
            elif prob > tau_low:
                ambiguous_heads.append(name)

        computed_mean_energy = (
            float(mean_energy)
            if mean_energy is not None
            else -(sum(energy_terms) / max(len(energy_terms), 1))
        )

        pm_prob = float(prompt_mismatch_prob)
        if pm_prob >= self.prompt_mismatch_threshold:
            defects.append(
                {
                    "view": self.view_names[0] if self.view_names else "HERO_3Q",
                    "severity": "major",
                    "category": "prompt_mismatch",
                    "description": (
                        f"Asset does not match target prompt (p={pm_prob:.3f})."
                    ),
                    "suggested_fix": "Regenerate or re-sculpt geometry to match the target prompt.",
                }
            )
        elif (
            self.prompt_mismatch_ambiguous_band[0]
            < pm_prob
            < self.prompt_mismatch_ambiguous_band[1]
        ):
            ambiguous_heads.append("prompt_mismatch")

        mahal_ood = (
            self.mahalanobis_threshold is not None
            and mahalanobis_distance is not None
            and float(mahalanobis_distance) > float(self.mahalanobis_threshold)
        )
        energy_ood = (
            self.energy_threshold is not None
            and computed_mean_energy > float(self.energy_threshold)
        )
        ood_flagged = bool(mahal_ood or energy_ood)
        escalate_to_vlm = bool(ambiguous_heads or ood_flagged)

        passed = len(defects) == 0
        if passed:
            overall_score = 100 if not escalate_to_vlm else 85
            summary = (
                "No calibrated visual defects detected."
                if not escalate_to_vlm
                else "No definite defects, but borderline/OOD signals flagged for VLM review."
            )
        else:
            penalty = sum(30 if d["severity"] == "critical" else 20 for d in defects)
            overall_score = max(0, min(100, 100 - penalty))
            cats = ", ".join(d["category"] for d in defects)
            summary = f"Detected {len(defects)} visual defect(s): {cats}."

        return {
            "schema_version": "1.0",
            "summary": summary,
            "defects": defects,
            "overall_score": overall_score,
            "passed": passed,
            "escalate_to_vlm": escalate_to_vlm,
            "ambiguous_heads": ambiguous_heads,
            "ood_flagged": ood_flagged,
            "defect_probs": defect_probs,
            "mean_energy": computed_mean_energy,
        }

    __call__ = compile
