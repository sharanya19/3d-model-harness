"""Losses, calibration, OOD detection, and 3D-safe augmentations for SigLIP2 Decision Model."""

from __future__ import annotations

import random
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageEnhance
from scipy.optimize import minimize, minimize_scalar
import torch
from torch import Tensor, nn
import torch.nn.functional as F

try:
    from sklearn.covariance import LedoitWolf as _SklearnLedoitWolf
except ImportError:  # pragma: no cover - fallback tested directly
    _SklearnLedoitWolf = None


def compute_effective_pos_weights(
    pos_counts: Tensor | np.ndarray | Sequence[float | int],
    beta: float = 0.99,
    normalize: bool = True,
) -> Tensor:
    """Compute Effective-Number positive class weights (Cui et al., CVPR 2019).

    Args:
        pos_counts: Per-class positive sample counts of shape ``[K]``.
        beta: Effective-number smoothing factor in ``[0, 1)``.
        normalize: If True, rescale weights so their mean equals 1.0.

    Returns:
        1D ``float32`` tensor of shape ``[K]``.
    """
    counts = torch.as_tensor(pos_counts, dtype=torch.float32)
    safe_counts = counts.clamp(min=1.0)
    effective_num = 1.0 - torch.pow(
        torch.tensor(beta, dtype=torch.float32), safe_counts
    )
    weights = (1.0 - beta) / effective_num.clamp(min=1e-8)
    weights = torch.where(counts > 0, weights, torch.ones_like(weights))
    if normalize and weights.numel() > 0:
        weights = weights / weights.mean().clamp(min=1e-8)
    return weights


class AsymmetricLoss(nn.Module):
    """Multi-label Asymmetric Loss (Ridnik et al., ICCV 2021) with optional positive weights."""

    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 0.0,
        clip: float = 0.05,
        eps: float = 1e-8,
        pos_weights: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.gamma_neg = float(gamma_neg)
        self.gamma_pos = float(gamma_pos)
        self.clip = float(clip)
        self.eps = float(eps)
        if pos_weights is not None:
            self.register_buffer(
                "pos_weights", torch.as_tensor(pos_weights, dtype=torch.float32)
            )
        else:
            self.pos_weights: Tensor | None = None

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """Compute mean ASL over ``[B, K]`` logits and binary targets."""
        targets_f = targets.to(device=logits.device, dtype=logits.dtype)

        x_sigmoid = torch.sigmoid(logits)
        xs_pos = x_sigmoid
        xs_neg = 1.0 - x_sigmoid

        if self.clip > 0.0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        los_pos = targets_f * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1.0 - targets_f) * torch.log(xs_neg.clamp(min=self.eps))

        if self.pos_weights is not None:
            pw = self.pos_weights.to(device=logits.device, dtype=logits.dtype)
            los_pos = los_pos * pw

        loss = -(los_pos + los_neg)

        if self.gamma_neg > 0.0 or self.gamma_pos > 0.0:
            pt = xs_pos * targets_f + xs_neg * (1.0 - targets_f)
            one_sided_gamma = (
                self.gamma_pos * targets_f + self.gamma_neg * (1.0 - targets_f)
            )
            one_sided_w = torch.pow((1.0 - pt).clamp(min=0.0), one_sided_gamma)
            loss = loss * one_sided_w

        return loss.mean()


class IndependentBinaryKLLoss(nn.Module):
    """Mode-covering per-head Bernoulli KL distillation loss: ``T^2 * KL(p_t || p_s)``."""

    def __init__(self, temperature: float = 2.0, eps: float = 1e-6) -> None:
        super().__init__()
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.temperature = float(temperature)
        self.eps = float(eps)

    def forward(self, student_logits: Tensor, teacher_probs: Tensor) -> Tensor:
        """Compute mean ``T^2 * KL(Bern(p_t) || Bern(sigmoid(z_s / T)))`` over ``[B, K]``."""
        t = self.temperature
        z_scaled = student_logits / t
        log_ps = F.logsigmoid(z_scaled)
        log_one_minus_ps = F.logsigmoid(-z_scaled)

        p_t = teacher_probs.to(
            device=student_logits.device, dtype=student_logits.dtype
        ).clamp(min=self.eps, max=1.0 - self.eps)
        one_minus_pt = 1.0 - p_t

        kl = p_t * (torch.log(p_t) - log_ps) + one_minus_pt * (
            torch.log(one_minus_pt) - log_one_minus_ps
        )
        return (t * t) * kl.mean()


def fit_per_head_temperature(
    logits: np.ndarray,
    targets: np.ndarray,
    bounds: tuple[float, float] = (0.25, 10.0),
) -> np.ndarray:
    """Fit per-head scalar temperature ``T_c`` minimizing binary NLL on a calibration split."""
    logits_arr = np.asarray(logits, dtype=np.float64)
    targets_arr = np.asarray(targets, dtype=np.float64)
    if logits_arr.ndim != 2 or targets_arr.shape != logits_arr.shape:
        raise ValueError(
            f"Expected 2D matching shapes, got {logits_arr.shape} and {targets_arr.shape}"
        )

    num_samples, num_heads = logits_arr.shape
    temps = np.ones(num_heads, dtype=np.float32)
    if num_samples == 0:
        return temps

    for c in range(num_heads):
        z = logits_arr[:, c]
        y = targets_arr[:, c]

        def _nll(temp: float) -> float:
            scaled = z / temp
            return float(np.mean(np.logaddexp(0.0, scaled) - y * scaled))

        res = minimize_scalar(_nll, bounds=bounds, method="bounded")
        temps[c] = float(res.x) if res.success else 1.0

    return temps


def fit_conformal_bands(
    probs: np.ndarray,
    targets: np.ndarray,
    max_clean_fp: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-head ``(tau_low, tau_high)`` conformal abstention thresholds.

    Predictions above ``tau_high`` are confident positives (with clean/negative FP
    controlled at ``<= max_clean_fp``), predictions below ``tau_low`` are confident
    negatives, and predictions in ``[tau_low, tau_high]`` are flagged ``"ambiguous"``.
    """
    probs_arr = np.asarray(probs, dtype=np.float64)
    targets_arr = np.asarray(targets, dtype=np.float64)
    if probs_arr.ndim != 2 or targets_arr.shape != probs_arr.shape:
        raise ValueError(
            f"Expected 2D matching shapes, got {probs_arr.shape} and {targets_arr.shape}"
        )

    num_heads = probs_arr.shape[1]
    tau_low = np.full(num_heads, 0.25, dtype=np.float32)
    tau_high = np.full(num_heads, 0.50, dtype=np.float32)

    for c in range(num_heads):
        neg_probs = probs_arr[targets_arr[:, c] == 0, c]
        pos_probs = probs_arr[targets_arr[:, c] == 1, c]

        if neg_probs.size > 0:
            n_neg = neg_probs.size
            q_level = min(1.0, np.ceil((n_neg + 1) * (1.0 - max_clean_fp)) / n_neg)
            sorted_neg = np.sort(neg_probs)
            idx = min(n_neg - 1, max(0, int(np.ceil(q_level * n_neg)) - 1))
            t_hi = float(np.clip(sorted_neg[idx], 0.5, 0.995))
        else:
            t_hi = 0.50

        if pos_probs.size > 0:
            t_lo = float(np.quantile(pos_probs, max_clean_fp))
            t_lo = float(np.clip(t_lo, 0.05, max(0.05, t_hi - 0.05)))
        else:
            t_lo = float(min(0.25, max(0.05, t_hi - 0.05)))

        tau_low[c] = t_lo
        tau_high[c] = t_hi

    return tau_low, tau_high


class LedoitWolfMahalanobisOOD:
    """Mahalanobis OOD detector fit on clean asset embeddings with Ledoit-Wolf shrinkage."""

    def __init__(self, percentile: float = 98.0, ridge_eps: float = 1e-4) -> None:
        self.percentile = float(percentile)
        self.ridge_eps = float(ridge_eps)
        self.mu_clean: np.ndarray | None = None
        self.precision: np.ndarray | None = None
        self.threshold: float = float("inf")

    def fit(self, clean_embeddings: np.ndarray) -> "LedoitWolfMahalanobisOOD":
        """Fit mean, precision matrix, and clean-distance threshold."""
        x = np.asarray(clean_embeddings, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] == 0:
            raise ValueError(f"Expected non-empty 2D embeddings, got shape {x.shape}")

        n_samples, dim = x.shape
        if _SklearnLedoitWolf is not None and n_samples >= 2:
            lw = _SklearnLedoitWolf().fit(x)
            self.mu_clean = np.asarray(lw.location_, dtype=np.float64)
            self.precision = np.asarray(lw.precision_, dtype=np.float64)
        else:
            self.mu_clean = x.mean(axis=0)
            xc = x - self.mu_clean[None, :]
            cov = (xc.T @ xc) / max(n_samples - 1, 1)
            diag_scale = max(float(np.trace(cov)) / max(dim, 1), 1.0)
            cov_reg = cov + (self.ridge_eps * diag_scale) * np.eye(dim, dtype=np.float64)
            self.precision = np.linalg.pinv(cov_reg)

        clean_dists = self.score(x)
        self.threshold = float(np.percentile(clean_dists, self.percentile))
        return self

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        """Return Mahalanobis distance ``D_M(h_asset)`` for each embedding row."""
        if self.mu_clean is None or self.precision is None:
            raise RuntimeError("LedoitWolfMahalanobisOOD must be fit before calling score().")

        x = np.asarray(embeddings, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        diff = x - self.mu_clean[None, :]
        sq = np.einsum("nd,dd,nd->n", diff, self.precision, diff)
        return np.sqrt(np.maximum(sq, 0.0))

    def is_ood(self, embeddings: np.ndarray) -> np.ndarray:
        """Return boolean mask where Mahalanobis distance exceeds ``threshold``."""
        return self.score(embeddings) > self.threshold

    def to_dict(self) -> dict[str, Any]:
        """Serialize fitted state to a JSON-compatible dict."""
        if self.mu_clean is None or self.precision is None:
            raise RuntimeError("Cannot serialize unfitted LedoitWolfMahalanobisOOD.")
        return {
            "percentile": self.percentile,
            "ridge_eps": self.ridge_eps,
            "threshold": self.threshold,
            "mu_clean": self.mu_clean.tolist(),
            "precision": self.precision.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LedoitWolfMahalanobisOOD":
        """Restore detector from a dict produced by ``to_dict()``."""
        obj = cls(
            percentile=float(data.get("percentile", 98.0)),
            ridge_eps=float(data.get("ridge_eps", 1e-4)),
        )
        obj.threshold = float(data["threshold"])
        obj.mu_clean = np.asarray(data["mu_clean"], dtype=np.float64)
        obj.precision = np.asarray(data["precision"], dtype=np.float64)
        return obj


def compute_mean_energy(
    logits: np.ndarray,
    temperatures: np.ndarray | float = 1.0,
) -> np.ndarray:
    """Compute K-invariant MeanEnergy: ``-(1/K) * sum_c log(1 + exp(z_c / T_c))``."""
    z = np.asarray(logits, dtype=np.float64)
    t = np.asarray(temperatures, dtype=np.float64)
    scaled = z / t
    return -np.mean(np.logaddexp(0.0, scaled), axis=-1)


class PlattPromptCalibrator:
    """2-parameter logistic calibrator for CPU-text ``prompt_mismatch``."""

    def __init__(self, l2_reg: float = 1e-4) -> None:
        self.l2_reg = float(l2_reg)
        self.coef: float = -5.0
        self.intercept: float = 1.0

    def fit(self, cos_sims: np.ndarray, is_mismatch: np.ndarray) -> "PlattPromptCalibrator":
        """Fit ``P(mismatch=1 | cos_sim) = sigmoid(coef * cos_sim + intercept)``."""
        s = np.asarray(cos_sims, dtype=np.float64).ravel()
        y = np.asarray(is_mismatch, dtype=np.float64).ravel()
        if s.size == 0 or s.size != y.size:
            raise ValueError(
                f"Expected non-empty matching 1D arrays, got {s.shape} and {y.shape}"
            )

        def _loss(params: np.ndarray) -> float:
            a, b = params[0], params[1]
            z = a * s + b
            nll = float(np.mean(np.logaddexp(0.0, z) - y * z))
            reg = 0.5 * self.l2_reg * float(a * a + b * b)
            return nll + reg

        res = minimize(_loss, x0=np.array([self.coef, self.intercept]), method="L-BFGS-B")
        if res.success:
            self.coef = float(res.x[0])
            self.intercept = float(res.x[1])
        return self

    def predict_proba(self, cos_sims: np.ndarray | float) -> np.ndarray:
        """Return calibrated mismatch probabilities in ``[0, 1]``."""
        s = np.asarray(cos_sims, dtype=np.float64)
        z = np.clip(self.coef * s + self.intercept, -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-z))

    def to_dict(self) -> dict[str, float]:
        """Serialize calibrator parameters to a JSON-compatible dict."""
        return {
            "l2_reg": self.l2_reg,
            "coef": self.coef,
            "intercept": self.intercept,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PlattPromptCalibrator":
        """Restore calibrator from a dict produced by ``to_dict()``."""
        obj = cls(l2_reg=float(data.get("l2_reg", 1e-4)))
        obj.coef = float(data["coef"])
        obj.intercept = float(data["intercept"])
        return obj


def _rand_uniform(
    rng: np.random.Generator | random.Random, low: float, high: float
) -> float:
    if isinstance(rng, random.Random):
        return rng.uniform(low, high)
    return float(rng.uniform(low, high))


def _rand_bool(rng: np.random.Generator | random.Random, prob: float = 0.5) -> bool:
    if isinstance(rng, random.Random):
        return rng.random() < prob
    return bool(rng.random() < prob)


def augment_views_3d_safe(
    views: dict[str, Image.Image],
    rng: np.random.Generator | random.Random | None = None,
) -> dict[str, Image.Image]:
    """Apply label-preserving 3D-safe augmentations across canonical views.

    Applies mild brightness/contrast (``0.90..1.10``), subtle aspect-preserving zoom
    (``<= 4%``), and 50% paired horizontal flip with ``LEFT`` <-> ``RIGHT`` key swap.
    Never applies 90-degree rotations, aggressive crops, or aspect-ratio warps.
    """
    gen: np.random.Generator | random.Random = (
        rng if rng is not None else np.random.default_rng()
    )

    brightness = _rand_uniform(gen, 0.90, 1.10)
    contrast = _rand_uniform(gen, 0.90, 1.10)
    zoom_crop_frac = _rand_uniform(gen, 0.0, 0.04)
    do_flip = _rand_bool(gen, 0.5)

    out: dict[str, Image.Image] = {}
    for view_name, img in views.items():
        aug = ImageEnhance.Brightness(img).enhance(brightness)
        aug = ImageEnhance.Contrast(aug).enhance(contrast)

        if zoom_crop_frac > 1e-4:
            w, h = aug.size
            dx = int(round(w * zoom_crop_frac * 0.5))
            dy = int(round(h * zoom_crop_frac * 0.5))
            if dx > 0 and dy > 0 and (w - 2 * dx) > 0 and (h - 2 * dy) > 0:
                aug = aug.crop((dx, dy, w - dx, h - dy)).resize(
                    (w, h), resample=Image.Resampling.BICUBIC
                )

        if do_flip:
            aug = aug.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        out[view_name] = aug

    if do_flip and "LEFT" in out and "RIGHT" in out:
        out["LEFT"], out["RIGHT"] = out["RIGHT"], out["LEFT"]

    return out


__all__ = [
    "AsymmetricLoss",
    "IndependentBinaryKLLoss",
    "LedoitWolfMahalanobisOOD",
    "PlattPromptCalibrator",
    "augment_views_3d_safe",
    "compute_effective_pos_weights",
    "compute_mean_energy",
    "fit_conformal_bands",
    "fit_per_head_temperature",
]
