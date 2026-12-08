"""Local RTX 4050 LoRA fine-tuning & calibration of LiquidAI/d1-omni-600M on dataset_v5.

Architecture strategy (6 GB VRAM safe):
- Freeze `audio` (112M, moved to CPU during training to save ~224 MB VRAM)
- Freeze `vision.tower` (94M SigLIP2 NaFlex) to preserve real-world visual generalization & keep VRAM < 3.5 GB
- Train `vision.projector` (2-layer GELU MLP) + `encoder` LoRA (r=8 on LFM2.5 trunk) + `head` (2-layer DecisionHead)
- Loss: gentle sqrt class-weighted BCE on all 4 noul questions + Hydrogen teacher soft-label KD (lambda=0.25)
- Leak-free 80/20 GroupShuffleSplit by mesh_uid -> fit per-question thresholds tau_q on calib_val (clean FP <= 5%)
- Merge LoRA weights back into model.encoder and verify native `model.system_one(...)` on blind eval (n=80) & real inputs (n=5).
"""

from __future__ import annotations

import copy
import importlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from peft import LoraConfig, inject_adapter_in_model
from sklearn.model_selection import GroupShuffleSplit
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from transformers import AutoModel

DATASET_DIR = Path(
    r"C:\Users\sharanya\.gemini\antigravity\brain\bf9d017b-622a-45e2-a1d5-323aafd010c8\scratch\colab_visual_audit\dataset_v5"
)
TEACHER_LABELS_PATH = Path(r"F:\tmp\siglip2_teacher_shards\teacher_soft_labels.jsonl")
OUT_MODEL_DIR = Path(r"F:\models\d1_omni_600m_somi")
OUT_RESULTS_PATH = Path(r"F:\tmp\d1_omni_600m_finetuned_results.json")
MODEL_ID = "LiquidAI/d1-omni-600M"

QUESTION_KEYS = [
    "prompt_match",
    "orientation",
    "completeness_proportions",
    "surface_material",
]

SEED = 42
EPOCHS = 6
GRAD_ACCUM = 8
LR_LORA = 2e-4
LR_HEAD_PROJ = 1e-4
WEIGHT_DECAY = 0.01
LAMBDA_KD = 0.25
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _extract_prompt(user_prompt: str) -> str:
    m = re.search(r"Prompt:\s*(.+)", user_prompt)
    return m.group(1).strip() if m else "3D asset"


def _row_defect_flags(row: dict[str, Any]) -> dict[str, bool]:
    rid = row["id"].lower()
    tgt = row["target_json"]
    if tgt["passed"]:
        return {k: False for k in QUESTION_KEYS}
    cats = {d.get("category", "").lower() for d in tgt.get("defects", [])}
    desc = (
        tgt.get("summary", "")
        + " "
        + " ".join(d.get("description", "") for d in tgt.get("defects", []))
    ).lower()
    is_pm = ("prompt_mismatch" in rid) or ("real_01_cube" in rid)
    is_orient = ("wrong_orientation" in rid) or ("sideways" in desc) or ("90 degrees" in desc)
    is_comp = (
        ("limb_stump_truncate" in rid)
        or ("part_truncate" in rid)
        or ("scale_squash" in rid)
        or ("truncated" in desc)
        or ("squash" in desc)
        or ("missing_part" in cats)
        or ("proportions" in cats)
    )
    is_surf = (
        ("melted_clay" in rid)
        or ("seam_tear" in rid)
        or ("missing_material" in rid)
        or ("glare_blowout" in rid)
        or ("uv_border_flash" in rid)
        or ("neck_flash" in rid)
        or ("face_glare" in rid)
        or ("melted" in desc)
        or bool(cats & {"surface_artifact", "seam_split", "texture", "uv_bleed"})
    )
    if not (is_pm or is_orient or is_comp or is_surf):
        is_surf = True
    return {
        "prompt_match": is_pm,
        "orientation": is_orient,
        "completeness_proportions": is_comp,
        "surface_material": is_surf,
    }


def _row_class_tag(row: dict[str, Any]) -> str:
    if row["target_json"]["passed"]:
        return "clean"
    for k in [
        "wrong_orientation",
        "limb_stump_truncate",
        "part_truncate",
        "melted_clay_surface",
        "scale_squash",
        "seam_tear",
        "missing_material",
        "glare_blowout",
        "uv_border_flash",
        "prompt_mismatch",
    ]:
        if k in row["id"]:
            return k
    return "other"


def build_questions(prompt: str, variant: int = 0) -> dict[str, dict[str, Any]]:
    """Canonical (variant=0) plus 2 paraphrase variants for D2 robustness during training."""
    if variant == 1:
        return {
            "prompt_match": {
                "type": "noul",
                "instructions": f"Is the rendered 3D object a different subject than the prompt '{prompt}'?",
                "criteria": {
                    "true": "Wrong object or subject that contradicts the prompt",
                    "false": "Matches the requested object in the prompt",
                },
            },
            "orientation": {
                "type": "noul",
                "instructions": "Is this 3D model tipped sideways (90 degrees) or flipped upside-down?",
                "criteria": {
                    "true": "Sideways, fallen over, or inverted orientation",
                    "false": "Upright in normal canonical pose",
                },
            },
            "completeness_proportions": {
                "type": "noul",
                "instructions": "Are limbs or halves cut off/missing, or is the model squashed flat along one axis?",
                "criteria": {
                    "true": "Missing/truncated geometry or severely squashed proportions",
                    "false": "Intact geometry and normal proportions",
                },
            },
            "surface_material": {
                "type": "noul",
                "instructions": "Are there surface defects such as melted clay lumps, vertical seam splits, bright magenta missing textures, blown-out white glare, or white UV seam flashes?",
                "criteria": {
                    "true": "Visible surface, seam, glare, magenta texture, or UV flash defect",
                    "false": "Clean surface shading and intact materials",
                },
            },
        }
    if variant == 2:
        return {
            "prompt_match": {
                "type": "noul",
                "instructions": f"Does the 3D asset mismatch the target description '{prompt}'?",
                "criteria": {
                    "true": "Mismatches the requested subject",
                    "false": "Correctly depicts the requested subject",
                },
            },
            "orientation": {
                "type": "noul",
                "instructions": "Does the 3D asset suffer from wrong orientation (lying on its side or upside-down)?",
                "criteria": {
                    "true": "Misoriented sideways or upside-down",
                    "false": "Properly upright",
                },
            },
            "completeness_proportions": {
                "type": "noul",
                "instructions": "Does the 3D mesh show truncated parts, missing limbs, or unnatural scale squashing?",
                "criteria": {
                    "true": "Truncated, incomplete, or squashed",
                    "false": "Complete and well-proportioned",
                },
            },
            "surface_material": {
                "type": "noul",
                "instructions": "Do you see melted blobby geometry, open seam tears, unmapped magenta material, harsh white glare blowout, or white UV border artifacts?",
                "criteria": {
                    "true": "Contains surface, material, glare, or UV defects",
                    "false": "Clean surface and textures",
                },
            },
        }
    # Canonical variant 0 (identical to d1_omni_eval.py)
    return {
        "prompt_match": {
            "type": "noul",
            "instructions": f"Does the 3D asset in the contact sheet fail to match the requested prompt '{prompt}' (prompt mismatch)?",
            "criteria": {
                "true": "Does NOT match the requested prompt (wrong object/subject)",
                "false": "Matches the requested prompt",
            },
        },
        "orientation": {
            "type": "noul",
            "instructions": "Is the 3D asset rotated 90 degrees onto its side or upside-down instead of standing upright?",
            "criteria": {
                "true": "Lying sideways, tipped 90 degrees, or upside-down",
                "false": "Standing upright in normal canonical orientation",
            },
        },
        "completeness_proportions": {
            "type": "noul",
            "instructions": "Does the 3D asset have truncated/missing limbs or halves, or severe horizontal scale squashing?",
            "criteria": {
                "true": "Truncated/missing parts or severely squashed proportions",
                "false": "Complete geometry with normal proportions",
            },
        },
        "surface_material": {
            "type": "noul",
            "instructions": "Does the 3D asset have melted clay blobbing, vertical seam tears/holes, missing bright magenta texture, harsh white glare blowout, or bright white UV border flashes?",
            "criteria": {
                "true": "Has visible melted clay, seam tear, magenta missing texture, glare blowout, or UV flash",
                "false": "Clean surface and materials",
            },
        },
    }


def load_teacher_soft_targets(path: Path) -> dict[str, dict[str, float]]:
    """Map Hydrogen teacher 9-class soft probs to our 3 visual question soft targets."""
    if not path.exists():
        return {}
    out: dict[str, dict[str, float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        p = rec.get("probs", {})
        if not p:
            continue
        out[rec["id"]] = {
            "orientation": float(p.get("wrong_orientation", 0.02)),
            "completeness_proportions": float(
                max(
                    p.get("limb_stump_truncate", 0.02),
                    p.get("part_truncate", 0.02),
                    p.get("scale_squash", 0.02),
                )
            ),
            "surface_material": float(
                max(
                    p.get("melted_clay_surface", 0.02),
                    p.get("seam_tear", 0.02),
                    p.get("missing_material", 0.02),
                    p.get("glare_blowout", 0.02),
                    p.get("uv_border_flash", 0.02),
                )
            ),
        }
    return out


def grouped_split_train_calib(rows: list[dict[str, Any]], test_size: float = 0.20) -> tuple[list[int], list[int]]:
    """Leak-free grouped split by mesh_uid ensuring all 4 questions + clean appear in both splits."""
    groups = np.asarray([r.get("mesh_uid", r["id"]) for r in rows])
    y = np.asarray(
        [[1.0 if _row_defect_flags(r)[k] else 0.0 for k in QUESTION_KEYS] for r in rows],
        dtype=np.float32,
    )
    is_clean = np.asarray([1.0 if r["target_json"]["passed"] else 0.0 for r in rows], dtype=np.float32)
    dummy = np.zeros(len(rows))
    for seed in range(200):
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        tr_idx, cal_idx = next(gss.split(dummy, groups=groups))
        if (
            np.all(y[tr_idx].sum(axis=0) >= 4)
            and np.all(y[cal_idx].sum(axis=0) >= 2)
            and is_clean[tr_idx].sum() >= 20
            and is_clean[cal_idx].sum() >= 10
        ):
            return tr_idx.tolist(), cal_idx.tolist()
    raise RuntimeError("Could not find a valid grouped split")


def get_d1_helpers(model: Any):
    """Import sibling prompt/vision helpers directly from the loaded model's dynamic module."""
    pkg = model.__class__.__module__.rsplit(".", 1)[0]
    prompt_mod = importlib.import_module(f"{pkg}.prompt")
    vision_mod = importlib.import_module(f"{pkg}.vision")
    modeling_mod = importlib.import_module(f"{pkg}.modeling_d1")
    return prompt_mod, vision_mod, modeling_mod


def encode_image_prefix_from_cached(
    model: Any,
    cached_entry: tuple[torch.Tensor, list[list[int]]],
    device: torch.device,
) -> torch.Tensor:
    """Run differentiable vision.projector on pre-cached frozen SigLIP2 tile hidden states."""
    hidden_cpu, spatial_shapes = cached_entry
    proj_dtype = next(model.vision.projector.parameters()).dtype
    hidden = hidden_cpu.to(device=device, dtype=proj_dtype, non_blocking=True)
    out = []
    for i, (h, w) in enumerate(spatial_shapes):
        crop_feat = hidden[i : i + 1, : h * w].reshape(1, h, w, -1)
        out.append(model.vision.projector(crop_feat))
    return torch.cat(out, dim=1)  # [1, P, D]


def trunk_forward_checkpointed(
    trunk: Any,
    h: torch.Tensor,
    pad: torch.Tensor,
    prefix: torch.Tensor,
    use_ckpt: bool,
) -> torch.Tensor:
    """Identical to Trunk.forward() with per-layer gradient checkpointing during training."""
    batch, length, _ = h.shape
    t = torch.arange(length, device=h.device)[None]
    media_query = t < prefix[:, None]
    text_key = t >= prefix[:, None]
    neg = max(-1e9, torch.finfo(h.dtype).min)
    mask = torch.zeros(batch, 1, length, length, device=h.device, dtype=h.dtype)
    mask = mask + ((~pad).float() * neg).to(h.dtype)[:, None, None, :]
    mask = mask.masked_fill((media_query[:, :, None] & text_key[:, None, :])[:, None], neg)
    keep_right = (t != prefix[:, None] - 1).to(h.dtype)
    padf = pad.to(h.dtype)
    cos, sin = trunk.rope(length, h)

    def _run_layer(layer, x_in):
        x = layer.operator_norm(x_in)
        if layer.is_attention_layer:
            x = layer.self_attn(x, cos, sin, mask)
        else:
            x = layer.conv(x, padf, keep_right)
        x_in = x_in + x
        return x_in + layer.feed_forward(layer.ffn_norm(x_in))

    for layer in trunk.layers:
        if use_ckpt and h.requires_grad:
            h = grad_checkpoint(_run_layer, layer, h, use_reentrant=False)
        else:
            h = _run_layer(layer, h)
    return trunk.embedding_norm(h)


def forward_asset_logits(
    model: Any,
    prompt_mod: Any,
    modeling_mod: Any,
    cached_vision: tuple[torch.Tensor, list[list[int]]],
    prompt: str,
    device: torch.device,
    variant: int = 0,
    use_ckpt: bool = False,
) -> torch.Tensor:
    """Differentiable forward pass for 1 asset across all 4 noul questions -> log-odds [4]."""
    tok = model.tokenizer
    questions_map = build_questions(prompt, variant=variant)
    questions = [prompt_mod.as_question(questions_map[k]) for k in QUESTION_KEYS]
    state = f"3D asset multi-view contact sheet. Requested prompt: {prompt}"

    prefix = encode_image_prefix_from_cached(model, cached_vision, device)  # [1, P, D]
    p_len = prefix.shape[1]
    max_len = min(model.config.image_text_length, model.config.max_length - p_len)
    seqs_enc = [prompt_mod.encode(tok, state, q, max_len, modeling_mod.YES_NO, False) for q in questions]

    enc_dtype = model.encoder.embed_tokens.weight.dtype
    prefix_cast = prefix[0].to(enc_dtype)  # [P, D]

    seqs, lengths, offsets = [], [], []
    for ids, _markers in seqs_enc:
        text_emb = model.encoder.embed_tokens(torch.tensor(ids, device=device))
        seqs.append(torch.cat([prefix_cast, text_emb], dim=0))
        offsets.append(p_len)
        lengths.append(len(ids))

    h = nn.utils.rnn.pad_sequence(seqs, batch_first=True)
    total = torch.tensor([len(s) for s in seqs], device=device)
    pad = torch.arange(h.shape[1], device=device)[None] < total[:, None]
    h = trunk_forward_checkpointed(model.encoder, h, pad, torch.tensor(offsets, device=device), use_ckpt=use_ckpt)

    text = nn.utils.rnn.pad_sequence(
        [h[i, o : o + n] for i, (o, n) in enumerate(zip(offsets, lengths))],
        batch_first=True,
    )
    k_max = max(len(m) for _, m in seqs_enc)
    text_pad = torch.arange(text.shape[1], device=device)[None] < torch.tensor(lengths, device=device)[:, None]
    marker_pos = torch.zeros(len(questions), k_max, dtype=torch.long, device=device)
    marker_mask = torch.zeros(len(questions), k_max, dtype=torch.bool, device=device)
    for i, (_ids, markers) in enumerate(seqs_enc):
        marker_pos[i, : len(markers)] = torch.tensor(markers, device=device)
        marker_mask[i, : len(markers)] = True
    qtype = torch.tensor([prompt_mod.QTYPES[q.type] for q in questions], device=device)

    head_dtype = next(model.head.parameters()).dtype
    logits = model.head(text.to(head_dtype), text_pad, marker_pos, marker_mask, qtype)  # [4, 2] float32
    return logits[:, 1] - logits[:, 0]


@torch.no_grad()
def precompute_vision_cache(
    model: Any,
    vision_mod: Any,
    rows: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, tuple[torch.Tensor, list[list[int]]]]:
    """Run frozen SigLIP2 vision tower once per unique image and cache compact FP16 tile states in CPU RAM."""
    model.vision.tower.eval()
    tower_param = next(model.vision.tower.parameters())
    cache: dict[str, tuple[torch.Tensor, list[list[int]]]] = {}
    t0 = time.perf_counter()
    for i, row in enumerate(rows):
        rel = row["image_relpath"]
        if rel in cache:
            continue
        img = Image.open(DATASET_DIR / rel).convert("RGB")
        inputs = vision_mod.preprocess(img)
        inputs = {
            k: v.to(device, dtype=tower_param.dtype if k == "pixel_values" else v.dtype)
            for k, v in inputs.items()
        }
        hidden = model.vision.tower(**inputs).last_hidden_state.to(torch.float16).cpu()
        shapes = inputs["spatial_shapes"].tolist()
        cache[rel] = (hidden, shapes)
        if (i + 1) % 100 == 0 or (i + 1) == len(rows):
            print(f"  [VisionCache] {i+1}/{len(rows)} cached ({time.perf_counter()-t0:.1f}s)", flush=True)
    return cache


@torch.no_grad()
def predict_split_probs(
    model: Any,
    prompt_mod: Any,
    modeling_mod: Any,
    vision_cache: dict[str, tuple[torch.Tensor, list[list[int]]]],
    rows: list[dict[str, Any]],
    device: torch.device,
) -> tuple[np.ndarray, list[float]]:
    """Run eval forward pass (no grad) -> probs [N, 4] and latencies_ms."""
    model.encoder.eval()
    model.vision.projector.eval()
    model.head.eval()
    probs_all = np.zeros((len(rows), len(QUESTION_KEYS)), dtype=np.float32)
    times_ms: list[float] = []
    for i, row in enumerate(rows):
        prompt = _extract_prompt(row["user_prompt"])
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            log_odds = forward_asset_logits(
                model,
                prompt_mod,
                modeling_mod,
                vision_cache[row["image_relpath"]],
                prompt,
                device,
                variant=0,
                use_ckpt=False,
            )
        p = torch.sigmoid(log_odds.float()).cpu().numpy()
        torch.cuda.synchronize(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        probs_all[i] = p
    return probs_all, times_ms


def evaluate_with_thresholds(
    rows: list[dict[str, Any]],
    probs: np.ndarray,
    thresholds: dict[str, float],
    times_ms: list[float],
    label: str,
) -> dict[str, Any]:
    per_q = defaultdict(lambda: [0, 0])
    per_class = defaultdict(lambda: [0, 0])
    asset_ok = 0
    clean_tot = 0
    clean_fp = 0
    details = []

    for i, row in enumerate(rows):
        flags = _row_defect_flags(row)
        p_map = {k: float(probs[i, j]) for j, k in enumerate(QUESTION_KEYS)}
        pred_flags = {k: p_map[k] >= thresholds[k] for k in QUESTION_KEYS}
        for k in QUESTION_KEYS:
            per_q[k][0] += int(pred_flags[k] == flags[k])
            per_q[k][1] += 1

        gt_passed = bool(row["target_json"]["passed"])
        pred_passed = not any(pred_flags.values())
        asset_ok += int(pred_passed == gt_passed)
        if gt_passed:
            clean_tot += 1
            clean_fp += int(not pred_passed)

        tag = _row_class_tag(row)
        per_class[tag][0] += int(pred_passed == gt_passed)
        per_class[tag][1] += 1

        details.append(
            {
                "id": row["id"],
                "gt_passed": gt_passed,
                "pred_passed": pred_passed,
                "probs": {k: round(v, 4) for k, v in p_map.items()},
                "latency_ms": round(times_ms[i], 1) if i < len(times_ms) else 0.0,
            }
        )

    return {
        "label": label,
        "n": len(rows),
        "thresholds": {k: round(v, 4) for k, v in thresholds.items()},
        "asset_passed_acc_pct": round(100.0 * asset_ok / max(len(rows), 1), 2),
        "clean_halluc_pct": round(100.0 * clean_fp / max(clean_tot, 1), 2) if clean_tot else None,
        "mean_latency_ms": round(float(np.mean(times_ms)), 1) if times_ms else 0.0,
        "per_question_acc_pct": {
            k: round(100.0 * v[0] / max(v[1], 1), 2) for k, v in sorted(per_q.items())
        },
        "per_class_acc": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per_class.items())},
        "details": details,
    }


def fit_calibrated_thresholds(
    calib_rows: list[dict[str, Any]],
    calib_probs: np.ndarray,
    max_clean_fp_rate: float = 0.05,
) -> dict[str, float]:
    """Coordinate ascent on calib_val to maximize asset accuracy with clean FP <= max_clean_fp_rate."""
    gt_passed = np.asarray([bool(r["target_json"]["passed"]) for r in calib_rows], dtype=bool)
    clean_mask = gt_passed
    defect_mask = ~gt_passed
    n_clean = int(clean_mask.sum())
    max_clean_fp = max(1, int(math.floor(max_clean_fp_rate * n_clean)))

    # Initialize each threshold at the 98th percentile of clean probabilities (at least 0.50)
    taus = np.array(
        [max(0.50, float(np.quantile(calib_probs[clean_mask, j], 0.96))) for j in range(len(QUESTION_KEYS))],
        dtype=np.float32,
    )
    grid = np.linspace(0.25, 0.95, 71)

    def score_taus(t_vec: np.ndarray) -> tuple[float, int, float]:
        pred_defect = np.any(calib_probs >= t_vec[None, :], axis=1)
        clean_fp = int(pred_defect[clean_mask].sum())
        acc = float(np.mean((~pred_defect) == gt_passed))
        def_rec = float(pred_defect[defect_mask].mean()) if defect_mask.any() else 0.0
        # Heavy penalty if clean_fp exceeds budget
        penalty = 0.0 if clean_fp <= max_clean_fp else (clean_fp - max_clean_fp) * 0.25
        return acc - penalty + 0.02 * def_rec, clean_fp, acc

    best_obj, _, _ = score_taus(taus)
    for _round in range(4):
        improved = False
        for j in range(len(QUESTION_KEYS)):
            best_t = taus[j]
            for cand in grid:
                trial = taus.copy()
                trial[j] = cand
                obj, _, _ = score_taus(trial)
                if obj > best_obj + 1e-6:
                    best_obj = obj
                    best_t = cand
                    improved = True
            taus[j] = best_t
        if not improved:
            break

    return {k: float(taus[j]) for j, k in enumerate(QUESTION_KEYS)}


def merge_lora_in_place(module: nn.Module) -> int:
    """Merge PEFT LoRA Linear adapters in-place so native model.system_one() runs with zero overhead."""
    merged = 0
    for child in module.modules():
        if hasattr(child, "merge") and callable(child.merge) and hasattr(child, "lora_A"):
            child.merge()
            merged += 1
    return merged


def main() -> None:
    os.environ["HF_HOME"] = r"F:\tmp\hf_cache"
    os.environ["HF_HUB_OFFLINE"] = "1"
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required for local fine-tuning"
    torch.cuda.reset_peak_memory_stats(device)

    train_all = [
        json.loads(l)
        for l in (DATASET_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    eval_rows = [
        json.loads(l)
        for l in (DATASET_DIR / "eval.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    real_rows = [
        json.loads(l)
        for l in (DATASET_DIR / "real_inputs_val.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    teacher_map = load_teacher_soft_targets(TEACHER_LABELS_PATH)

    tr_idx, cal_idx = grouped_split_train_calib(train_all, test_size=0.20)
    train_rows = [train_all[i] for i in tr_idx]
    calib_rows = [train_all[i] for i in cal_idx]
    print(
        f"[Split] train_fit={len(train_rows)} | calib_val={len(calib_rows)} | "
        f"blind_eval={len(eval_rows)} | real={len(real_rows)} | teacher_soft={len(teacher_map)}",
        flush=True,
    )

    # Compute gentle sqrt positive class weights on train_fit only
    y_tr = np.asarray(
        [[1.0 if _row_defect_flags(r)[k] else 0.0 for k in QUESTION_KEYS] for r in train_rows],
        dtype=np.float32,
    )
    pos_counts = y_tr.sum(axis=0)
    neg_counts = len(train_rows) - pos_counts
    pos_weights = np.clip(np.sqrt(neg_counts / np.maximum(pos_counts, 1.0)), 1.0, 5.0)
    pos_weight_t = torch.tensor(pos_weights, dtype=torch.float32, device=device)
    print(
        "[ClassBalance] pos_counts="
        + str({k: int(pos_counts[j]) for j, k in enumerate(QUESTION_KEYS)})
        + " | pos_weights="
        + str({k: round(float(pos_weights[j]), 2) for j, k in enumerate(QUESTION_KEYS)}),
        flush=True,
    )

    print(f"Loading {MODEL_ID} in float16 on {device}...", flush=True)
    model = AutoModel.from_pretrained(
        MODEL_ID, trust_remote_code=True, dtype=torch.float16, local_files_only=True
    ).to(device)
    prompt_mod, vision_mod, modeling_mod = get_d1_helpers(model)

    # 1. Freeze everything first
    for p in model.parameters():
        p.requires_grad = False

    # Move unused audio tower to CPU during training to save ~224 MB VRAM
    model.audio.to("cpu")
    torch.cuda.empty_cache()

    # Pre-cache frozen SigLIP2 tile hidden states once (~12s), then offload vision.tower to CPU during training
    vision_cache = precompute_vision_cache(model, vision_mod, train_all, device)
    model.vision.tower.to("cpu")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    # 2. Inject PEFT LoRA into LFM2.5 trunk (model.encoder)
    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"],
        bias="none",
    )
    inject_adapter_in_model(lora_cfg, model.encoder)
    # Ensure LoRA parameters are float32 master weights
    lora_params = []
    for name, p in model.encoder.named_parameters():
        if "lora_" in name:
            p.data = p.data.float()
            p.requires_grad = True
            lora_params.append(p)

    # 3. Unfreeze vision.projector and decision head in float32
    model.vision.projector.float()
    model.head.float()
    head_proj_params = []
    for mod in (model.vision.projector, model.head):
        for p in mod.parameters():
            p.requires_grad = True
            head_proj_params.append(p)

    n_lora = sum(p.numel() for p in lora_params)
    n_hp = sum(p.numel() for p in head_proj_params)
    n_tot = sum(p.numel() for p in model.parameters())
    print(
        f"[Params] LoRA={n_lora/1e6:.2f}M | Projector+Head={n_hp/1e6:.2f}M | "
        f"TotalTrainable={(n_lora+n_hp)/1e6:.2f}M / {n_tot/1e6:.1f}M",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": LR_LORA},
            {"params": head_proj_params, "lr": LR_HEAD_PROJ},
        ],
        weight_decay=WEIGHT_DECAY,
    )
    total_steps = math.ceil(len(train_rows) / GRAD_ACCUM) * EPOCHS
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1), eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda")

    best_calib_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    history = []

    t_train_start = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.encoder.train()
        model.vision.projector.train()
        model.head.train()
        model.vision.tower.eval()
        order = list(range(len(train_rows)))
        random.shuffle(order)

        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_kd_used = 0
        t_ep = time.perf_counter()

        for step_idx, idx in enumerate(order):
            row = train_rows[idx]
            prompt = _extract_prompt(row["user_prompt"])
            flags = _row_defect_flags(row)
            y_hard = torch.tensor(
                [1.0 if flags[k] else 0.0 for k in QUESTION_KEYS],
                dtype=torch.float32,
                device=device,
            )
            variant = random.choice([0, 0, 1, 2])  # 50% canonical, 50% paraphrase

            with torch.amp.autocast("cuda", dtype=torch.float16):
                log_odds = forward_asset_logits(
                    model,
                    prompt_mod,
                    modeling_mod,
                    vision_cache[row["image_relpath"]],
                    prompt,
                    device,
                    variant=variant,
                    use_ckpt=True,
                )
            log_odds_f = log_odds.float()
            loss_bce = F.binary_cross_entropy_with_logits(
                log_odds_f, y_hard, pos_weight=pos_weight_t
            )
            loss = loss_bce

            if row["id"] in teacher_map:
                t_soft = teacher_map[row["id"]]
                y_soft = torch.tensor(
                    [t_soft["orientation"], t_soft["completeness_proportions"], t_soft["surface_material"]],
                    dtype=torch.float32,
                    device=device,
                )
                loss_kd = F.binary_cross_entropy_with_logits(log_odds_f[1:], y_soft)
                loss = loss + LAMBDA_KD * loss_kd
                n_kd_used += 1

            scaler.scale(loss / GRAD_ACCUM).backward()
            running_loss += float(loss.item())

            if (step_idx + 1) % GRAD_ACCUM == 0 or (step_idx + 1) == len(order):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(lora_params + head_proj_params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            if epoch == 1 and (step_idx + 1) in (32, 128, len(order)):
                cur_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
                print(
                    f"  [Ep1 step {step_idx+1}/{len(order)}] elapsed={time.perf_counter()-t_ep:.1f}s peakVRAM={cur_mb:.0f}MB",
                    flush=True,
                )

        ep_s = time.perf_counter() - t_ep
        avg_loss = running_loss / max(len(order), 1)

        # Evaluate on calib_val
        calib_probs, calib_times = predict_split_probs(model, prompt_mod, modeling_mod, vision_cache, calib_rows, device)
        raw_cal = evaluate_with_thresholds(
            calib_rows, calib_probs, {k: 0.5 for k in QUESTION_KEYS}, calib_times, f"calib_ep{epoch}_raw"
        )
        cal_taus = fit_calibrated_thresholds(calib_rows, calib_probs, max_clean_fp_rate=0.05)
        cal_res = evaluate_with_thresholds(calib_rows, calib_probs, cal_taus, calib_times, f"calib_ep{epoch}_cal")

        # Selection score: calibrated calib_val asset acc (penalize if clean_halluc > 5%)
        sel_score = cal_res["asset_passed_acc_pct"] - max(0.0, (cal_res["clean_halluc_pct"] or 0.0) - 5.0) * 2.0
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        print(
            f"[Epoch {epoch}/{EPOCHS}] loss={avg_loss:.4f} (kd={n_kd_used}) time={ep_s:.1f}s | "
            f"calib_raw={raw_cal['asset_passed_acc_pct']}% (halluc={raw_cal['clean_halluc_pct']}%) | "
            f"calib_cal={cal_res['asset_passed_acc_pct']}% (halluc={cal_res['clean_halluc_pct']}%) | "
            f"peakVRAM={peak_mb:.0f}MB",
            flush=True,
        )
        history.append(
            {
                "epoch": epoch,
                "loss": round(avg_loss, 4),
                "epoch_s": round(ep_s, 1),
                "calib_raw_acc": raw_cal["asset_passed_acc_pct"],
                "calib_raw_halluc": raw_cal["clean_halluc_pct"],
                "calib_cal_acc": cal_res["asset_passed_acc_pct"],
                "calib_cal_halluc": cal_res["clean_halluc_pct"],
                "sel_score": round(sel_score, 2),
            }
        )

        if sel_score > best_calib_score:
            best_calib_score = sel_score
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
                if ("lora_" in k) or k.startswith("vision.projector.") or k.startswith("head.")
            }

    total_train_s = time.perf_counter() - t_train_start
    print(f"\n[Best] Restoring best checkpoint from Epoch {best_epoch} (calib_score={best_calib_score:.2f}) | total_train={total_train_s:.1f}s", flush=True)
    assert best_state is not None
    model.load_state_dict(best_state, strict=False)

    # Fit final calibrated thresholds on calib_val using best checkpoint
    calib_probs, calib_times = predict_split_probs(model, prompt_mod, modeling_mod, vision_cache, calib_rows, device)
    final_taus = fit_calibrated_thresholds(calib_rows, calib_probs, max_clean_fp_rate=0.05)
    calib_summary = evaluate_with_thresholds(calib_rows, calib_probs, final_taus, calib_times, "calib_val_best")

    # Merge LoRA weights into model.encoder & restore float16 + vision.tower + audio for native system_one()
    n_merged = merge_lora_in_place(model.encoder)
    model.vision.tower.to(device=device, dtype=torch.float16)
    model.vision.projector.half()
    model.head.half()
    model.audio.to(device=device, dtype=torch.float16)
    del vision_cache
    torch.cuda.empty_cache()
    model.encoder.eval()
    model.vision.projector.eval()
    model.head.eval()
    print(f"[Merge] Merged {n_merged} LoRA layers into model.encoder and restored float16 + vision.tower + audio.", flush=True)

    # Blind evaluation via NATIVE model.system_one()!
    def eval_native(rows: list[dict[str, Any]], label: str) -> tuple[np.ndarray, list[float]]:
        probs_arr = np.zeros((len(rows), len(QUESTION_KEYS)), dtype=np.float32)
        t_list: list[float] = []
        for i, row in enumerate(rows):
            img = Image.open(DATASET_DIR / row["image_relpath"]).convert("RGB")
            prompt = _extract_prompt(row["user_prompt"])
            questions = build_questions(prompt, variant=0)
            state = f"3D asset multi-view contact sheet. Requested prompt: {prompt}"
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            out = model.system_one(state, questions, images=[img])
            torch.cuda.synchronize(device)
            t_list.append((time.perf_counter() - t0) * 1000.0)
            ans = out["answers"]
            for j, k in enumerate(QUESTION_KEYS):
                probs_arr[i, j] = float(ans[k]["noul"])
        return probs_arr, t_list

    eval_probs, eval_times = eval_native(eval_rows, "blind_eval")
    real_probs, real_times = eval_native(real_rows, "real_inputs")

    raw_taus = {k: 0.5 for k in QUESTION_KEYS}
    eval_raw = evaluate_with_thresholds(eval_rows, eval_probs, raw_taus, eval_times, "d1-omni-600M Fine-Tuned Eval (tau=0.50)")
    eval_cal = evaluate_with_thresholds(eval_rows, eval_probs, final_taus, eval_times, "d1-omni-600M Fine-Tuned Eval (calibrated)")
    real_raw = evaluate_with_thresholds(real_rows, real_probs, raw_taus, real_times, "d1-omni-600M Fine-Tuned Real (tau=0.50)")
    real_cal = evaluate_with_thresholds(real_rows, real_probs, final_taus, real_times, "d1-omni-600M Fine-Tuned Real (calibrated)")

    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
    print("\n=== BLIND EVAL (RAW tau=0.50) ===")
    print(json.dumps({k: v for k, v in eval_raw.items() if k != "details"}, indent=2))
    print("\n=== BLIND EVAL (CALIBRATED tau_q) ===")
    print(json.dumps({k: v for k, v in eval_cal.items() if k != "details"}, indent=2))
    print("\n=== REAL INPUTS (CALIBRATED tau_q) ===")
    print(json.dumps({k: v for k, v in real_cal.items() if k != "details"}, indent=2))
    for d in real_cal["details"]:
        print(f"  REAL {d['id']}: gt={d['gt_passed']} pred={d['pred_passed']} probs={d['probs']}", flush=True)
    print(f"\nPeak CUDA VRAM: {peak_vram_mb} MB | Total Train Time: {total_train_s:.1f}s", flush=True)

    # Save fine-tuned adapter + projector + head weights & calibration.json
    OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, OUT_MODEL_DIR / "somi_d1_omni_lora_and_head.pt")
    (OUT_MODEL_DIR / "calibration.json").write_text(
        json.dumps(
            {
                "base_model": MODEL_ID,
                "best_epoch": best_epoch,
                "lora_config": {
                    "r": LORA_R,
                    "lora_alpha": LORA_ALPHA,
                    "lora_dropout": LORA_DROPOUT,
                    "target_modules": ["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"],
                },
                "thresholds": final_taus,
                "question_keys": QUESTION_KEYS,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    OUT_RESULTS_PATH.write_text(
        json.dumps(
            {
                "base_model": MODEL_ID,
                "best_epoch": best_epoch,
                "total_train_s": round(total_train_s, 1),
                "peak_vram_mb": peak_vram_mb,
                "history": history,
                "calib_val": {k: v for k, v in calib_summary.items() if k != "details"},
                "eval_raw": eval_raw,
                "eval_cal": eval_cal,
                "real_raw": real_raw,
                "real_cal": real_cal,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved weights -> {OUT_MODEL_DIR / 'somi_d1_omni_lora_and_head.pt'}")
    print(f"Saved results -> {OUT_RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
