"""Train, calibrate, and blind-evaluate the SigLIP2-Large-512 Modular Decision Head.

Pipeline:
1. Slice 3x3 contact sheets (8 canonical views HERO_3Q..WIREFRAME) -> 512x512 RGB tiles.
2. Extract & cache frozen SigLIP2 features ONCE to F:/tmp/siglip2_cache/dataset_v5_siglip2.pt
   (8x8 avg-pooled patch tokens [8, 64, 1024] FP16, pooler_outputs [8, 1024] FP16, cos_sim).
3. Leak-free grouped split (80% train_fit / 20% calib_val by mesh_uid), train Siglip2DecisionHead
   with AsymmetricLoss + effective positive weights, then fit temperature scaling, conformal bands,
   LedoitWolfMahalanobisOOD, MeanEnergy threshold, and PlattPromptCalibrator.
4. Blind-evaluate on eval.jsonl (n=80) and real_inputs_val.jsonl (n=5) with VisualDecisionCompiler.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.optimize import minimize
from sklearn.model_selection import GroupShuffleSplit
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# Ensure sibling imports work regardless of CWD
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from losses_and_calib import (  # noqa: E402
    AsymmetricLoss,
    IndependentBinaryKLLoss,
    LedoitWolfMahalanobisOOD,
    PlattPromptCalibrator,
    compute_effective_pos_weights,
    compute_mean_energy,
    fit_conformal_bands,
)
from model import (  # noqa: E402
    CANONICAL_VIEWS,
    VISUAL_DEFECT_CLASSES,
    Siglip2DecisionHead,
    VisualDecisionCompiler,
)

DATASET_DIR = Path(
    r"C:\Users\sharanya\.gemini\antigravity\brain\bf9d017b-622a-45e2-a1d5-323aafd010c8\scratch\colab_visual_audit\dataset_v5"
)
CACHE_PATH = Path(r"F:\tmp\siglip2_cache\dataset_v5_siglip2.pt")
MODEL_OUT_DIR = Path(r"F:\models\siglip2_decision")
RESULTS_OUT_PATH = Path(r"F:\tmp\siglip2_decision_results.json")
TEACHER_LABELS_PATH = Path(r"F:\tmp\siglip2_teacher_shards\teacher_soft_labels.jsonl")
SIGLIP2_MODEL_ID = "google/siglip2-large-patch16-512"

PROMPT_RE = re.compile(r"^Prompt:\s*(.+)$", re.MULTILINE)
SEED = 42


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_prompt(user_prompt: str) -> str:
    m = PROMPT_RE.search(user_prompt)
    return m.group(1).strip() if m else user_prompt.strip()[:200]


def infer_sample_labels(row: dict[str, Any], is_real_input: bool = False) -> dict[str, Any]:
    """Infer binary visual defect vector [9], prompt_mismatch flag, clean flag, and GT views."""
    target = row["target_json"]
    passed = bool(target.get("passed", False))
    gt_views = [d.get("view", "GENERAL") for d in target.get("defects", [])]

    vec = np.zeros(len(VISUAL_DEFECT_CLASSES), dtype=np.float32)
    is_pm = False

    if not passed:
        if not is_real_input:
            key = f"{row['id']} {row['image_relpath']}"
            for i, cls_name in enumerate(VISUAL_DEFECT_CLASSES):
                if cls_name in key:
                    vec[i] = 1.0
            if "prompt_mismatch" in key:
                is_pm = True
        else:
            # Map real_inputs_val.jsonl curated cases to canonical defect classes
            rid = row["id"]
            if "cube_vs_character" in rid:
                is_pm = True
            if "truncated_legs" in rid or "triposr_sideways" in rid:
                vec[VISUAL_DEFECT_CLASSES.index("limb_stump_truncate")] = 1.0
            if "triposr_sideways" in rid:
                vec[VISUAL_DEFECT_CLASSES.index("wrong_orientation")] = 1.0
            if "neck_flash" in rid:
                vec[VISUAL_DEFECT_CLASSES.index("uv_border_flash")] = 1.0
                vec[VISUAL_DEFECT_CLASSES.index("glare_blowout")] = 1.0
            if "face_glare" in rid:
                vec[VISUAL_DEFECT_CLASSES.index("melted_clay_surface")] = 1.0
                vec[VISUAL_DEFECT_CLASSES.index("glare_blowout")] = 1.0
            if "truncated_legs" in rid or "triposr_sideways" in rid:
                vec[VISUAL_DEFECT_CLASSES.index("melted_clay_surface")] = 1.0

    return {
        "defect_vec": vec,
        "is_prompt_mismatch": float(is_pm),
        "is_clean": bool(passed),
        "gt_views": gt_views,
    }


def slice_contact_sheet(image_path: Path, tile_size: int = 512) -> list[Image.Image]:
    """Slice 3x3 contact sheet into 8 canonical views (HERO_3Q..WIREFRAME) at 512x512."""
    with Image.open(image_path) as raw:
        img = raw.convert("RGB")
    w, h = img.size
    tile_w = w / 3.0
    tile_h = h / 3.0

    tiles: list[Image.Image] = []
    for idx in range(len(CANONICAL_VIEWS)):
        r = idx // 3
        c = idx % 3
        x0 = int(round(c * tile_w))
        y0 = int(round(r * tile_h))
        x1 = int(round((c + 1) * tile_w))
        y1 = int(round((r + 1) * tile_h))
        crop = img.crop((x0, y0, x1, y1))

        cw, ch = crop.size
        if cw == tile_size and ch == tile_size:
            tiles.append(crop)
        elif cw == ch:
            tiles.append(crop.resize((tile_size, tile_size), Image.Resampling.BICUBIC))
        else:
            scale = min(tile_size / cw, tile_size / ch)
            nw = max(1, int(round(cw * scale)))
            nh = max(1, int(round(ch * scale)))
            resized = crop.resize((nw, nh), Image.Resampling.BICUBIC)
            canvas = Image.new("RGB", (tile_size, tile_size), (128, 128, 128))
            canvas.paste(resized, ((tile_size - nw) // 2, (tile_size - nh) // 2))
            tiles.append(canvas)
    return tiles


def extract_or_load_cache() -> dict[str, Any]:
    """Extract SigLIP2 features once over all 401 samples or load existing cache."""
    if CACHE_PATH.exists():
        print(f"[Cache] Loading existing feature cache from {CACHE_PATH}")
        return torch.load(CACHE_PATH, map_location="cpu", weights_only=False)

    print(f"[Cache] Building feature cache at {CACHE_PATH} ...")
    os.environ.setdefault("HF_HOME", r"F:\tmp\hf_cache")
    from transformers import AutoProcessor, SiglipModel

    processor = AutoProcessor.from_pretrained(SIGLIP2_MODEL_ID, local_files_only=True)
    model = SiglipModel.from_pretrained(SIGLIP2_MODEL_ID, local_files_only=True)
    vision_model = model.vision_model.to("cuda", dtype=torch.float16).eval()
    text_model = model.text_model.to("cpu", dtype=torch.float32).eval()

    torch.cuda.reset_peak_memory_stats()
    vision_times_ms: list[float] = []
    text_times_ms: list[float] = []

    splits = {
        "train": (load_jsonl(DATASET_DIR / "train.jsonl"), False),
        "eval": (load_jsonl(DATASET_DIR / "eval.jsonl"), False),
        "real_inputs": (load_jsonl(DATASET_DIR / "real_inputs_val.jsonl"), True),
    }

    cached: dict[str, Any] = {}
    t_start = time.perf_counter()

    for split_name, (rows, is_real) in splits.items():
        n = len(rows)
        patch_tokens_list: list[torch.Tensor] = []
        pooler_list: list[torch.Tensor] = []
        cos_sims = np.zeros(n, dtype=np.float32)
        targets = np.zeros((n, len(VISUAL_DEFECT_CLASSES)), dtype=np.float32)
        is_pm = np.zeros(n, dtype=np.float32)
        is_clean = np.zeros(n, dtype=bool)
        mesh_uids: list[str] = []
        sample_ids: list[str] = []
        gt_views_all: list[list[str]] = []

        for idx, row in enumerate(rows):
            img_path = DATASET_DIR / row["image_relpath"]
            tiles = slice_contact_sheet(img_path, tile_size=512)
            v_inputs = processor(images=tiles, return_tensors="pt")
            pixel_values = v_inputs["pixel_values"].to("cuda", dtype=torch.float16)

            torch.cuda.synchronize()
            tv0 = time.perf_counter()
            with torch.no_grad():
                v_out = vision_model(pixel_values=pixel_values)
                # [8, 1024, 1024] -> [8, 32, 32, 1024] -> avg_pool2d(4) -> [8, 64, 1024]
                lhs = v_out.last_hidden_state
                v_cnt, n_p, dim = lhs.shape
                side = int(round(n_p ** 0.5))
                grid = lhs.view(v_cnt, side, side, dim).permute(0, 3, 1, 2)
                pooled_grid = F.avg_pool2d(grid, kernel_size=4, stride=4)
                patches_8x8 = pooled_grid.permute(0, 2, 3, 1).reshape(v_cnt, 64, dim)
                pooler = v_out.pooler_output  # [8, 1024]
            torch.cuda.synchronize()
            vision_times_ms.append((time.perf_counter() - tv0) * 1000.0)

            prompt_text = extract_prompt(row["user_prompt"])
            t_inputs = processor(
                text=[prompt_text],
                padding="max_length",
                max_length=64,
                truncation=True,
                return_tensors="pt",
            )
            tt0 = time.perf_counter()
            with torch.no_grad():
                t_out = text_model(**t_inputs)
                t_emb = t_out.pooler_output[0]  # [1024] float32
            text_times_ms.append((time.perf_counter() - tt0) * 1000.0)

            h_asset = pooler.float().mean(dim=0).cpu()
            cos_sim = float(
                F.cosine_similarity(h_asset.unsqueeze(0), t_emb.unsqueeze(0)).item()
            )

            patch_tokens_list.append(patches_8x8.cpu().to(torch.float16))
            pooler_list.append(pooler.cpu().to(torch.float16))
            cos_sims[idx] = cos_sim

            lbl = infer_sample_labels(row, is_real_input=is_real)
            targets[idx] = lbl["defect_vec"]
            is_pm[idx] = lbl["is_prompt_mismatch"]
            is_clean[idx] = lbl["is_clean"]
            mesh_uids.append(row.get("mesh_uid", row["id"]))
            sample_ids.append(row["id"])
            gt_views_all.append(lbl["gt_views"])

            if (idx + 1) % 50 == 0 or (idx + 1) == n:
                print(f"  [{split_name}] {idx + 1}/{n} extracted")

        cached[split_name] = {
            "patch_tokens": torch.stack(patch_tokens_list, dim=0),  # [N, 8, 64, 1024]
            "pooler_outputs": torch.stack(pooler_list, dim=0),      # [N, 8, 1024]
            "cos_sims": cos_sims,
            "targets": targets,
            "is_prompt_mismatch": is_pm,
            "is_clean": is_clean,
            "mesh_uids": mesh_uids,
            "sample_ids": sample_ids,
            "gt_views": gt_views_all,
        }

    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    cached["meta"] = {
        "model_id": SIGLIP2_MODEL_ID,
        "total_extract_s": time.perf_counter() - t_start,
        "vision_mean_ms": float(np.mean(vision_times_ms)),
        "text_mean_ms": float(np.mean(text_times_ms)),
        "backbone_peak_vram_mb": float(peak_vram_mb),
    }

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cached, CACHE_PATH)
    print(
        f"[Cache] Saved {CACHE_PATH} in {cached['meta']['total_extract_s']:.1f}s | "
        f"Vision={cached['meta']['vision_mean_ms']:.1f}ms | "
        f"Text={cached['meta']['text_mean_ms']:.1f}ms | "
        f"PeakVRAM={peak_vram_mb:.1f}MB"
    )
    return cached


def grouped_train_calib_split(
    targets: np.ndarray,
    is_pm: np.ndarray,
    is_clean: np.ndarray,
    mesh_uids: list[str],
    test_size: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic grouped split by mesh_uid ensuring every class appears in both splits."""
    groups = np.asarray(mesh_uids)
    n = len(groups)
    dummy_x = np.zeros(n)

    for seed in range(100):
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        tr_idx, cal_idx = next(gss.split(dummy_x, groups=groups))

        tr_pos = targets[tr_idx].sum(axis=0)
        cal_pos = targets[cal_idx].sum(axis=0)
        ok_defects = bool(np.all(tr_pos >= 2) and np.all(cal_pos >= 1))
        ok_pm = bool(is_pm[tr_idx].sum() >= 2 and is_pm[cal_idx].sum() >= 1)
        ok_clean = bool(is_clean[tr_idx].sum() >= 10 and is_clean[cal_idx].sum() >= 10)
        if ok_defects and ok_pm and ok_clean:
            overlap = set(groups[tr_idx]) & set(groups[cal_idx])
            assert len(overlap) == 0
            return tr_idx, cal_idx

    raise RuntimeError("Could not find a grouped split covering all classes in calib_val.")


def compute_macro_f1(probs: np.ndarray, targets: np.ndarray, thresh: float = 0.5) -> float:
    preds = (probs >= thresh).astype(np.float32)
    f1s: list[float] = []
    for c in range(targets.shape[1]):
        tp = float(np.sum((preds[:, c] == 1) & (targets[:, c] == 1)))
        fp = float(np.sum((preds[:, c] == 1) & (targets[:, c] == 0)))
        fn = float(np.sum((preds[:, c] == 0) & (targets[:, c] == 1)))
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
    return float(np.mean(f1s))


def build_view_mask(gt_views_list: list[list[str]]) -> torch.Tensor:
    """Build binary [N, len(CANONICAL_VIEWS)] view mask from gt_views lists."""
    view_to_idx = {v: i for i, v in enumerate(CANONICAL_VIEWS)}
    mask = torch.zeros((len(gt_views_list), len(CANONICAL_VIEWS)), dtype=torch.float32)
    for row_idx, views in enumerate(gt_views_list):
        for v in views:
            if v in view_to_idx:
                mask[row_idx, view_to_idx[v]] = 1.0
    return mask


def compute_calib_selection_score(
    probs: np.ndarray,
    targets: np.ndarray,
    is_clean: np.ndarray,
    thresh: float = 0.5,
) -> tuple[float, float, float]:
    """Return (balanced_score, macro_f1, clean_fp_rate), penalizing clean FP > 10%."""
    macro_f1 = compute_macro_f1(probs, targets, thresh=thresh)
    clean_probs = probs[is_clean]
    if clean_probs.shape[0] > 0:
        clean_fp_rate = float(np.mean(np.any(clean_probs >= thresh, axis=1)))
    else:
        clean_fp_rate = 0.0
    clean_acc = 1.0 - clean_fp_rate
    balanced = 0.5 * macro_f1 + 0.5 * clean_acc
    if clean_fp_rate > 0.10:
        balanced -= 2.0 * (clean_fp_rate - 0.10)
    return float(balanced), float(macro_f1), float(clean_fp_rate)


def load_teacher_soft_labels(path: Path) -> dict[str, dict[str, Any]]:
    """Load Hydrogen Vision Teacher soft labels keyed by sample id."""
    if not path.exists():
        raise FileNotFoundError(f"Teacher soft labels not found: {path}")
    out: dict[str, dict[str, Any]] = {}
    for row in load_jsonl(path):
        out[row["id"]] = row
    return out


def fit_per_head_platt_shift(
    logits: np.ndarray,
    targets: np.ndarray,
    l2_reg: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-head 2-param Platt scaling ``sigmoid(a_c * z_c + b_c)``.

    Returns ``(temps, bias_shifts)`` where ``temps = 1 / a_c`` and
    ``bias_shifts = b_c / a_c`` so ``(z_c + bias_shifts[c]) / temps[c] == a_c * z_c + b_c``.
    """
    num_heads = logits.shape[1]
    temps = np.ones(num_heads, dtype=np.float32)
    bias_shifts = np.zeros(num_heads, dtype=np.float32)
    for c in range(num_heads):
        z = logits[:, c].astype(np.float64)
        y = targets[:, c].astype(np.float64)

        def _nll(params: np.ndarray) -> float:
            a, b = params[0], params[1]
            s = np.clip(a * z + b, -60.0, 60.0)
            loss = float(np.mean(np.logaddexp(0.0, s) - y * s))
            return loss + 0.5 * l2_reg * float((a - 1.0) ** 2 + b ** 2)

        res = minimize(
            _nll,
            x0=np.array([1.0, 0.0]),
            bounds=[(0.4, 2.0), (-6.0, 4.0)],
            method="L-BFGS-B",
        )
        if res.success:
            a_c, b_c = float(res.x[0]), float(res.x[1])
            temps[c] = 1.0 / a_c
            bias_shifts[c] = b_c / a_c
    return temps, bias_shifts


def forward_head_batched(
    head_model: Siglip2DecisionHead,
    patch_tokens: torch.Tensor,
    pooler_outputs: torch.Tensor,
    device: torch.device,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run Siglip2DecisionHead in eval mode, returning logits [N,K], attns [N,K,V], h_asset [N,D]."""
    head_model.eval()
    n = patch_tokens.shape[0]
    all_logits: list[torch.Tensor] = []
    all_attns: list[torch.Tensor] = []
    all_h: list[torch.Tensor] = []

    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            pt = patch_tokens[start:end].to(device=device, dtype=torch.float32)
            po = pooler_outputs[start:end].to(device=device, dtype=torch.float32)
            out = head_model(pt, po)
            logits_k = torch.stack(
                [out["logits"][name] for name in head_model.defect_names], dim=-1
            )
            attns_kv = torch.stack(
                [out["view_attns"][name] for name in head_model.defect_names], dim=1
            )
            all_logits.append(logits_k.cpu())
            all_attns.append(attns_kv.cpu())
            all_h.append(out["h_asset"].cpu())

    return (
        torch.cat(all_logits, dim=0).numpy(),
        torch.cat(all_attns, dim=0).numpy(),
        torch.cat(all_h, dim=0).numpy(),
    )


def forward_ensemble_batched(
    head_models: list[Siglip2DecisionHead],
    patch_tokens: torch.Tensor,
    pooler_outputs: torch.Tensor,
    device: torch.device,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run an ensemble of Siglip2DecisionHeads, returning mean logits, attns, h_asset, and per-member logits [M, N, K]."""
    member_logits: list[np.ndarray] = []
    member_attns: list[np.ndarray] = []
    h_asset_ref: np.ndarray | None = None
    for hm in head_models:
        lg, at, ha = forward_head_batched(hm, patch_tokens, pooler_outputs, device, batch_size=batch_size)
        member_logits.append(lg)
        member_attns.append(at)
        if h_asset_ref is None:
            h_asset_ref = ha
    assert h_asset_ref is not None
    stacked_logits = np.stack(member_logits, axis=0)  # [M, N, K]
    mean_logits = np.mean(stacked_logits, axis=0)
    mean_attns = np.mean(np.stack(member_attns, axis=0), axis=0)
    return mean_logits, mean_attns, h_asset_ref, stacked_logits


def evaluate_split(
    split_name: str,
    split_data: dict[str, Any],
    head_models: list[Siglip2DecisionHead],
    compiler: VisualDecisionCompiler,
    ood_detector: LedoitWolfMahalanobisOOD,
    prompt_calib: PlattPromptCalibrator,
    temps: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate a split using VisualDecisionCompiler and compute full scorecard."""
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    logits, attns, h_asset, member_logits = forward_ensemble_batched(
        head_models,
        split_data["patch_tokens"],
        split_data["pooler_outputs"],
        device=device,
    )
    head_latency_ms = (time.perf_counter() - t0) * 1000.0 / max(len(logits), 1)
    head_peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

    member_probs = 1.0 / (1.0 + np.exp(-np.clip(member_logits / temps[None, None, :], -60.0, 60.0)))
    ens_prob_std = np.std(member_probs, axis=0)  # [N, K]

    mahal_dists = ood_detector.score(h_asset)
    pm_probs = prompt_calib.predict_proba(split_data["cos_sims"])

    n = len(logits)
    critiques: list[dict[str, Any]] = []
    passed_correct = 0
    clean_total = 0
    clean_fp = 0
    escalated = 0

    view_recall_hits = 0
    view_recall_total = 0
    view_prec_hits = 0
    view_prec_total = 0

    for i in range(n):
        c = compiler.compile(
            logits[i],
            attns[i],
            mahalanobis_distance=float(mahal_dists[i]),
            prompt_mismatch_prob=float(pm_probs[i]),
        )
        if np.any(ens_prob_std[i] > 0.12):
            c["escalate_to_vlm"] = True
        critiques.append(c)

        gt_passed = bool(split_data["is_clean"][i])
        pred_passed = bool(c["passed"])
        if pred_passed == gt_passed:
            passed_correct += 1
        if gt_passed:
            clean_total += 1
            if not pred_passed:
                clean_fp += 1
        if c["escalate_to_vlm"]:
            escalated += 1

        gt_views = set(split_data["gt_views"][i])
        pred_views = [d["view"] for d in c["defects"]]
        if not gt_passed and gt_views:
            view_recall_total += 1
            if any((v in gt_views or "GENERAL" in gt_views) for v in pred_views):
                view_recall_hits += 1
        for pv in pred_views:
            view_prec_total += 1
            if not gt_passed and (pv in gt_views or "GENERAL" in gt_views):
                view_prec_hits += 1

    # Per-defect-class table
    per_class: dict[str, dict[str, Any]] = {}
    per_class["clean"] = {
        "n": int(clean_total),
        "acc_pct": round(100.0 * (clean_total - clean_fp) / max(clean_total, 1), 2),
        "f1": None,
    }

    targets = split_data["targets"]
    for c_idx, cls_name in enumerate(VISUAL_DEFECT_CLASSES):
        pos_mask = targets[:, c_idx] == 1.0
        n_pos = int(np.sum(pos_mask))
        pred_has_cls = np.array(
            [any(d["category"] == cls_name for d in cr["defects"]) for cr in critiques],
            dtype=bool,
        )
        pred_failed = np.array([not cr["passed"] for cr in critiques], dtype=bool)

        head_recall = (
            100.0 * float(np.sum(pred_has_cls & pos_mask)) / n_pos if n_pos > 0 else 0.0
        )
        fail_recall = (
            100.0 * float(np.sum(pred_failed & pos_mask)) / n_pos if n_pos > 0 else 0.0
        )
        tp = float(np.sum(pred_has_cls & pos_mask))
        fp = float(np.sum(pred_has_cls & (~pos_mask)))
        fn = float(np.sum((~pred_has_cls) & pos_mask))
        f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 0.0

        per_class[cls_name] = {
            "n": n_pos,
            "head_recall_pct": round(head_recall, 2),
            "fail_recall_pct": round(fail_recall, 2),
            "f1": round(f1, 4),
        }

    # prompt_mismatch slice
    pm_mask = split_data["is_prompt_mismatch"] == 1.0
    n_pm = int(np.sum(pm_mask))
    pred_has_pm = np.array(
        [any(d["category"] == "prompt_mismatch" for d in cr["defects"]) for cr in critiques],
        dtype=bool,
    )
    pred_failed = np.array([not cr["passed"] for cr in critiques], dtype=bool)
    tp_pm = float(np.sum(pred_has_pm & pm_mask))
    fp_pm = float(np.sum(pred_has_pm & (~pm_mask)))
    fn_pm = float(np.sum((~pred_has_pm) & pm_mask))
    f1_pm = (2.0 * tp_pm / (2.0 * tp_pm + fp_pm + fn_pm)) if (2.0 * tp_pm + fp_pm + fn_pm) > 0 else 0.0
    per_class["prompt_mismatch"] = {
        "n": n_pm,
        "head_recall_pct": round(100.0 * tp_pm / max(n_pm, 1), 2),
        "fail_recall_pct": round(100.0 * float(np.sum(pred_failed & pm_mask)) / max(n_pm, 1), 2),
        "f1": round(f1_pm, 4),
    }

    scorecard = {
        "split": split_name,
        "n": n,
        "passed_acc_pct": round(100.0 * passed_correct / max(n, 1), 2),
        "hallucination_rate_pct": round(100.0 * clean_fp / max(clean_total, 1), 2),
        "defect_view_recall_pct": round(
            100.0 * view_recall_hits / max(view_recall_total, 1), 2
        ),
        "defect_view_precision_pct": round(
            100.0 * view_prec_hits / max(view_prec_total, 1), 2
        ),
        "escalation_rate_pct": round(100.0 * escalated / max(n, 1), 2),
        "head_latency_ms_per_asset": round(head_latency_ms, 3),
        "head_peak_vram_mb": round(head_peak_vram_mb, 2),
        "per_class": per_class,
        "critiques": critiques,
        "pm_probs": [round(float(x), 4) for x in pm_probs],
        "mahal_dists": [round(float(x), 4) for x in mahal_dists],
    }
    return scorecard


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cached = extract_or_load_cache()
    tr_all = cached["train"]

    # 1. Leak-free grouped split (20% calib_val by mesh_uid)
    tr_idx, cal_idx = grouped_train_calib_split(
        tr_all["targets"],
        tr_all["is_prompt_mismatch"],
        tr_all["is_clean"],
        tr_all["mesh_uids"],
        test_size=0.20,
    )
    print(
        f"[Split] train_fit={len(tr_idx)} (uids={len(set(np.array(tr_all['mesh_uids'])[tr_idx]))}), "
        f"calib_val={len(cal_idx)} (uids={len(set(np.array(tr_all['mesh_uids'])[cal_idx]))}), "
        f"eval={len(cached['eval']['targets'])}, real_inputs={len(cached['real_inputs']['targets'])}"
    )

    teacher_map = load_teacher_soft_labels(TEACHER_LABELS_PATH)
    tr_patches = tr_all["patch_tokens"][tr_idx]
    tr_pooler = tr_all["pooler_outputs"][tr_idx]
    tr_targets = torch.from_numpy(tr_all["targets"][tr_idx])

    tr_soft_targets = np.full(
        (len(tr_idx), len(VISUAL_DEFECT_CLASSES)), 0.02, dtype=np.float32
    )
    tr_merged_views: list[list[str]] = []
    kd_matched = 0
    for row_pos, orig_i in enumerate(tr_idx):
        sid = tr_all["sample_ids"][orig_i]
        gt_v = list(tr_all["gt_views"][orig_i])
        if sid in teacher_map:
            kd_matched += 1
            t_rec = teacher_map[sid]
            for c_i, cls_name in enumerate(VISUAL_DEFECT_CLASSES):
                tr_soft_targets[row_pos, c_i] = float(t_rec["probs"][cls_name])
            merged = list(dict.fromkeys(gt_v + list(t_rec.get("visible_views", []))))
            tr_merged_views.append(merged)
        else:
            tr_merged_views.append(gt_v)
    tr_soft_tensor = torch.from_numpy(tr_soft_targets)
    tr_view_masks = build_view_mask(tr_merged_views)
    print(f"[Teacher] Matched {kd_matched}/{len(tr_idx)} train_fit rows to teacher_soft_labels.jsonl")

    cal_patches = tr_all["patch_tokens"][cal_idx]
    cal_pooler = tr_all["pooler_outputs"][cal_idx]
    cal_targets = tr_all["targets"][cal_idx]
    cal_clean_mask = tr_all["is_clean"][cal_idx]

    # 2. Train 3-Seed Siglip2DecisionHead Ensemble on train_fit (ASL + 0.25*KD + 0.35*L_view)
    pos_counts = tr_targets.sum(dim=0)
    pos_weights = compute_effective_pos_weights(pos_counts, beta=0.99, normalize=True)
    criterion = AsymmetricLoss(gamma_neg=4.0, gamma_pos=0.0, clip=0.05, pos_weights=pos_weights)
    kd_criterion = IndependentBinaryKLLoss(temperature=2.0)

    ensemble_seeds = [42, 137, 2026]
    epochs = 40
    head_models: list[Siglip2DecisionHead] = []
    best_states: list[dict[str, Any]] = []
    best_epochs: list[int] = []
    best_f1s: list[float] = []

    t_train0 = time.perf_counter()
    for seed in ensemble_seeds:
        set_seed(seed)
        hm = Siglip2DecisionHead(
            defect_names=VISUAL_DEFECT_CLASSES,
            in_dim=1024,
            view_dim=256,
            hidden_dim=128,
            num_views=len(CANONICAL_VIEWS),
            dropout=0.25,
            cosine_scale=16.0,
            init_bias=-2.5,
        ).to(device)

        optimizer = torch.optim.AdamW(hm.parameters(), lr=1e-3, weight_decay=2e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        train_loader = DataLoader(
            TensorDataset(tr_patches, tr_pooler, tr_targets, tr_soft_tensor, tr_view_masks),
            batch_size=32,
            shuffle=True,
        )

        best_score = -1e9
        best_f1 = -1.0
        best_clean_fp = 1.0
        best_state: dict[str, Any] | None = None
        best_epoch = 0

        for epoch in range(1, epochs + 1):
            hm.train()
            for b_pt, b_po, b_y, b_pt_soft, b_vm in train_loader:
                b_pt = b_pt.to(device=device, dtype=torch.float32)
                b_po = b_po.to(device=device, dtype=torch.float32)
                b_y = b_y.to(device=device, dtype=torch.float32)
                b_pt_soft = b_pt_soft.to(device=device, dtype=torch.float32)
                b_vm = b_vm.to(device=device, dtype=torch.float32)

                optimizer.zero_grad(set_to_none=True)
                out = hm(b_pt, b_po)
                logits_k = torch.stack(
                    [out["logits"][name] for name in hm.defect_names], dim=-1
                )
                attns_kv = torch.stack(
                    [out["view_attns"][name] for name in hm.defect_names], dim=1
                )
                l_asl = criterion(logits_k, b_y)
                l_kd = kd_criterion(logits_k, b_pt_soft)
                loss = l_asl + 0.25 * l_kd

                active = (b_y > 0.5) & (b_vm.sum(dim=-1, keepdim=True) > 0.0)
                if active.any():
                    view_probs = (attns_kv * b_vm.unsqueeze(1)).sum(dim=-1)
                    l_view = -torch.log(view_probs[active].clamp_min(1e-6)).mean()
                    loss = loss + 0.35 * l_view

                loss.backward()
                optimizer.step()
            scheduler.step()

            cal_logits, _, _ = forward_head_batched(hm, cal_patches, cal_pooler, device)
            cal_probs_raw = 1.0 / (1.0 + np.exp(-np.clip(cal_logits, -60.0, 60.0)))
            sel_score, macro_f1, clean_fp_rate = compute_calib_selection_score(
                cal_probs_raw, cal_targets, cal_clean_mask, thresh=0.5
            )
            if sel_score > best_score:
                best_score = sel_score
                best_f1 = macro_f1
                best_clean_fp = clean_fp_rate
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in hm.state_dict().items()}

        assert best_state is not None
        hm.load_state_dict(best_state)
        hm.to(device).eval()
        head_models.append(hm)
        best_states.append(best_state)
        best_epochs.append(best_epoch)
        best_f1s.append(best_f1)
        print(
            f"  [Seed {seed}] Best calib_val score={best_score:.4f} "
            f"(macro-F1={best_f1:.4f}, clean_FP={best_clean_fp:.2%}) @ epoch {best_epoch}"
        )

    train_secs = time.perf_counter() - t_train0
    print(f"[Train] 3-seed ensemble finished in {train_secs:.2f}s | mean calib_val macro-F1={np.mean(best_f1s):.4f}")

    # 3. Calibrate ensemble on calib_val: 2-param Platt shift absorbed into head.bias + 96.0th pct tau_high
    cal_logits, _, cal_h, _ = forward_ensemble_batched(head_models, cal_patches, cal_pooler, device)
    temps, bias_shifts = fit_per_head_platt_shift(cal_logits, cal_targets)
    with torch.no_grad():
        for hm in head_models:
            for c_i, cls_name in enumerate(VISUAL_DEFECT_CLASSES):
                hm.heads[cls_name].bias.add_(float(bias_shifts[c_i]))
    best_states = [{k: v.detach().cpu().clone() for k, v in hm.state_dict().items()} for hm in head_models]

    cal_logits_shifted, _, _, _ = forward_ensemble_batched(head_models, cal_patches, cal_pooler, device)
    cal_probs = 1.0 / (1.0 + np.exp(-np.clip(cal_logits_shifted / temps[None, :], -60.0, 60.0)))
    tau_high = np.clip(
        np.percentile(cal_probs[cal_clean_mask], 96.0, axis=0), 0.35, 0.95
    ).astype(np.float32)
    tau_low = np.minimum(tau_high - 0.01, np.maximum(tau_high - 0.05, 0.20)).astype(np.float32)

    # Fit Mahalanobis OOD on train_fit clean h_asset, set 99th percentile threshold on calib_val clean
    tr_h_clean = tr_pooler[tr_all["is_clean"][tr_idx]].float().mean(dim=1).numpy()
    ood_detector = LedoitWolfMahalanobisOOD(percentile=99.0).fit(tr_h_clean)
    cal_clean_dists = ood_detector.score(cal_h[cal_clean_mask])
    ood_detector.threshold = float(np.percentile(cal_clean_dists, 99.0))

    cal_clean_energies = compute_mean_energy(cal_logits_shifted[cal_clean_mask], temps)
    energy_threshold = float(np.percentile(cal_clean_energies, 99.0))

    prompt_calib = PlattPromptCalibrator(l2_reg=1e-4).fit(
        tr_all["cos_sims"][cal_idx],
        tr_all["is_prompt_mismatch"][cal_idx],
    )

    compiler = VisualDecisionCompiler(
        defect_names=VISUAL_DEFECT_CLASSES,
        temperatures=temps.tolist(),
        conformal_bands=(tau_low.tolist(), tau_high.tolist()),
        mahalanobis_threshold=ood_detector.threshold,
        energy_threshold=energy_threshold,
        prompt_mismatch_threshold=0.5,
        prompt_mismatch_ambiguous_band=(0.35, 0.65),
        view_names=CANONICAL_VIEWS,
    )

    # Save 3-seed ensemble checkpoint + calibration
    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = MODEL_OUT_DIR / "siglip2_decision_head.pt"
    calib_path = MODEL_OUT_DIR / "calibration.json"
    torch.save(
        {
            "state_dict": best_states[0],
            "ensemble_state_dicts": best_states,
            "ensemble_seeds": ensemble_seeds,
            "defect_names": list(VISUAL_DEFECT_CLASSES),
            "canonical_views": list(CANONICAL_VIEWS),
            "best_epochs": best_epochs,
            "best_calib_macro_f1": float(np.mean(best_f1s)),
        },
        ckpt_path,
    )
    calib_payload = {
        "defect_names": list(VISUAL_DEFECT_CLASSES),
        "temperatures": {n: round(float(t), 5) for n, t in zip(VISUAL_DEFECT_CLASSES, temps)},
        "tau_low": {n: round(float(x), 5) for n, x in zip(VISUAL_DEFECT_CLASSES, tau_low)},
        "tau_high": {n: round(float(x), 5) for n, x in zip(VISUAL_DEFECT_CLASSES, tau_high)},
        "mahalanobis_ood": ood_detector.to_dict(),
        "energy_threshold": energy_threshold,
        "platt_prompt": prompt_calib.to_dict(),
    }
    calib_path.write_text(json.dumps(calib_payload, indent=2), encoding="utf-8")

    # 4. Blind evaluation
    eval_res = evaluate_split(
        "eval", cached["eval"], head_models, compiler, ood_detector, prompt_calib, temps, device
    )
    real_res = evaluate_split(
        "real_inputs_val", cached["real_inputs"], head_models, compiler, ood_detector, prompt_calib, temps, device
    )

    # Print Scorecard & Tables
    print("\n=== BLIND EVAL SCORECARD (eval.jsonl, n=80) ===")
    for k in (
        "passed_acc_pct",
        "hallucination_rate_pct",
        "defect_view_recall_pct",
        "defect_view_precision_pct",
        "escalation_rate_pct",
        "head_latency_ms_per_asset",
        "head_peak_vram_mb",
    ):
        print(f"  {k}: {eval_res[k]}")
    print(f"  backbone_vision_ms: {cached['meta']['vision_mean_ms']:.1f}")
    print(f"  backbone_text_ms: {cached['meta']['text_mean_ms']:.1f}")
    print(f"  backbone_peak_vram_mb: {cached['meta']['backbone_peak_vram_mb']:.1f}")

    print("\n=== PER-DEFECT-CLASS ACCURACY TABLE (eval.jsonl) ===")
    print(f"{'Class':<24} {'n':>4} {'HeadRec%':>9} {'FailRec%':>9} {'F1':>8}")
    print("-" * 58)
    print(f"{'clean':<24} {eval_res['per_class']['clean']['n']:>4} {eval_res['per_class']['clean']['acc_pct']:>9.2f} {'-':>9} {'-':>8}")
    for cls_name in list(VISUAL_DEFECT_CLASSES) + ["prompt_mismatch"]:
        row_c = eval_res["per_class"][cls_name]
        print(
            f"{cls_name:<24} {row_c['n']:>4} {row_c['head_recall_pct']:>9.2f} "
            f"{row_c['fail_recall_pct']:>9.2f} {row_c['f1']:>8.4f}"
        )

    print("\n=== REAL INPUTS VAL (real_inputs_val.jsonl, n=5) ===")
    for idx, sid in enumerate(cached["real_inputs"]["sample_ids"]):
        cr = real_res["critiques"][idx]
        gt_p = bool(cached["real_inputs"]["is_clean"][idx])
        pm_p = real_res["pm_probs"][idx]
        def_str = ", ".join(f"{d['category']}@{d['view']}" for d in cr["defects"]) or "none"
        print(
            f"  {sid}: gt_passed={gt_p} pred_passed={cr['passed']} score={cr['overall_score']} "
            f"esc={cr['escalate_to_vlm']} ood={cr['ood_flagged']} pm_p={pm_p:.3f} | defects=[{def_str}]"
        )

    final_out = {
        "meta": cached["meta"],
        "train_seconds": round(train_secs, 3),
        "best_epochs": best_epochs,
        "best_calib_macro_f1": round(float(np.mean(best_f1s)), 4),
        "eval_scorecard": {k: v for k, v in eval_res.items() if k != "critiques"},
        "real_inputs_scorecard": real_res,
        "checkpoint_path": str(ckpt_path),
        "calibration_path": str(calib_path),
    }
    RESULTS_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_OUT_PATH.write_text(json.dumps(final_out, indent=2), encoding="utf-8")
    print(f"\n[Saved] Checkpoint -> {ckpt_path}")
    print(f"[Saved] Calibration -> {calib_path}")
    print(f"[Saved] Results -> {RESULTS_OUT_PATH}")


if __name__ == "__main__":
    main()
