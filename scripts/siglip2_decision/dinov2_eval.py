"""DINOv2-Large (304M) Surface/UV Probe Ablation vs SigLIP2 & Gemma-4-Vision.

Extracts 8-view features from facebook/dinov2-large (FP16 on CUDA, preferring 518x518
tiles if VRAM <= 1.8 GB else 392x392), caches [8, 64, 1024] patch tokens + [8, 1024]
CLS pooler outputs to F:/tmp/siglip2_cache/dataset_v5_dinov2.pt, and trains/evaluates
the exact same Modular Decision Layer (3-seed Siglip2DecisionHead, in_dim=1024,
ASL + 0.25*KD + 0.35*L_view + Platt shift + 96.5th-pct clean tau_high) on dataset_v5
(316 train / 80 eval / 5 real_inputs).

Acquires F:/tmp/rtx4050_gpu.lock atomically before any CUDA usage and releases it
in finally:.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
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
)
from model import (  # noqa: E402
    CANONICAL_VIEWS,
    VISUAL_DEFECT_CLASSES,
    Siglip2DecisionHead,
    VisualDecisionCompiler,
)
from train_eval import (  # noqa: E402
    DATASET_DIR,
    SEED,
    TEACHER_LABELS_PATH,
    build_view_mask,
    compute_calib_selection_score,
    evaluate_split,
    fit_per_head_platt_shift,
    forward_ensemble_batched,
    forward_head_batched,
    grouped_train_calib_split,
    infer_sample_labels,
    load_jsonl,
    load_teacher_soft_labels,
    set_seed,
    slice_contact_sheet,
)

DINOV2_MODEL_ID = "facebook/dinov2-large"
GPU_LOCK_PATH = Path(r"F:\tmp\rtx4050_gpu.lock")
SIGLIP2_CACHE_PATH = Path(r"F:\tmp\siglip2_cache\dataset_v5_siglip2.pt")
DINOV2_CACHE_PATH = Path(r"F:\tmp\siglip2_cache\dataset_v5_dinov2.pt")
MODEL_OUT_DIR = Path(r"F:\models\dinov2_decision")
RESULTS_OUT_PATH = Path(r"F:\tmp\dinov2_decision_results.json")
MAX_BACKBONE_VRAM_MB = 1843.2  # 1.8 GB


@contextmanager
def acquire_gpu_lock(
    lock_path: Path = GPU_LOCK_PATH,
    poll_interval_s: float = 3.0,
) -> Iterator[None]:
    """Acquire atomic O_CREAT|O_EXCL GPU lock, polling every 3s, and always release."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    waited = False
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                os.write(
                    fd,
                    f"pid={os.getpid()} owner=dinov2-probe-runner ts={time.time():.3f}\n".encode(
                        "utf-8"
                    ),
                )
            finally:
                os.close(fd)
            break
        except FileExistsError:
            if not waited:
                print(f"[GPULock] Waiting for {lock_path} (polling every {poll_interval_s:.0f}s)...")
                waited = True
            time.sleep(poll_interval_s)

    print(f"[GPULock] Acquired {lock_path} (pid={os.getpid()})")
    try:
        yield
    finally:
        try:
            lock_path.unlink()
            print(f"[GPULock] Released {lock_path}")
        except FileNotFoundError:
            pass


def load_dinov2_backbone(device: torch.device) -> tuple[Any, Any, int]:
    """Load facebook/dinov2-large AutoModel + AutoImageProcessor in FP16 on CUDA."""
    from transformers import AutoImageProcessor, AutoModel

    image_processor = AutoImageProcessor.from_pretrained(DINOV2_MODEL_ID)
    vision_model = AutoModel.from_pretrained(DINOV2_MODEL_ID, torch_dtype=torch.float16)
    vision_model = vision_model.to(device=device, dtype=torch.float16).eval()

    vis_dim = int(vision_model.config.hidden_size)
    num_params = sum(p.numel() for p in vision_model.parameters())
    print(
        f"[DINOv2] Loaded {DINOV2_MODEL_ID} ({num_params / 1e6:.1f}M params, "
        f"dim={vis_dim}, dtype=fp16)"
    )
    return vision_model, image_processor, vis_dim


def _forward_dinov2_tiles(
    vision_model: Any,
    image_processor: Any,
    img_path: Path,
    tile_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice 8 tiles at tile_size, run DINOv2, and return (patches_8x8 [8,64,D], cls [8,D])."""
    tiles = slice_contact_sheet(img_path, tile_size=tile_size)
    v_inputs = image_processor(
        images=tiles,
        do_resize=False,
        do_center_crop=False,
        return_tensors="pt",
    )
    pixel_values = v_inputs["pixel_values"].to(device=device, dtype=torch.float16)
    n_views = len(tiles)

    with torch.no_grad():
        v_out = vision_model(pixel_values=pixel_values)
        lhs = v_out.last_hidden_state  # [8, 1 + H*W, 1024]
        if not torch.isfinite(lhs).all():
            raise RuntimeError(f"Non-finite DINOv2 output on {img_path}")

        cls_token = lhs[:, 0, :].to(torch.float16)  # [8, D]
        patches = lhs[:, 1:, :]  # [8, H*W, D]
        n_patches = patches.shape[1]
        side = math.isqrt(n_patches)
        if side * side != n_patches:
            raise RuntimeError(f"Expected square patch grid, got n_patches={n_patches}")

        vis_dim = patches.shape[2]
        grid = patches.float().view(n_views, side, side, vis_dim).permute(0, 3, 1, 2)
        pooled_grid = F.adaptive_avg_pool2d(grid, (8, 8))
        patches_8x8 = (
            pooled_grid.permute(0, 2, 3, 1).reshape(n_views, 64, vis_dim).to(torch.float16)
        )
    return patches_8x8, cls_token


def _select_tile_size(
    vision_model: Any,
    image_processor: Any,
    probe_img_path: Path,
    device: torch.device,
) -> int:
    """Prefer 518x518 if peak VRAM <= 1.8 GB, else fall back to 392x392."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        _forward_dinov2_tiles(vision_model, image_processor, probe_img_path, 518, device)
        torch.cuda.synchronize(device)
        probe_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        print(f"[DINOv2] 518x518 probe peak VRAM = {probe_vram_mb:.1f} MB (limit {MAX_BACKBONE_VRAM_MB:.1f} MB)")
        if probe_vram_mb <= MAX_BACKBONE_VRAM_MB:
            return 518
        print("[DINOv2] 518x518 exceeded 1.8 GB limit; falling back to 392x392")
    except torch.cuda.OutOfMemoryError:
        print("[DINOv2] 518x518 OOM; falling back to 392x392")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    return 392


def extract_or_load_dinov2_cache(device: torch.device) -> dict[str, Any]:
    """Extract DINOv2-Large features once over all 401 samples or load cache."""
    if DINOV2_CACHE_PATH.exists():
        print(f"[Cache] Loading existing DINOv2 cache from {DINOV2_CACHE_PATH}")
        return torch.load(DINOV2_CACHE_PATH, map_location="cpu", weights_only=False)

    if not SIGLIP2_CACHE_PATH.exists():
        raise FileNotFoundError(
            f"SigLIP2 cache not found at {SIGLIP2_CACHE_PATH}; needed for CPU text cos_sims."
        )
    siglip2_cache = torch.load(SIGLIP2_CACHE_PATH, map_location="cpu", weights_only=False)

    print(f"[Cache] Building DINOv2 feature cache at {DINOV2_CACHE_PATH} ...")
    vision_model, image_processor, vis_dim = load_dinov2_backbone(device)

    splits = {
        "train": (load_jsonl(DATASET_DIR / "train.jsonl"), False),
        "eval": (load_jsonl(DATASET_DIR / "eval.jsonl"), False),
        "real_inputs": (load_jsonl(DATASET_DIR / "real_inputs_val.jsonl"), True),
    }

    probe_img_path = DATASET_DIR / splits["train"][0][0]["image_relpath"]
    tile_size = _select_tile_size(vision_model, image_processor, probe_img_path, device)
    torch.cuda.reset_peak_memory_stats(device)

    vision_times_ms: list[float] = []
    cached: dict[str, Any] = {}
    t_start = time.perf_counter()

    for split_name, (rows, is_real) in splits.items():
        n = len(rows)
        sig_split = siglip2_cache[split_name]
        patch_tokens_list: list[torch.Tensor] = []
        pooler_list: list[torch.Tensor] = []
        targets = np.zeros((n, len(VISUAL_DEFECT_CLASSES)), dtype=np.float32)
        is_pm = np.zeros(n, dtype=np.float32)
        is_clean = np.zeros(n, dtype=bool)
        mesh_uids: list[str] = []
        sample_ids: list[str] = []
        gt_views_all: list[list[str]] = []

        for idx, row in enumerate(rows):
            if row["id"] != sig_split["sample_ids"][idx]:
                raise RuntimeError(
                    f"Sample ID mismatch in {split_name}[{idx}]: "
                    f"{row['id']} != {sig_split['sample_ids'][idx]}"
                )

            img_path = DATASET_DIR / row["image_relpath"]
            torch.cuda.synchronize(device)
            tv0 = time.perf_counter()
            patches_8x8, cls_token = _forward_dinov2_tiles(
                vision_model, image_processor, img_path, tile_size, device
            )
            torch.cuda.synchronize(device)
            vision_times_ms.append((time.perf_counter() - tv0) * 1000.0)

            patch_tokens_list.append(patches_8x8.cpu())
            pooler_list.append(cls_token.cpu())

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
            "cos_sims": np.array(sig_split["cos_sims"], dtype=np.float32),
            "targets": targets,
            "is_prompt_mismatch": is_pm,
            "is_clean": is_clean,
            "mesh_uids": mesh_uids,
            "sample_ids": sample_ids,
            "gt_views": gt_views_all,
        }

    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    cached["meta"] = {
        "model_id": DINOV2_MODEL_ID,
        "tile_size": tile_size,
        "vis_dim": vis_dim,
        "total_extract_s": time.perf_counter() - t_start,
        "vision_mean_ms": float(np.mean(vision_times_ms)),
        "text_mean_ms_siglip2_cpu": float(siglip2_cache["meta"]["text_mean_ms"]),
        "backbone_peak_vram_mb": float(peak_vram_mb),
    }

    DINOV2_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cached, DINOV2_CACHE_PATH)
    print(
        f"[Cache] Saved {DINOV2_CACHE_PATH} in {cached['meta']['total_extract_s']:.1f}s | "
        f"Tile={tile_size}x{tile_size} | Vision={cached['meta']['vision_mean_ms']:.1f}ms | "
        f"PeakVRAM={peak_vram_mb:.1f}MB"
    )

    del vision_model
    torch.cuda.empty_cache()
    return cached


class _ZeroPromptCalibrator:
    """Dummy prompt calibrator returning 0.0 for pure vision-only evaluation."""

    def predict_proba(self, cos_sims: np.ndarray | float) -> np.ndarray:
        arr = np.asarray(cos_sims, dtype=np.float64)
        return np.zeros_like(arr, dtype=np.float64)


def filter_split_no_pm(split_data: dict[str, Any]) -> dict[str, Any]:
    """Return a view of split_data excluding prompt_mismatch samples."""
    keep = split_data["is_prompt_mismatch"] == 0.0
    idx = np.where(keep)[0]
    return {
        "patch_tokens": split_data["patch_tokens"][idx],
        "pooler_outputs": split_data["pooler_outputs"][idx],
        "cos_sims": split_data["cos_sims"][idx],
        "targets": split_data["targets"][idx],
        "is_prompt_mismatch": split_data["is_prompt_mismatch"][idx],
        "is_clean": split_data["is_clean"][idx],
        "mesh_uids": [split_data["mesh_uids"][i] for i in idx],
        "sample_ids": [split_data["sample_ids"][i] for i in idx],
        "gt_views": [split_data["gt_views"][i] for i in idx],
    }


def print_scorecard(title: str, res: dict[str, Any], cached_meta: dict[str, Any]) -> None:
    print(f"\n=== {title} (n={res['n']}) ===")
    for k in (
        "passed_acc_pct",
        "hallucination_rate_pct",
        "defect_view_recall_pct",
        "defect_view_precision_pct",
        "escalation_rate_pct",
        "head_latency_ms_per_asset",
        "head_peak_vram_mb",
    ):
        print(f"  {k}: {res[k]}")
    print(f"  backbone_vision_ms: {cached_meta['vision_mean_ms']:.1f}")
    print(f"  backbone_peak_vram_mb: {cached_meta['backbone_peak_vram_mb']:.1f}")


def print_per_class_table(title: str, res: dict[str, Any], include_pm: bool = True) -> None:
    print(f"\n=== {title} ===")
    print(f"{'Class':<24} {'n':>4} {'HeadRec%':>9} {'FailRec%':>9} {'F1':>8}")
    print("-" * 58)
    print(
        f"{'clean':<24} {res['per_class']['clean']['n']:>4} "
        f"{res['per_class']['clean']['acc_pct']:>9.2f} {'-':>9} {'-':>8}"
    )
    classes = list(VISUAL_DEFECT_CLASSES) + (["prompt_mismatch"] if include_pm else [])
    for cls_name in classes:
        row_c = res["per_class"][cls_name]
        print(
            f"{cls_name:<24} {row_c['n']:>4} {row_c['head_recall_pct']:>9.2f} "
            f"{row_c['fail_recall_pct']:>9.2f} {row_c['f1']:>8.4f}"
        )


def main() -> None:
    set_seed(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for DINOv2-Large RTX 4050 evaluation")
    device = torch.device("cuda")

    with acquire_gpu_lock():
        cached = extract_or_load_dinov2_cache(device)
        vis_dim = int(cached["meta"]["vis_dim"])
        tr_all = cached["train"]

        # 1. Exact same leak-free grouped split (20% calib_val by mesh_uid)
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
        print(
            f"[Teacher] Matched {kd_matched}/{len(tr_idx)} train_fit rows to teacher_soft_labels.jsonl"
        )

        cal_patches = tr_all["patch_tokens"][cal_idx]
        cal_pooler = tr_all["pooler_outputs"][cal_idx]
        cal_targets = tr_all["targets"][cal_idx]
        cal_clean_mask = tr_all["is_clean"][cal_idx]

        # 2. Train 3-Seed Siglip2DecisionHead Ensemble on train_fit (ASL + 0.25*KD + 0.35*L_view)
        pos_counts = tr_targets.sum(dim=0)
        pos_weights = compute_effective_pos_weights(pos_counts, beta=0.99, normalize=True)
        criterion = AsymmetricLoss(
            gamma_neg=4.0, gamma_pos=0.0, clip=0.05, pos_weights=pos_weights
        )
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
                in_dim=vis_dim,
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
        print(
            f"[Train] 3-seed ensemble finished in {train_secs:.2f}s | "
            f"mean calib_val macro-F1={np.mean(best_f1s):.4f}"
        )

        # 3. Calibrate ensemble on calib_val: 2-param Platt shift absorbed into head.bias + 96.5th pct tau_high
        cal_logits, _, cal_h, _ = forward_ensemble_batched(head_models, cal_patches, cal_pooler, device)
        temps, bias_shifts = fit_per_head_platt_shift(cal_logits, cal_targets)
        with torch.no_grad():
            for hm in head_models:
                for c_i, cls_name in enumerate(VISUAL_DEFECT_CLASSES):
                    hm.heads[cls_name].bias.add_(float(bias_shifts[c_i]))
        best_states = [
            {k: v.detach().cpu().clone() for k, v in hm.state_dict().items()} for hm in head_models
        ]

        cal_logits_shifted, _, _, _ = forward_ensemble_batched(
            head_models, cal_patches, cal_pooler, device
        )
        cal_probs = 1.0 / (
            1.0 + np.exp(-np.clip(cal_logits_shifted / temps[None, :], -60.0, 60.0))
        )
        tau_high = np.clip(
            np.percentile(cal_probs[cal_clean_mask], 96.5, axis=0), 0.35, 0.95
        ).astype(np.float32)
        tau_low = np.minimum(tau_high - 0.01, np.maximum(tau_high - 0.05, 0.20)).astype(
            np.float32
        )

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
        zero_prompt_calib = _ZeroPromptCalibrator()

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
        ckpt_path = MODEL_OUT_DIR / "dinov2_decision_head.pt"
        calib_path = MODEL_OUT_DIR / "calibration.json"
        torch.save(
            {
                "state_dict": best_states[0],
                "ensemble_state_dicts": best_states,
                "ensemble_seeds": ensemble_seeds,
                "in_dim": vis_dim,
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

        # 4a. Blind evaluation: DINOv2-Large + SigLIP2-CPU-text (full 10-class)
        eval_hybrid = evaluate_split(
            "eval_dinov2_plus_siglip2_text",
            cached["eval"],
            head_models,
            compiler,
            ood_detector,
            prompt_calib,
            temps,
            device,
        )
        real_hybrid = evaluate_split(
            "real_inputs_dinov2_plus_siglip2_text",
            cached["real_inputs"],
            head_models,
            compiler,
            ood_detector,
            prompt_calib,
            temps,
            device,
        )

        # 4b. Blind evaluation: Pure DINOv2-Large (no text; prompt_mismatch_prob=0.0)
        eval_pure_all80 = evaluate_split(
            "eval_pure_dinov2_all80",
            cached["eval"],
            head_models,
            compiler,
            ood_detector,
            zero_prompt_calib,
            temps,
            device,
        )
        eval_no_pm_data = filter_split_no_pm(cached["eval"])
        eval_pure_visual_only = evaluate_split(
            "eval_pure_dinov2_visual_only",
            eval_no_pm_data,
            head_models,
            compiler,
            ood_detector,
            zero_prompt_calib,
            temps,
            device,
        )
        real_pure = evaluate_split(
            "real_inputs_pure_dinov2",
            cached["real_inputs"],
            head_models,
            compiler,
            ood_detector,
            zero_prompt_calib,
            temps,
            device,
        )

    # Print Scorecards & Tables (outside GPU lock)
    print_scorecard(
        "PURE DINOV2-LARGE SCORECARD (eval.jsonl, visual-only subset)",
        eval_pure_visual_only,
        cached["meta"],
    )
    print_scorecard(
        "PURE DINOV2-LARGE SCORECARD (eval.jsonl, all n=80, pm=0)",
        eval_pure_all80,
        cached["meta"],
    )
    print_scorecard(
        "DINOV2-LARGE + SIGLIP2-CPU-TEXT SCORECARD (eval.jsonl, full 10-class)",
        eval_hybrid,
        cached["meta"],
    )
    print_per_class_table(
        "PER-DEFECT-CLASS ACCURACY TABLE (eval.jsonl, DINOv2-Large + SigLIP2-CPU-text)",
        eval_hybrid,
        include_pm=True,
    )

    print("\n=== REAL INPUTS VAL (real_inputs_val.jsonl, n=5, DINOv2-Large + SigLIP2-CPU-text) ===")
    for idx, sid in enumerate(cached["real_inputs"]["sample_ids"]):
        cr = real_hybrid["critiques"][idx]
        gt_p = bool(cached["real_inputs"]["is_clean"][idx])
        pm_p = real_hybrid["pm_probs"][idx]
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
        "eval_pure_dinov2_visual_only": {
            k: v for k, v in eval_pure_visual_only.items() if k != "critiques"
        },
        "eval_pure_dinov2_all80": {
            k: v for k, v in eval_pure_all80.items() if k != "critiques"
        },
        "eval_dinov2_plus_siglip2_text": {
            k: v for k, v in eval_hybrid.items() if k != "critiques"
        },
        "real_inputs_pure_dinov2": real_pure,
        "real_inputs_dinov2_plus_siglip2_text": real_hybrid,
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
