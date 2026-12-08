"""Local RTX 4050 LoRA fine-tuning v2 of LiquidAI/d1-omni-600M on dataset_v5 + 62 real Img23D renders.

Strictly leak-free:
- Real Img23D meshes were generated ONLY from dataset_v5/train.jsonl clean FRONT views.
- GroupShuffleSplit by mesh_uid ensures zero mesh_uid overlap between train_fit, calib_val,
  blind eval.jsonl (n=80), and blind real_inputs_val.jsonl (n=5).
- Real Img23D rows in train_fit are upsampled 2x with 4-question vision-auditor soft targets (lambda_kd=0.35).
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from peft import LoraConfig, inject_adapter_in_model
import torch
import torch.nn.functional as F
from transformers import AutoModel

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import d1_omni_finetune as base  # noqa: E402

REAL_ROOT = Path(r"F:\tmp\real_img23d_dataset")
RENDERED_MANIFEST = REAL_ROOT / "rendered_manifest.json"
REAL_GRADES_PATH = REAL_ROOT / "real_vision_grades.json"
OUT_MODEL_DIR_V2 = Path(r"F:\models\d1_omni_600m_somi_v2")
OUT_RESULTS_PATH_V2 = Path(r"F:\tmp\d1_omni_600m_finetuned_v2_results.json")

EPOCHS_V2 = 5
REAL_UPSAMPLE = 2
LAMBDA_KD_SYNTH = 0.25
LAMBDA_KD_REAL = 0.35


def build_real_img23d_rows() -> tuple[list[dict[str, Any]], dict[str, list[float]]]:
    """Build 47 direct real Img23D rows + 15 real prompt-mismatch rows with exact 4-Q soft labels."""
    manifest = json.loads(RENDERED_MANIFEST.read_text(encoding="utf-8"))
    grades_list = json.loads(REAL_GRADES_PATH.read_text(encoding="utf-8"))
    grades = {g["id"]: g for g in grades_list}

    rows: list[dict[str, Any]] = []
    soft_4q: dict[str, list[float]] = {}

    for item in manifest:
        rid = item["id"]
        g = grades.get(rid)
        if g is None:
            continue
        p4 = [
            float(g["prompt_match"]),
            float(g["orientation"]),
            float(g["completeness_proportions"]),
            float(g["surface_material"]),
        ]
        flags = {k: (p4[j] >= 0.5) for j, k in enumerate(base.QUESTION_KEYS)}
        passed = not any(flags.values())
        rows.append(
            {
                "id": rid,
                "mesh_uid": item["mesh_uid"],
                "image_abs": item["contact_sheet"],
                "user_prompt": f"Prompt: {item['prompt']}",
                "is_real_gen": True,
                "explicit_flags": flags,
                "target_json": {"passed": passed, "summary": g.get("note", ""), "defects": []},
            }
        )
        soft_4q[rid] = p4

    # Add 15 real prompt-mismatch pairs (9 upright Hunyuan3D characters + 6 TripoSR props with mismatched prompts)
    mismatch_candidates = [
        r for r in rows if ("hunyuan_colored" in r["id"]) or r["id"] in {
            "realgen_19_simready_triposr",
            "realgen_24_simready_triposr",
            "realgen_26_simready_triposr",
            "realgen_30_simready_triposr",
            "realgen_33_objaverse_triposr",
            "realgen_34_objaverse_triposr",
        }
    ]
    char_wrong_prompts = [
        "weathered wooden shipping crate with metal brackets",
        "modern black office swivel chair",
        "compact red fire extinguisher prop",
        "industrial air compressor machine",
        "ceramic dishware soup bowl",
        "black computer monitor on a desk stand",
        "wooden wagon with four spoked wheels",
        "medical defibrillator unit",
        "pink flower in a terracotta pot",
    ]
    prop_wrong_prompts = [
        "full body female human character in casual dress",
        "standing male human character avatar in business suit",
        "medieval knight character holding sword and shield",
        "cartoon orange clownfish character",
        "male police officer human character avatar",
        "construction worker human character with hard hat",
    ]
    c_i = 0
    p_i = 0
    for src_row in mismatch_candidates[:15]:
        is_char = "rocketbox" in src_row["id"]
        wrong_p = char_wrong_prompts[c_i % len(char_wrong_prompts)] if is_char else prop_wrong_prompts[p_i % len(prop_wrong_prompts)]
        if is_char:
            c_i += 1
        else:
            p_i += 1
        new_id = f"{src_row['id']}_pm_mismatch"
        p4_orig = list(soft_4q[src_row["id"]])
        p4_new = [0.97, p4_orig[1], p4_orig[2], p4_orig[3]]
        flags = {k: (p4_new[j] >= 0.5) for j, k in enumerate(base.QUESTION_KEYS)}
        rows.append(
            {
                "id": new_id,
                "mesh_uid": src_row["mesh_uid"],
                "image_abs": src_row["image_abs"],
                "user_prompt": f"Prompt: {wrong_p}",
                "is_real_gen": True,
                "explicit_flags": flags,
                "target_json": {"passed": False, "summary": f"Prompt mismatch against '{wrong_p}'.", "defects": []},
            }
        )
        soft_4q[new_id] = p4_new

    return rows, soft_4q


def row_flags(row: dict[str, Any]) -> dict[str, bool]:
    if "explicit_flags" in row:
        return row["explicit_flags"]
    return base._row_defect_flags(row)


def row_image_path(row: dict[str, Any]) -> Path:
    if "image_abs" in row:
        return Path(row["image_abs"])
    return base.DATASET_DIR / row["image_relpath"]


@torch.no_grad()
def precompute_vision_cache_any(
    model: Any,
    vision_mod: Any,
    rows: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, tuple[torch.Tensor, list[list[int]]]]:
    model.vision.tower.eval()
    tower_param = next(model.vision.tower.parameters())
    cache: dict[str, tuple[torch.Tensor, list[list[int]]]] = {}
    t0 = time.perf_counter()
    for i, row in enumerate(rows):
        key = str(row_image_path(row))
        if key in cache:
            continue
        img = Image.open(key).convert("RGB")
        inputs = vision_mod.preprocess(img)
        inputs = {
            k: v.to(device, dtype=tower_param.dtype if k == "pixel_values" else v.dtype)
            for k, v in inputs.items()
        }
        hidden = model.vision.tower(**inputs).last_hidden_state.to(torch.float16).cpu()
        shapes = inputs["spatial_shapes"].tolist()
        cache[key] = (hidden, shapes)
        if len(cache) % 100 == 0:
            print(f"  [VisionCache] {len(cache)} unique images cached ({time.perf_counter()-t0:.1f}s)", flush=True)
    print(f"  [VisionCache] Total {len(cache)} unique images cached ({time.perf_counter()-t0:.1f}s)", flush=True)
    return cache


@torch.no_grad()
def predict_split_probs_any(
    model: Any,
    prompt_mod: Any,
    modeling_mod: Any,
    vision_cache: dict[str, tuple[torch.Tensor, list[list[int]]]],
    rows: list[dict[str, Any]],
    device: torch.device,
) -> tuple[np.ndarray, list[float]]:
    model.encoder.eval()
    model.vision.projector.eval()
    model.head.eval()
    probs_all = np.zeros((len(rows), len(base.QUESTION_KEYS)), dtype=np.float32)
    times_ms: list[float] = []
    for i, row in enumerate(rows):
        prompt = base._extract_prompt(row["user_prompt"])
        key = str(row_image_path(row))
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            log_odds = base.forward_asset_logits(
                model, prompt_mod, modeling_mod, vision_cache[key], prompt, device, variant=0, use_ckpt=False
            )
        p = torch.sigmoid(log_odds.float()).cpu().numpy()
        torch.cuda.synchronize(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        probs_all[i] = p
    return probs_all, times_ms


def main() -> None:
    os.environ["HF_HOME"] = r"F:\tmp\hf_cache"
    os.environ["HF_HUB_OFFLINE"] = "1"
    base.set_seed(base.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda"
    torch.cuda.reset_peak_memory_stats(device)

    synth_train_all = [
        json.loads(l)
        for l in (base.DATASET_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    eval_rows = [
        json.loads(l)
        for l in (base.DATASET_DIR / "eval.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    real_val_rows = [
        json.loads(l)
        for l in (base.DATASET_DIR / "real_inputs_val.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    teacher_synth = base.load_teacher_soft_targets(base.TEACHER_LABELS_PATH)
    real_gen_rows, real_soft_4q = build_real_img23d_rows()

    # Leak-free grouped split on synth_train_all, then route real_gen_rows strictly by mesh_uid!
    tr_idx, cal_idx = base.grouped_split_train_calib(synth_train_all, test_size=0.20)
    synth_tr = [synth_train_all[i] for i in tr_idx]
    synth_cal = [synth_train_all[i] for i in cal_idx]
    cal_uids = {r.get("mesh_uid", r["id"]) for r in synth_cal}

    real_tr = [r for r in real_gen_rows if r["mesh_uid"] not in cal_uids]
    real_cal = [r for r in real_gen_rows if r["mesh_uid"] in cal_uids]

    # Combine: upsample real_tr 2x in train_fit; keep calib_val = synth_cal + real_cal (strictly leak-free)
    train_rows = synth_tr + (real_tr * REAL_UPSAMPLE)
    calib_rows = synth_cal + real_cal
    print(
        f"[Split v2] synth_tr={len(synth_tr)} + real_tr={len(real_tr)}x{REAL_UPSAMPLE} -> train_fit={len(train_rows)} | "
        f"calib_val={len(calib_rows)} (synth={len(synth_cal)}, real={len(real_cal)}) | "
        f"blind_eval={len(eval_rows)} | blind_real={len(real_val_rows)}",
        flush=True,
    )

    y_tr = np.asarray(
        [[1.0 if row_flags(r)[k] else 0.0 for k in base.QUESTION_KEYS] for r in train_rows],
        dtype=np.float32,
    )
    pos_counts = y_tr.sum(axis=0)
    neg_counts = len(train_rows) - pos_counts
    pos_weights = np.clip(np.sqrt(neg_counts / np.maximum(pos_counts, 1.0)), 1.0, 5.0)
    pos_weight_t = torch.tensor(pos_weights, dtype=torch.float32, device=device)
    print(
        "[ClassBalance v2] pos_counts="
        + str({k: int(pos_counts[j]) for j, k in enumerate(base.QUESTION_KEYS)})
        + " | pos_weights="
        + str({k: round(float(pos_weights[j]), 2) for j, k in enumerate(base.QUESTION_KEYS)}),
        flush=True,
    )

    print(f"Loading {base.MODEL_ID} in float16 on {device}...", flush=True)
    model = AutoModel.from_pretrained(
        base.MODEL_ID, trust_remote_code=True, dtype=torch.float16, local_files_only=True
    ).to(device)
    prompt_mod, vision_mod, modeling_mod = base.get_d1_helpers(model)

    for p in model.parameters():
        p.requires_grad = False
    model.audio.to("cpu")
    torch.cuda.empty_cache()

    vision_cache = precompute_vision_cache_any(model, vision_mod, synth_train_all + real_gen_rows, device)
    model.vision.tower.to("cpu")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    lora_cfg = LoraConfig(
        r=base.LORA_R,
        lora_alpha=base.LORA_ALPHA,
        lora_dropout=base.LORA_DROPOUT,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"],
        bias="none",
    )
    inject_adapter_in_model(lora_cfg, model.encoder)
    lora_params = []
    for name, p in model.encoder.named_parameters():
        if "lora_" in name:
            p.data = p.data.float()
            p.requires_grad = True
            lora_params.append(p)

    model.vision.projector.float()
    model.head.float()
    head_proj_params = []
    for mod in (model.vision.projector, model.head):
        for p in mod.parameters():
            p.requires_grad = True
            head_proj_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": base.LR_LORA},
            {"params": head_proj_params, "lr": base.LR_HEAD_PROJ},
        ],
        weight_decay=base.WEIGHT_DECAY,
    )
    total_steps = math.ceil(len(train_rows) / base.GRAD_ACCUM) * EPOCHS_V2
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1), eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda")

    best_calib_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    history = []

    t_train_start = time.perf_counter()
    for epoch in range(1, EPOCHS_V2 + 1):
        model.encoder.train()
        model.vision.projector.train()
        model.head.train()
        model.vision.tower.eval()

        order = list(range(len(train_rows)))
        random.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        t_ep = time.perf_counter()

        for step_idx, idx in enumerate(order):
            row = train_rows[idx]
            prompt = base._extract_prompt(row["user_prompt"])
            flags = row_flags(row)
            y_hard = torch.tensor(
                [1.0 if flags[k] else 0.0 for k in base.QUESTION_KEYS],
                dtype=torch.float32,
                device=device,
            )
            variant = random.choice([0, 0, 1, 2])
            key = str(row_image_path(row))

            with torch.amp.autocast("cuda", dtype=torch.float16):
                log_odds = base.forward_asset_logits(
                    model, prompt_mod, modeling_mod, vision_cache[key], prompt, device, variant=variant, use_ckpt=True
                )
            log_odds_f = log_odds.float()
            loss = F.binary_cross_entropy_with_logits(log_odds_f, y_hard, pos_weight=pos_weight_t)

            if row["id"] in real_soft_4q:
                y_soft4 = torch.tensor(real_soft_4q[row["id"]], dtype=torch.float32, device=device)
                loss = loss + LAMBDA_KD_REAL * F.binary_cross_entropy_with_logits(log_odds_f, y_soft4)
            elif row["id"] in teacher_synth:
                t_soft = teacher_synth[row["id"]]
                y_soft3 = torch.tensor(
                    [t_soft["orientation"], t_soft["completeness_proportions"], t_soft["surface_material"]],
                    dtype=torch.float32,
                    device=device,
                )
                loss = loss + LAMBDA_KD_SYNTH * F.binary_cross_entropy_with_logits(log_odds_f[1:], y_soft3)

            scaler.scale(loss / base.GRAD_ACCUM).backward()
            running_loss += float(loss.item())

            if (step_idx + 1) % base.GRAD_ACCUM == 0 or (step_idx + 1) == len(order):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(lora_params + head_proj_params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        ep_s = time.perf_counter() - t_ep
        avg_loss = running_loss / max(len(order), 1)

        calib_probs, calib_times = predict_split_probs_any(
            model, prompt_mod, modeling_mod, vision_cache, calib_rows, device
        )
        # Evaluate calib_val (both raw and calibrated)
        raw_cal = base.evaluate_with_thresholds(
            calib_rows, calib_probs, {k: 0.5 for k in base.QUESTION_KEYS}, calib_times, f"calib_ep{epoch}_raw"
        )
        cal_taus = base.fit_calibrated_thresholds(calib_rows, calib_probs, max_clean_fp_rate=0.05)
        cal_res = base.evaluate_with_thresholds(calib_rows, calib_probs, cal_taus, calib_times, f"calib_ep{epoch}_cal")
        sel_score = cal_res["asset_passed_acc_pct"] - max(0.0, (cal_res["clean_halluc_pct"] or 0.0) - 5.0) * 2.0
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        print(
            f"[Epoch {epoch}/{EPOCHS_V2}] loss={avg_loss:.4f} time={ep_s:.1f}s | "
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
    print(f"\n[Best v2] Restoring Epoch {best_epoch} (calib_score={best_calib_score:.2f}) | total_train={total_train_s:.1f}s", flush=True)
    assert best_state is not None
    model.load_state_dict(best_state, strict=False)

    calib_probs, calib_times = predict_split_probs_any(model, prompt_mod, modeling_mod, vision_cache, calib_rows, device)
    final_taus = base.fit_calibrated_thresholds(calib_rows, calib_probs, max_clean_fp_rate=0.05)

    n_merged = base.merge_lora_in_place(model.encoder)
    model.vision.tower.to(device=device, dtype=torch.float16)
    model.vision.projector.half()
    model.head.half()
    model.audio.to(device=device, dtype=torch.float16)
    del vision_cache
    torch.cuda.empty_cache()
    model.encoder.eval()
    model.vision.projector.eval()
    model.head.eval()
    print(f"[Merge] Merged {n_merged} LoRA layers into model.encoder.", flush=True)

    def eval_native(rows: list[dict[str, Any]]) -> tuple[np.ndarray, list[float]]:
        probs_arr = np.zeros((len(rows), len(base.QUESTION_KEYS)), dtype=np.float32)
        t_list: list[float] = []
        for i, row in enumerate(rows):
            img = Image.open(base.DATASET_DIR / row["image_relpath"]).convert("RGB")
            prompt = base._extract_prompt(row["user_prompt"])
            questions = base.build_questions(prompt, variant=0)
            state = f"3D asset multi-view contact sheet. Requested prompt: {prompt}"
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            out = model.system_one(state, questions, images=[img])
            torch.cuda.synchronize(device)
            t_list.append((time.perf_counter() - t0) * 1000.0)
            ans = out["answers"]
            for j, k in enumerate(base.QUESTION_KEYS):
                probs_arr[i, j] = float(ans[k]["noul"])
        return probs_arr, t_list

    eval_probs, eval_times = eval_native(eval_rows)
    real_probs, real_times = eval_native(real_val_rows)

    raw_taus = {k: 0.5 for k in base.QUESTION_KEYS}
    eval_raw = base.evaluate_with_thresholds(eval_rows, eval_probs, raw_taus, eval_times, "d1-omni-600M v2 (Real+Synth) Eval (tau=0.50)")
    eval_cal = base.evaluate_with_thresholds(eval_rows, eval_probs, final_taus, eval_times, "d1-omni-600M v2 (Real+Synth) Eval (calibrated)")
    real_raw = base.evaluate_with_thresholds(real_val_rows, real_probs, raw_taus, real_times, "d1-omni-600M v2 (Real+Synth) Real (tau=0.50)")
    real_cal = base.evaluate_with_thresholds(real_val_rows, real_probs, final_taus, real_times, "d1-omni-600M v2 (Real+Synth) Real (calibrated)")

    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
    print("\n=== BLIND EVAL v2 (RAW tau=0.50) ===")
    print(json.dumps({k: v for k, v in eval_raw.items() if k != "details"}, indent=2))
    print("\n=== BLIND EVAL v2 (CALIBRATED tau_q) ===")
    print(json.dumps({k: v for k, v in eval_cal.items() if k != "details"}, indent=2))
    print("\n=== BLIND REAL INPUTS v2 (RAW tau=0.50) ===")
    print(json.dumps({k: v for k, v in real_raw.items() if k != "details"}, indent=2))
    print("\n=== BLIND REAL INPUTS v2 (CALIBRATED tau_q) ===")
    print(json.dumps({k: v for k, v in real_cal.items() if k != "details"}, indent=2))
    for d in real_raw["details"]:
        print(f"  REAL {d['id']}: gt={d['gt_passed']} pred_raw={d['pred_passed']} probs={d['probs']}", flush=True)
    print(f"\nPeak CUDA VRAM: {peak_vram_mb} MB | Total Train Time: {total_train_s:.1f}s", flush=True)

    OUT_MODEL_DIR_V2.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, OUT_MODEL_DIR_V2 / "somi_d1_omni_v2_lora_and_head.pt")
    (OUT_MODEL_DIR_V2 / "calibration.json").write_text(
        json.dumps(
            {
                "base_model": base.MODEL_ID,
                "best_epoch": best_epoch,
                "real_img23d_rows_added": len(real_gen_rows),
                "thresholds": final_taus,
                "question_keys": base.QUESTION_KEYS,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    OUT_RESULTS_PATH_V2.write_text(
        json.dumps(
            {
                "base_model": base.MODEL_ID,
                "best_epoch": best_epoch,
                "real_img23d_rows_added": len(real_gen_rows),
                "total_train_s": round(total_train_s, 1),
                "peak_vram_mb": peak_vram_mb,
                "history": history,
                "eval_raw": eval_raw,
                "eval_cal": eval_cal,
                "real_raw": real_raw,
                "real_cal": real_cal,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved v2 weights -> {OUT_MODEL_DIR_V2 / 'somi_d1_omni_v2_lora_and_head.pt'}")
    print(f"Saved v2 results -> {OUT_RESULTS_PATH_V2}", flush=True)


if __name__ == "__main__":
    main()
