"""Zero-shot benchmark of LiquidAI/d1-omni-600M (587M multimodal decision model) on dataset_v5."""
from __future__ import annotations

import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoModel

DATASET_DIR = Path(
    r"C:\Users\sharanya\.gemini\antigravity\brain\bf9d017b-622a-45e2-a1d5-323aafd010c8\scratch\colab_visual_audit\dataset_v5"
)
OUT_PATH = Path(r"F:\tmp\d1_omni_600m_zeroshot_results.json")


def _extract_prompt(user_prompt: str) -> str:
    m = re.search(r"Prompt:\s*(.+)", user_prompt)
    return m.group(1).strip() if m else "3D asset"


def _row_defect_flags(row: dict[str, Any]) -> dict[str, bool]:
    rid = row["id"].lower()
    tgt = row["target_json"]
    if tgt["passed"]:
        return {
            "prompt_match": False,
            "orientation": False,
            "completeness_proportions": False,
            "surface_material": False,
        }
    cats = {d.get("category", "").lower() for d in tgt.get("defects", [])}
    desc = (tgt.get("summary", "") + " " + " ".join(d.get("description", "") for d in tgt.get("defects", []))).lower()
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


def build_questions(prompt: str) -> dict[str, dict[str, Any]]:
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


def eval_split(model: Any, rows: list[dict[str, Any]], label: str, device: torch.device) -> dict[str, Any]:
    per_q = defaultdict(lambda: [0, 0])
    per_class = defaultdict(lambda: [0, 0])
    times_ms: list[float] = []
    details: list[dict[str, Any]] = []
    asset_ok = 0
    clean_tot = 0
    clean_fp = 0

    for idx, row in enumerate(rows):
        img = Image.open(DATASET_DIR / row["image_relpath"]).convert("RGB")
        prompt = _extract_prompt(row["user_prompt"])
        flags = _row_defect_flags(row)
        questions = build_questions(prompt)
        state = f"3D asset multi-view contact sheet. Requested prompt: {prompt}"

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        out = model.system_one(state, questions, images=[img])
        torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt_ms)

        ans = out["answers"]
        probs = {k: float(ans[k]["noul"]) for k in questions}
        pred_flags = {k: probs[k] >= 0.5 for k in questions}
        for k in questions:
            per_q[k][0] += int(pred_flags[k] == flags[k])
            per_q[k][1] += 1

        gt_passed = bool(row["target_json"]["passed"])
        pred_passed = not any(pred_flags.values())
        asset_ok += int(pred_passed == gt_passed)
        if gt_passed:
            clean_tot += 1
            clean_fp += int(not pred_passed)

        # Tag class
        tag = "clean" if gt_passed else "other"
        for k in [
            "wrong_orientation", "limb_stump_truncate", "part_truncate", "melted_clay_surface",
            "scale_squash", "seam_tear", "missing_material", "glare_blowout", "uv_border_flash", "prompt_mismatch",
        ]:
            if k in row["id"] and not gt_passed:
                tag = k
                break
        per_class[tag][0] += int(pred_passed == gt_passed)
        per_class[tag][1] += 1

        details.append({
            "id": row["id"],
            "gt_passed": gt_passed,
            "pred_passed": pred_passed,
            "probs": {k: round(v, 4) for k, v in probs.items()},
            "latency_ms": round(dt_ms, 1),
        })
        if (idx + 1) % 20 == 0 or idx + 1 == len(rows):
            print(f"  [{label}] {idx+1}/{len(rows)} ({dt_ms:.0f} ms)", flush=True)

    summary = {
        "label": label,
        "n": len(rows),
        "asset_passed_acc_pct": round(100.0 * asset_ok / max(len(rows), 1), 2),
        "clean_halluc_pct": round(100.0 * clean_fp / max(clean_tot, 1), 2) if clean_tot else None,
        "mean_latency_ms": round(sum(times_ms) / max(len(times_ms), 1), 1),
        "per_question_acc_pct": {k: round(100.0 * v[0] / max(v[1], 1), 2) for k, v in sorted(per_q.items())},
        "per_class_acc": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per_class.items())},
        "details": details,
    }
    print(f"\n=== {label} ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2), flush=True)
    return summary


def main() -> None:
    os.environ["HF_HOME"] = r"F:\tmp\hf_cache"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.cuda.reset_peak_memory_stats(device)
    print(f"Loading LiquidAI/d1-omni-600M in float16 on {device}...", flush=True)
    model = AutoModel.from_pretrained(
        "LiquidAI/d1-omni-600M",
        trust_remote_code=True,
        dtype=torch.float16,
    ).to(device).eval()

    eval_rows = [json.loads(l) for l in (DATASET_DIR / "eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    real_rows = [json.loads(l) for l in (DATASET_DIR / "real_inputs_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    eval_res = eval_split(model, eval_rows, "d1-omni-600M Zero-Shot Eval", device)
    real_res = eval_split(model, real_rows, "d1-omni-600M Zero-Shot Real Inputs", device)
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
    print(f"\nPeak CUDA VRAM: {peak_vram_mb} MB", flush=True)
    for d in real_res["details"]:
        print(f"  REAL {d['id']}: gt={d['gt_passed']} pred={d['pred_passed']} probs={d['probs']}", flush=True)

    OUT_PATH.write_text(
        json.dumps({"peak_vram_mb": peak_vram_mb, "eval": eval_res, "real": real_res}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
