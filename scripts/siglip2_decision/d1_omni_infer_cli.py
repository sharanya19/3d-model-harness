"""Jev-style Single-Pass Stage-5 Adversarial Reviewer using fine-tuned LiquidAI/d1-omni-600M v2.

Upgrades over naive single-threshold inference:
1. Dual-paraphrase agreement voting (canonical v0 + paraphrase v1 in ONE cached image pass):
   computes `probs_mean` and epistemic `disagreement = |p_v0 - p_v1|`.
2. Native `d1-omni` `choice` localization (`worst_view` and `surface_defect_kind`) in the same
   forward pass (0 extra image encoding cost) so repair feedback is actionable and view-localized.
3. Jev Selective Abstention (`tau_low`, `tau_high`, `max_disagreement`):
   - `decision = "pass"`    when all `p_mean < tau_low` and `max_disagreement < max_disagreement_thresh`
   - `decision = "fail"`    when any `p_mean >= tau_high`
   - `decision = "abstain"` when uncertain (`tau_low <= max_p < tau_high` or high paraphrase disagreement),
     allowing the harness to escalate ONLY ambiguous assets to Tier-2 full VLM critique.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Must be set before importing transformers / huggingface_hub
os.environ.setdefault("HF_HOME", r"F:\tmp\hf_cache")

from PIL import Image
from peft import LoraConfig, inject_adapter_in_model
import torch
from transformers import AutoModel

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import d1_omni_finetune as base  # noqa: E402

DEFAULT_WEIGHTS_DIR = Path(r"F:\models\d1_omni_600m_somi_v2")


def build_jev_questions(prompt: str) -> dict[str, dict[str, Any]]:
    """Build 10-question single-pass Decision Index strictly in-distribution on 1 contact sheet."""
    q_v0 = base.build_questions(prompt, variant=0)
    q_v1 = base.build_questions(prompt, variant=1)
    combined: dict[str, dict[str, Any]] = {}
    for k in base.QUESTION_KEYS:
        combined[f"v0_{k}"] = q_v0[k]
        combined[f"v1_{k}"] = q_v1[k]

    combined["worst_view"] = {
        "type": "choice",
        "instructions": "Which view tile in the contact sheet most clearly shows any visual defect (or GENERAL if uniform across all views)?",
        "criteria": {
            "HERO_3Q": "3/4 hero perspective view",
            "FRONT": "Front orthographic view",
            "BACK": "Back orthographic view",
            "LEFT": "Left side profile view",
            "RIGHT": "Right side profile view",
            "TOP": "Top-down view",
            "MACRO_DETAIL": "Close-up macro detail view",
            "GENERAL": "Uniform across all views or clean asset",
        },
    }
    combined["surface_defect_kind"] = {
        "type": "choice",
        "instructions": "If there is a surface or material defect, which specific type is most prominent?",
        "criteria": {
            "none": "Clean surface and textures with no visible material defect",
            "unpainted_monochrome_clay": "Unpainted monochrome white/grey clay surface lacking expected colors/textures",
            "melted_clay_blobbing": "Melted, lumpy, low-detail blobby geometry or crushed facial features",
            "seam_tear_or_hole": "Visible vertical seam split, open mesh tear, or hole",
            "glare_or_texture_bleed": "Harsh specular white glare blowout, magenta missing texture, or UV border flash",
        },
    }
    return combined


def load_finetuned_d1_omni(weights_dir: Path, device: torch.device) -> Any:
    calib_path = weights_dir / "calibration.json"
    calib = json.loads(calib_path.read_text(encoding="utf-8")) if calib_path.is_file() else {}

    base_model_id = calib.get("base_model", base.MODEL_ID)
    try:
        model = AutoModel.from_pretrained(
            base_model_id,
            trust_remote_code=True,
            dtype=torch.float16,
            local_files_only=True,
        ).to(device)
    except OSError:
        model = AutoModel.from_pretrained(
            base_model_id,
            trust_remote_code=True,
            dtype=torch.float16,
            local_files_only=False,
        ).to(device)

    ckpt_candidates = [
        weights_dir / "somi_d1_omni_v2_lora_and_head.pt",
        weights_dir / "somi_d1_omni_lora_and_head.pt",
    ]
    ckpt_path = next((p for p in ckpt_candidates if p.is_file()), None)
    if ckpt_path is not None:
        lora_cfg = LoraConfig(
            r=base.LORA_R,
            lora_alpha=base.LORA_ALPHA,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"],
            bias="none",
        )
        inject_adapter_in_model(lora_cfg, model.encoder)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=False)
        base.merge_lora_in_place(model.encoder)
        model.vision.projector.half()
        model.head.half()

    model.encoder.eval()
    model.vision.projector.eval()
    model.head.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Jev-style d1-omni-600M v2 adversarial review.")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--prompt", required=True, type=str)
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--tau-low", type=float, default=0.35)
    parser.add_argument("--tau-high", type=float, default=0.72)
    parser.add_argument("--max-disagreement", type=float, default=0.20)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_load0 = time.perf_counter()
    model = load_finetuned_d1_omni(args.weights_dir, device)
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    img = Image.open(args.image).convert("RGB")
    images = [img]
    state = f"3D asset multi-view contact sheet. Requested prompt: {args.prompt}"

    questions = build_jev_questions(args.prompt)
    eval_keys = list(base.QUESTION_KEYS)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    out = model.system_one(state, questions, images=images)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    infer_ms = (time.perf_counter() - t0) * 1000.0

    ans = out["answers"]
    probs_v0 = {k: round(float(ans[f"v0_{k}"]["noul"]), 4) for k in eval_keys}
    probs_v1 = {k: round(float(ans[f"v1_{k}"]["noul"]), 4) for k in eval_keys}
    probs = {k: round(0.5 * (probs_v0[k] + probs_v1[k]), 4) for k in eval_keys}
    disagreement = {k: round(abs(probs_v0[k] - probs_v1[k]), 4) for k in eval_keys}
    flags = {k: bool(probs[k] >= args.threshold) for k in eval_keys}

    max_p = max(probs.values())
    max_dis = max(disagreement.values())
    if max_p >= args.tau_high:
        decision = "fail"
    elif max_p < args.tau_low and max_dis < args.max_disagreement:
        decision = "pass"
    else:
        decision = "abstain"

    worst_view_ans = ans["worst_view"]
    surf_kind_ans = ans["surface_defect_kind"]
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
        if device.type == "cuda"
        else 0.0
    )

    payload = {
        "model": "LiquidAI/d1-omni-600M+somi_v2",
        "image": str(args.image),
        "prompt": args.prompt,
        "decision": decision,
        "probs": probs,
        "probs_v0": probs_v0,
        "probs_v1": probs_v1,
        "disagreement": disagreement,
        "flags": flags,
        "worst_view": worst_view_ans["choice"],
        "worst_view_confidence": round(float(worst_view_ans["confidence"]), 4),
        "surface_defect_kind": surf_kind_ans["choice"],
        "surface_defect_confidence": round(float(surf_kind_ans["confidence"]), 4),
        "passed": decision == "pass",
        "load_ms": round(load_ms, 1),
        "infer_ms": round(infer_ms, 1),
        "peak_vram_mb": peak_vram_mb,
    }
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
