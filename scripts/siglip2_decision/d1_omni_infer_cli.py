"""Fast single-pass Stage-5 Visual QA CLI using fine-tuned LiquidAI/d1-omni-600M v2 (~0.32s, 1.37 GB VRAM).

Invoked by the harness when `vlm_backend = "d1_omni"`.
Prints a single strict JSON object to stdout with 4-question probabilities, thresholds, and latency.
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
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from PIL import Image
from peft import LoraConfig, inject_adapter_in_model
import torch
from transformers import AutoModel

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import d1_omni_finetune as base  # noqa: E402

DEFAULT_WEIGHTS_DIR = Path(r"F:\models\d1_omni_600m_somi_v2")


def load_finetuned_d1_omni(weights_dir: Path, device: torch.device) -> tuple[Any, dict[str, float]]:
    os.environ.setdefault("HF_HOME", r"F:\tmp\hf_cache")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    calib_path = weights_dir / "calibration.json"
    calib = json.loads(calib_path.read_text(encoding="utf-8")) if calib_path.is_file() else {}
    # Use raw 0.50 default for balanced precision/recall unless overridden
    thresholds = {k: 0.50 for k in base.QUESTION_KEYS}

    model = AutoModel.from_pretrained(
        calib.get("base_model", base.MODEL_ID),
        trust_remote_code=True,
        dtype=torch.float16,
        local_files_only=True,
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
    return model, thresholds


def main() -> None:
    parser = argparse.ArgumentParser(description="Run d1-omni-600M v2 Stage-5 visual audit on an image.")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--prompt", required=True, type=str)
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    parser.add_argument("--threshold", type=float, default=0.50)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_load0 = time.perf_counter()
    model, thresholds = load_finetuned_d1_omni(args.weights_dir, device)
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    for k in thresholds:
        thresholds[k] = float(args.threshold)

    img = Image.open(args.image).convert("RGB")
    questions = base.build_questions(args.prompt, variant=0)
    state = f"3D asset multi-view contact sheet. Requested prompt: {args.prompt}"

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    out = model.system_one(state, questions, images=[img])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    infer_ms = (time.perf_counter() - t0) * 1000.0

    ans = out["answers"]
    probs = {k: round(float(ans[k]["noul"]), 4) for k in base.QUESTION_KEYS}
    flags = {k: bool(probs[k] >= thresholds[k]) for k in base.QUESTION_KEYS}
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
        if device.type == "cuda"
        else 0.0
    )

    payload = {
        "model": "LiquidAI/d1-omni-600M+somi_v2",
        "image": str(args.image),
        "prompt": args.prompt,
        "probs": probs,
        "flags": flags,
        "passed": not any(flags.values()),
        "load_ms": round(load_ms, 1),
        "infer_ms": round(infer_ms, 1),
        "peak_vram_mb": peak_vram_mb,
    }
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
