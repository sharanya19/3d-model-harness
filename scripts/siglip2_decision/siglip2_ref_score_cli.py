"""Reference-faithfulness cosine similarity CLI reusing LiquidAI/d1-omni-600M's built-in SigLIP2 vision tower.

Zero extra vision backbone download: uses `model.vision.tower` already cached for `d1-omni-600M`
to compute L2-normalized cosine similarities between `ref` and `front` / `hero_3q` / `back`.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HOME", r"F:\tmp\hf_cache")

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import AutoModel

MODEL_ID = "LiquidAI/d1-omni-600M"


def _prep_image(path: Path) -> Image.Image:
    """Flatten RGBA onto neutral studio grey so alpha cutouts match rendered backgrounds."""
    with Image.open(path) as raw:
        if raw.mode in ("RGBA", "LA") or (raw.mode == "P" and "transparency" in raw.info):
            rgba = raw.convert("RGBA")
            canvas = Image.new("RGB", rgba.size, (128, 128, 128))
            canvas.paste(rgba, mask=rgba.getchannel("A"))
            return canvas
        return raw.convert("RGB")


@torch.no_grad()
def _embed_image(model: Any, vision_mod: Any, img: Image.Image, device: torch.device) -> torch.Tensor:
    """Mean-pool L2-normalized embedding from d1-omni's built-in SigLIP2 NaFlex vision tower."""
    img_small = img.copy()
    img_small.thumbnail((512, 512), Image.Resampling.LANCZOS)
    inputs = vision_mod.preprocess(img_small)
    tower_param = next(model.vision.tower.parameters())
    inputs = {
        k: v.to(device, dtype=tower_param.dtype if k == "pixel_values" else v.dtype)
        for k, v in inputs.items()
    }
    hidden = model.vision.tower(**inputs).last_hidden_state.float()  # [crops, patches, D]
    mask = inputs["pixel_attention_mask"].float().unsqueeze(-1)  # [crops, patches, 1]
    pooled = (hidden * mask).sum(dim=(0, 1)) / mask.sum().clamp_min(1.0)
    return F.normalize(pooled, dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute ref-vs-view cosine similarity using d1-omni vision tower.")
    parser.add_argument("--ref-image", "--ref", dest="ref", required=True, type=Path)
    parser.add_argument("--front", type=Path, default=None)
    parser.add_argument("--hero", type=Path, default=None)
    parser.add_argument("--back", type=Path, default=None)
    parser.add_argument("--model-id", type=str, default=MODEL_ID)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    try:
        model = AutoModel.from_pretrained(
            args.model_id,
            trust_remote_code=True,
            dtype=dtype,
            local_files_only=True,
        )
    except OSError:
        model = AutoModel.from_pretrained(
            args.model_id,
            trust_remote_code=True,
            dtype=dtype,
            local_files_only=False,
        )
    # Only move the 94M vision tower to GPU (~190 MB VRAM)
    model.vision.tower.to(device).eval()
    pkg = model.__class__.__module__.rsplit(".", 1)[0]
    vision_mod = importlib.import_module(f"{pkg}.vision")

    ref_emb = _embed_image(model, vision_mod, _prep_image(args.ref), device)
    out: dict[str, Any] = {
        "model_id": f"{args.model_id}#vision.tower",
        "sim_front": None,
        "sim_hero": None,
        "sim_back": None,
    }
    for key, p in (("sim_front", args.front), ("sim_hero", args.hero), ("sim_back", args.back)):
        if p is not None and p.is_file():
            emb = _embed_image(model, vision_mod, _prep_image(p), device)
            out[key] = round(float(torch.dot(ref_emb, emb).item()), 4)

    print(json.dumps(out))


if __name__ == "__main__":
    main()
