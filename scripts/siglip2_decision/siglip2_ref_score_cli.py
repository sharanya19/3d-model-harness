"""Offline SigLIP2 cosine similarity scorer for Img23D reference faithfulness.

Computes L2-normalized SigLIP2 vision embeddings for a reference photo and raw
FRONT / HERO_3Q / BACK 3D renders in a single batched forward pass (~25-60ms
after model load), emitting one JSON line to stdout.

Intended to run inside ``F:\\tmp\\siglip2_venv\\Scripts\\python.exe`` with
offline cache ``F:\\tmp\\hf_cache``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

# Must be set before importing transformers / huggingface_hub
os.environ.setdefault("HF_HOME", r"F:\tmp\hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import AutoProcessor, SiglipModel

DEFAULT_MODEL_ID = "google/siglip2-large-patch16-512"
_NEUTRAL_BG = (229, 231, 235)


def _prepare_fg_crop(path: Path) -> Image.Image:
    """Composite alpha onto neutral grey and tightly crop around the foreground."""
    with Image.open(path) as raw:
        has_alpha = raw.mode in ("RGBA", "LA") or (
            raw.mode == "P" and "transparency" in raw.info
        )
        if has_alpha:
            rgba = raw.convert("RGBA")
            arr = np.asarray(rgba, dtype=np.uint8)
            alpha = arr[:, :, 3]
            canvas = Image.new("RGB", rgba.size, _NEUTRAL_BG)
            canvas.paste(rgba, mask=rgba.getchannel("A"))
            rgb = np.asarray(canvas, dtype=np.uint8)
            if float((alpha < 128).mean()) > 0.02:
                fg = alpha >= 128
            else:
                fg = _corner_fg_mask(rgb)
        else:
            rgb_img = raw.convert("RGB")
            rgb = np.asarray(rgb_img, dtype=np.uint8)
            fg = _corner_fg_mask(rgb)

    ys, xs = np.where(fg)
    if ys.size < 64:
        return Image.fromarray(rgb, mode="RGB")

    h, w, _ = rgb.shape
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    pad_y = max(2, int(round(0.04 * (y1 - y0))))
    pad_x = max(2, int(round(0.04 * (x1 - x0))))
    y0 = max(0, y0 - pad_y)
    y1 = min(h, y1 + pad_y)
    x0 = max(0, x0 - pad_x)
    x1 = min(w, x1 + pad_x)
    return Image.fromarray(rgb[y0:y1, x0:x1], mode="RGB")


def _corner_fg_mask(rgb: np.ndarray) -> np.ndarray:
    h, w, _ = rgb.shape
    if h < 16 or w < 16:
        return np.ones((h, w), dtype=bool)
    corners = np.stack(
        [
            rgb[4, 4],
            rgb[4, w - 5],
            rgb[h - 5, 4],
            rgb[h - 5, w - 5],
        ],
        axis=0,
    ).astype(np.float32)
    bg = np.median(corners, axis=0)
    dist = np.abs(rgb.astype(np.float32) - bg[None, None, :]).max(axis=-1)
    return dist > 14.0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute SigLIP2 cosine similarities between reference photo and 3D render views."
    )
    parser.add_argument("--ref-image", required=True, type=Path)
    parser.add_argument("--front", type=Path, default=None)
    parser.add_argument("--hero", type=Path, default=None)
    parser.add_argument("--back", type=Path, default=None)
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    if not args.ref_image.is_file():
        raise FileNotFoundError(f"Reference image not found: {args.ref_image}")

    view_items: list[tuple[str, Path]] = []
    for key, p in (("front", args.front), ("hero", args.hero), ("back", args.back)):
        if p is not None and p.is_file():
            view_items.append((key, p))

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    t_load0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model_id, local_files_only=True)
    model = SiglipModel.from_pretrained(args.model_id, local_files_only=True)
    vision_model = model.vision_model.to(device=device, dtype=dtype).eval()
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    images = [_prepare_fg_crop(args.ref_image)] + [_prepare_fg_crop(p) for _, p in view_items]
    inputs = processor(images=images, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device=device, dtype=dtype)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_inf0 = time.perf_counter()
    with torch.no_grad():
        v_out = vision_model(pixel_values=pixel_values)
        embs = F.normalize(v_out.pooler_output.float(), dim=-1)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    infer_ms = (time.perf_counter() - t_inf0) * 1000.0

    ref_emb = embs[0]
    sims: dict[str, float | None] = {
        "sim_front": None,
        "sim_hero": None,
        "sim_back": None,
    }
    for idx, (key, _) in enumerate(view_items, start=1):
        sims[f"sim_{key}"] = round(float((ref_emb * embs[idx]).sum().item()), 4)

    payload = {
        "model": args.model_id,
        "ref_image": str(args.ref_image),
        **sims,
        "load_ms": round(load_ms, 1),
        "infer_ms": round(infer_ms, 1),
    }
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
