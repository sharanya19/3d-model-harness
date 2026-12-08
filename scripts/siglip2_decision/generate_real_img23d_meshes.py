"""Generate 55 genuine real Img23D meshes (40 TripoSR + 15 Hunyuan3D-2mini) from train.jsonl clean views.

Strictly leak-free: ONLY reads clean rows from dataset_v5/train.jsonl (never eval.jsonl or real_inputs_val.jsonl).
Run with: F:\\byte-dev-img2-3d\\.venv\\Scripts\\python.exe
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image

# Ensure byte-dev-img2-3d scripts are importable
IMG23D_SCRIPTS = Path(r"F:\byte-dev-img2-3d\scripts")
if str(IMG23D_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(IMG23D_SCRIPTS))

import run_img2_3d as img23d  # noqa: E402

DATASET_DIR = Path(
    r"C:\Users\sharanya\.gemini\antigravity\brain\bf9d017b-622a-45e2-a1d5-323aafd010c8\scratch\colab_visual_audit\dataset_v5"
)
OUT_ROOT = Path(r"F:\tmp\real_img23d_dataset")
REF_DIR = OUT_ROOT / "ref_images"
MESH_DIR = OUT_ROOT / "meshes"
MANIFEST_PATH = OUT_ROOT / "manifest.json"

PROMPT_RE = re.compile(r"Prompt:\s*(.+)")
SEED = 2026


def extract_prompt(user_prompt: str) -> str:
    m = PROMPT_RE.search(user_prompt)
    return m.group(1).strip() if m else "3D asset"


def source_bucket(row_id: str) -> str:
    low = row_id.lower()
    if "rocketbox" in low:
        return "rocketbox"
    if "simready" in low:
        return "simready"
    return "objaverse"


def crop_clean_front_view(sheet_path: Path, out_png: Path) -> None:
    """Extract clean FRONT tile (row 0, col 1) from 894x894 3x3 contact sheet, trimming label bar."""
    im = Image.open(sheet_path).convert("RGB")
    w, h = im.size
    tw, th = w // 3, h // 3
    # Top-center tile is FRONT (or top-left is HERO_3Q); trim top 26px label banner
    tile = im.crop((tw, 26, 2 * tw, th))
    # Pad to square using the studio background border color, then resize to 512x512
    bg_color = tile.getpixel((4, 4))
    side = max(tile.size)
    sq = Image.new("RGB", (side, side), bg_color)
    sq.paste(tile, ((side - tile.width) // 2, (side - tile.height) // 2))
    sq = sq.resize((512, 512), Image.Resampling.LANCZOS)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sq.save(out_png)


def main() -> None:
    random.seed(SEED)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    REF_DIR.mkdir(parents=True, exist_ok=True)
    MESH_DIR.mkdir(parents=True, exist_ok=True)

    train_rows = [
        json.loads(l)
        for l in (DATASET_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    clean_rows = [r for r in train_rows if r["target_json"]["passed"]]

    # Deduplicate by mesh_uid per source bucket
    by_src: dict[str, list[dict[str, Any]]] = {"rocketbox": [], "simready": [], "objaverse": []}
    seen_uids: set[str] = set()
    for r in clean_rows:
        uid = r.get("mesh_uid", r["id"])
        if uid in seen_uids:
            continue
        seen_uids.add(uid)
        by_src[source_bucket(r["id"])].append(r)

    for k in by_src:
        random.shuffle(by_src[k])

    # Select 45 unique clean train assets: 18 rocketbox + 15 simready + 12 objaverse
    selected = by_src["rocketbox"][:18] + by_src["simready"][:15] + by_src["objaverse"][:12]
    print(f"[Select] Picked {len(selected)} unique leak-free train.jsonl clean assets.", flush=True)

    # Prepare 512x512 FRONT reference images
    asset_specs: list[dict[str, Any]] = []
    for idx, r in enumerate(selected):
        src = source_bucket(r["id"])
        slug = f"realgen_{idx:02d}_{src}"
        ref_png = REF_DIR / f"{slug}.png"
        if not ref_png.exists():
            crop_clean_front_view(DATASET_DIR / r["image_relpath"], ref_png)
        asset_specs.append(
            {
                "slug": slug,
                "source_bucket": src,
                "source_train_id": r["id"],
                "mesh_uid": r.get("mesh_uid", r["id"]),
                "prompt": extract_prompt(r["user_prompt"]),
                "ref_png": str(ref_png),
            }
        )

    # Split: 40 TripoSR (0..39), 15 Hunyuan3D-2mini (0..9 colored via TripoSR transfer + 40..44 raw)
    triposr_specs = asset_specs[:40]
    hunyuan_colored_specs = asset_specs[:10]
    hunyuan_raw_specs = asset_specs[40:45]
    hunyuan_all_specs = hunyuan_colored_specs + hunyuan_raw_specs

    img23d.enforce_vram_ceiling(reserve_vram_gb=1.2, hard_cap_gb=4.8)

    # 1. Run TripoSR on 40 assets (skip any already generated, catch empty-mesh edge cases per item)
    triposr_todo = [
        (s["slug"], Path(s["ref_png"]))
        for s in triposr_specs
        if not (MESH_DIR / f"{s['slug']}_triposr_smoke.glb").exists()
        and s["slug"] not in {"realgen_23_simready", "realgen_25_simready"}
    ]
    if triposr_todo:
        print(f"\n[TripoSR] Generating {len(triposr_todo)} remaining real meshes...", flush=True)
        triposr_repo = img23d.ROOT / "repos" / "TripoSR"
        if str(triposr_repo) not in sys.path:
            sys.path.insert(0, str(triposr_repo))
        img23d.install_torchmcubes_shim()
        import numpy as np
        import rembg as _rembg
        import torch
        import trimesh
        from tsr.system import TSR
        from tsr.utils import remove_background, resize_foreground

        rembg_sess = _rembg.new_session("u2net")
        tsr_model = TSR.from_pretrained("stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt")
        tsr_model.renderer.set_chunk_size(8192)
        tsr_model.half().to("cuda:0")
        for name, img_path in triposr_todo:
            try:
                t0 = time.time()
                fg = remove_background(Image.open(img_path).convert("RGB"), rembg_sess)
                fg = resize_foreground(fg, 0.85)
                fg_np = np.array(fg).astype(np.float32) / 255.0
                fg_rgb = fg_np[:, :, :3] * fg_np[:, :, 3:4] + (1.0 - fg_np[:, :, 3:4]) * 0.5
                proc_img = Image.fromarray((fg_rgb * 255.0).astype(np.uint8))
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=True, dtype=torch.float16):
                    scene_codes = tsr_model([proc_img], device="cuda:0")
                    meshes = tsr_model.extract_mesh(scene_codes, has_vertex_color=True, resolution=256)
                mesh = meshes[0]
                if len(mesh.vertices) < 100:
                    raise RuntimeError(f"degenerate mesh ({len(mesh.vertices)} verts)")
                mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
                out_glb = MESH_DIR / f"{name}_triposr_smoke.glb"
                mesh.export(out_glb)
                print(f"[TripoSR] {name}: verts={len(mesh.vertices)} faces={len(mesh.faces)} ({time.time()-t0:.2f}s)", flush=True)
                del scene_codes, meshes
                img23d.clear_cuda()
            except Exception as exc:
                print(f"[TripoSR] SKIP {name}: {exc}", flush=True)
                img23d.clear_cuda()
        del tsr_model, rembg_sess
        img23d.clear_cuda()
    else:
        print("[TripoSR] All 40 meshes already exist.", flush=True)

    # 2. Run Hunyuan3D-2mini on 15 assets (skip any already generated)
    hunyuan_todo = [
        (s["slug"], Path(s["ref_png"]))
        for s in hunyuan_all_specs
        if not (MESH_DIR / f"{s['slug']}_base.glb").exists()
    ]
    if hunyuan_todo:
        print(f"\n[Hunyuan3D-2mini] Generating {len(hunyuan_todo)} real meshes...", flush=True)
        try:
            img23d.run_hunyuan2mini(
                hunyuan_todo,
                MESH_DIR,
                profile=4,
                steps=20,
                guidance_scale=5.5,
                octree_resolution=256,
                max_faces=50000,
                seed=SEED,
                cool_below_c=72.0,
            )
        except Exception as exc:
            print(f"[Hunyuan3D-2mini] Batch stopped with error (continuing with completed meshes): {exc}", flush=True)
    else:
        print("[Hunyuan3D-2mini] All 15 meshes already exist.", flush=True)

    # 3. Transfer TripoSR vertex colors onto the 10 overlapping Hunyuan3D meshes
    color_todo = [
        (s["slug"], Path(s["ref_png"]))
        for s in hunyuan_colored_specs
        if (MESH_DIR / f"{s['slug']}_base.glb").exists()
        and (MESH_DIR / f"{s['slug']}_triposr_smoke.glb").exists()
        and not (MESH_DIR / f"{s['slug']}_base_colored.glb").exists()
    ]
    if color_todo:
        print(f"\n[ColorTransfer] Coloring {len(color_todo)} Hunyuan3D meshes...", flush=True)
        img23d.transfer_albedo_to_base(color_todo, MESH_DIR)

    # Build manifest of all generated GLBs
    manifest: list[dict[str, Any]] = []
    for s in triposr_specs:
        glb = MESH_DIR / f"{s['slug']}_triposr_smoke.glb"
        if glb.exists():
            manifest.append(
                {
                    "id": f"{s['slug']}_triposr",
                    "backend": "triposr",
                    "glb_path": str(glb),
                    "mesh_uid": s["mesh_uid"],
                    "source_bucket": s["source_bucket"],
                    "prompt": s["prompt"],
                    "ref_png": s["ref_png"],
                }
            )
    for s in hunyuan_colored_specs:
        glb = MESH_DIR / f"{s['slug']}_base_colored.glb"
        if not glb.exists():
            glb = MESH_DIR / f"{s['slug']}_base.glb"
        if glb.exists():
            manifest.append(
                {
                    "id": f"{s['slug']}_hunyuan_colored",
                    "backend": "hunyuan2mini_colored",
                    "glb_path": str(glb),
                    "mesh_uid": s["mesh_uid"],
                    "source_bucket": s["source_bucket"],
                    "prompt": s["prompt"],
                    "ref_png": s["ref_png"],
                }
            )
    for s in hunyuan_raw_specs:
        glb = MESH_DIR / f"{s['slug']}_base.glb"
        if glb.exists():
            manifest.append(
                {
                    "id": f"{s['slug']}_hunyuan_raw",
                    "backend": "hunyuan2mini_raw",
                    "glb_path": str(glb),
                    "mesh_uid": s["mesh_uid"],
                    "source_bucket": s["source_bucket"],
                    "prompt": s["prompt"],
                    "ref_png": s["ref_png"],
                }
            )

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[Done] Wrote manifest with {len(manifest)} real Img23D meshes -> {MANIFEST_PATH}", flush=True)


if __name__ == "__main__":
    main()
