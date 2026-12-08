"""Render all generated real Img23D GLBs into exact 894x894 3x3 labeled contact sheets via Blender 4.3.2.

Run with: F:\\tmp\\siglip2_venv\\Scripts\\python.exe
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

BLENDER_EXE = Path(r"C:\Users\sharanya\Desktop\Nikesh\byte-dev-blender-mcp\tools\blender\blender.exe")
WORKER_SCRIPT = Path(
    r"C:\Users\sharanya\.gemini\antigravity\brain\bf9d017b-622a-45e2-a1d5-323aafd010c8\scratch\colab_visual_audit\blender_render_worker.py"
)
OUT_ROOT = Path(r"F:\tmp\real_img23d_dataset")
MANIFEST_PATH = OUT_ROOT / "manifest.json"
VIEWS_DIR = OUT_ROOT / "raw_views"
SHEETS_DIR = OUT_ROOT / "contact_sheets"
RENDER_META_PATH = OUT_ROOT / "rendered_manifest.json"

TILE_ORDER = [
    ("HERO_3Q", "HERO_3Q.png"),
    ("FRONT", "FRONT.png"),
    ("BACK", "BACK.png"),
    ("LEFT", "LEFT.png"),
    ("RIGHT", "RIGHT.png"),
    ("TOP", "TOP.png"),
    ("MACRO_DETAIL", "MACRO_DETAIL.png"),
    ("WIREFRAME", "WIREFRAME.png"),
]


def stitch_contact_sheet(view_dir: Path, out_png: Path, title_note: str = "") -> bool:
    """Stitch 8 rendered 298x298 views into an 894x894 3x3 labeled contact sheet."""
    tile_w, tile_h = 298, 298
    sheet = Image.new("RGB", (tile_w * 3, tile_h * 3), (24, 26, 30))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except Exception:
        font = ImageFont.load_default()

    loaded = 0
    for idx, (label, fname) in enumerate(TILE_ORDER):
        fpath = view_dir / fname
        if not fpath.exists():
            continue
        tile = Image.open(fpath).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        r, c = divmod(idx, 3)
        x0, y0 = c * tile_w, r * tile_h
        sheet.paste(tile, (x0, y0))
        draw.rectangle([x0, y0, x0 + tile_w, y0 + 24], fill=(15, 17, 22))
        draw.text((x0 + 8, y0 + 4), label, fill=(240, 240, 245), font=font)
        loaded += 1

    if loaded < 6:
        return False

    # Bottom-right 9th info tile
    x0, y0 = 2 * tile_w, 2 * tile_h
    draw.rectangle([x0, y0, x0 + tile_w, y0 + tile_h], fill=(20, 22, 26))
    draw.text((x0 + 12, y0 + 24), "REAL IMG23D AUDIT", fill=(180, 210, 255), font=font)
    if title_note:
        draw.text((x0 + 12, y0 + 54), title_note[:32], fill=(210, 210, 215), font=font)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return True


def main() -> None:
    manifest: list[dict[str, Any]] = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    VIEWS_DIR.mkdir(parents=True, exist_ok=True)
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)

    # Render in batches of 15 using a minimal Blender helper so we only render the real mesh (no synthetic corruption)
    blender_inline = OUT_ROOT / "_render_real_batch.py"
    blender_inline.write_text(
        f"""
import json, sys
from pathlib import Path
sys.path.insert(0, r"{WORKER_SCRIPT.parent}")
import blender_render_worker as w
import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
jobs = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
out_root = Path(argv[1])
results = []
for job in jobs:
    uid = job["id"]
    glb = job["glb_path"]
    out_dir = out_root / uid
    if (out_dir / "WIREFRAME.png").exists():
        results.append({{"id": uid, "ok": True, "cached": True}})
        continue
    try:
        w.clear_scene()
        scene = bpy.context.scene
        w.configure_cycles_cpu(scene, res=298, samples=10)
        w.add_studio_lights(scene)
        obj = w.import_and_normalize_glb(glb)
        if obj is None:
            results.append({{"id": uid, "ok": False, "error": "no_mesh"}})
            continue
        # Ensure vertex colors render cleanly in Cycles if no image texture is bound
        me = obj.data
        if getattr(me, "color_attributes", None) and len(me.color_attributes) > 0:
            ca_name = me.color_attributes[0].name
            if not me.materials:
                mat = bpy.data.materials.new("VertexColorMat")
                mat.use_nodes = True
                nt = mat.node_tree
                bsdf = nt.nodes.get("Principled BSDF")
                vcol = nt.nodes.new("ShaderNodeVertexColor")
                vcol.layer_name = ca_name
                if bsdf:
                    nt.links.new(vcol.outputs["Color"], bsdf.inputs["Base Color"])
                    bsdf.inputs["Roughness"].default_value = 0.65
                me.materials.append(mat)
        w.render_8_views(scene, obj, out_dir)
        results.append({{"id": uid, "ok": True}})
    except Exception as exc:
        results.append({{"id": uid, "ok": False, "error": str(exc)}})
Path(argv[0]).with_suffix(".results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print(f"Batch done: {{sum(1 for r in results if r['ok'])}}/{{len(results)}}")
""",
        encoding="utf-8",
    )

    t0 = time.perf_counter()
    batch_size = 15
    for start in range(0, len(manifest), batch_size):
        batch = manifest[start : start + batch_size]
        jobs_json = OUT_ROOT / f"render_batch_{start}.json"
        jobs_json.write_text(json.dumps(batch, indent=2), encoding="utf-8")
        print(f"[Blender] Rendering batch {start+1}..{start+len(batch)} / {len(manifest)}...", flush=True)
        subprocess.run(
            [
                str(BLENDER_EXE),
                "--background",
                "--factory-startup",
                "--python",
                str(blender_inline),
                "--",
                str(jobs_json),
                str(VIEWS_DIR),
            ],
            check=True,
        )

    rendered = []
    for item in manifest:
        sheet_png = SHEETS_DIR / f"{item['id']}.png"
        ok = stitch_contact_sheet(VIEWS_DIR / item["id"], sheet_png, title_note=item["backend"])
        if ok:
            rec = dict(item)
            rec["contact_sheet"] = str(sheet_png)
            rendered.append(rec)

    RENDER_META_PATH.write_text(json.dumps(rendered, indent=2), encoding="utf-8")
    print(f"[Done] Stitched {len(rendered)}/{len(manifest)} real contact sheets in {time.perf_counter()-t0:.1f}s -> {RENDER_META_PATH}", flush=True)


if __name__ == "__main__":
    main()
