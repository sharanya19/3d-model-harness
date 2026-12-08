"""Turnkey Studio facade for running the 3D Asset Production Harness from Jupyter or Google Colab.

Keeps notebooks ultra-minimal (~10-20 lines per cell) by encapsulating environment detection,
model setup, input handling, 3D generation, Blender rendering, and Stage-5 Jev adversarial review
inside the core harness package.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import types
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

from harness.config import HarnessConfig, load_config
from harness.llm.vlm import VlmReviewer, stitch_contact_sheet
from harness.schemas import AssetSpec

PRESETS: dict[str, dict[str, str]] = {
    "Ultra PBR Colab (Hunyuan3D-2.1 Full PBR + Somi Jev)": {
        "main_llm": "Qwen2.5-14B-Instruct-AWQ (Colab L4/A100)",
        "adversarial_reviewer": "somi-d1-omni-600M-v2 (Recommended)",
        "generator_3d": "hunyuan2_1_pbr (Full PBR, L4/A100)",
    },
    "High-VRAM Colab (Hunyuan3D-2.0 Octree 512 + Paint + Somi Jev)": {
        "main_llm": "Qwen2.5-14B-Instruct-AWQ (Colab L4/A100)",
        "adversarial_reviewer": "somi-d1-omni-600M-v2 (Recommended)",
        "generator_3d": "hunyuan2_full_ultra (Octree 512 + Paint, L4/A100)",
    },
    "Balanced (Hunyuan3D-2mini + Paint + Somi Jev)": {
        "main_llm": "gemma-4-E2B-it-Q4_K_M",
        "adversarial_reviewer": "somi-d1-omni-600M-v2 (Recommended)",
        "generator_3d": "hunyuan2mini_paint (Isolated 2-Step)",
    },
    "Fast Smoke (TripoSR + Somi Jev)": {
        "main_llm": "None (Direct Img23D)",
        "adversarial_reviewer": "somi-d1-omni-600M-v2 (Recommended)",
        "generator_3d": "triposr_fast",
    },
}


@dataclass
class StudioContext:
    in_colab: bool
    is_windows: bool
    repo_dir: Path
    studio_root: Path
    hf_cache_dir: Path
    weights_dir: Path
    blender_exe: Path
    d1_omni_python: Path
    harness_config: HarnessConfig
    cfg: dict[str, Any] = field(default_factory=dict)


@dataclass
class StudioInput:
    run_dir: Path
    raw_photo_path: Path
    clean_ref_path: Path
    prompt: str
    asset_type: str


@dataclass
class StudioResult:
    run_dir: Path
    final_glb: Path
    final_sheet: Path
    audit_json: Path
    passed: bool
    decision: str
    score: int
    summary: str
    defects: list[dict[str, Any]]


def _display_safe(obj: Any) -> None:
    try:
        from IPython.display import display

        display(obj)
    except Exception:
        pass


def _display_html(html: str) -> None:
    try:
        from IPython.display import HTML, display

        display(HTML(html))
    except Exception:
        pass


def _run_cmd(cmd: list[str], *, cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(c) for c in cmd], cwd=str(cwd) if cwd else None, check=check, text=True)


def _has_module(name: str) -> bool:
    """Safe module existence check that handles in-memory shims whose __spec__ is None."""
    if name in sys.modules:
        return True
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _run_async(coro: Any) -> Any:
    """Run an async coroutine safely whether or not a Jupyter/Colab event loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _ensure_colab_packages() -> None:
    """Install lightweight Python runtime deps missing on a fresh Colab GPU instance."""
    needed = [
        ("huggingface_hub", "huggingface_hub"),
        ("safetensors", "safetensors"),
        ("peft", "peft"),
        ("accelerate", "accelerate"),
        ("scipy", "scipy"),
        ("trimesh", "trimesh"),
        ("rembg", "rembg"),
        ("onnxruntime", "onnxruntime"),
    ]
    missing = [pkg for mod, pkg in needed if not _has_module(mod)]
    if missing:
        print(f"[Setup] Installing missing Colab packages: {', '.join(missing)}...")
        _run_cmd([sys.executable, "-m", "pip", "install", "-q", *missing])


def setup_studio(
    *,
    preset: str = "Balanced (Hunyuan3D-2mini + Paint + Somi Jev)",
    main_llm: str = "gemma-4-E2B-it-Q4_K_M",
    adversarial_reviewer: str = "somi-d1-omni-600M-v2 (Recommended)",
    generator_3d: str = "hunyuan2mini_paint (Isolated 2-Step)",
    max_adversarial_loops: int = 3,
    target_engine: str = "gltf_opengl",
    poly_budget: int = 15000,
    paint_resolution: int = 768,
    trim_floor_reflection: bool = True,
    strict_ref_gate: bool = True,
    dry_run: bool | None = None,
) -> StudioContext:
    """1-click setup for both Google Colab (Linux) and Local Windows."""
    if preset in PRESETS:
        p = PRESETS[preset]
        if generator_3d != p["generator_3d"]:
            print(
                f"[Note] PRESET='{preset}' overrode GENERATOR_3D='{generator_3d}' -> '{p['generator_3d']}'. "
                "Pick PRESET='Custom (Use 3 Selectors Below)' to use individual model dropdowns."
            )
        main_llm = p["main_llm"]
        adversarial_reviewer = p["adversarial_reviewer"]
        generator_3d = p["generator_3d"]

    in_colab = ("google.colab" in sys.modules) or (Path("/content").is_dir() and platform.system().lower() != "windows")
    is_windows = platform.system().lower() == "windows"
    if dry_run is None:
        dry_run = os.environ.get("STUDIO_DRY_RUN", "0").strip() == "1"

    cfg = {
        "preset": preset,
        "main_llm": main_llm,
        "adversarial_reviewer": adversarial_reviewer,
        "generator_3d": generator_3d,
        "max_adversarial_loops": int(max(1, min(3, max_adversarial_loops))),
        "target_engine": target_engine,
        "poly_budget": int(poly_budget),
        "paint_resolution": int(paint_resolution) if int(paint_resolution) in (512, 768) else 768,
        "trim_floor_reflection": bool(trim_floor_reflection),
        "strict_ref_gate": bool(strict_ref_gate),
    }

    if in_colab and not is_windows:
        repo_dir = Path("/content/3d-model-harness")
        studio_root = Path("/content/studio_runs")
        hf_cache_dir = Path("/content/hf_cache")
        weights_dir = Path("/content/models/d1_omni_600m_somi_v2")
        blender_exe = Path("/content/blender-4.3.2-linux-x64/blender")
        d1_omni_python = Path(sys.executable)

        # Install missing Python runtime deps & headless Blender 4.3.2 LTS if missing
        if not dry_run:
            _ensure_colab_packages()
        if not blender_exe.is_file() and not dry_run:
            tar_path = Path("/content/blender.tar.xz")
            print("[Setup] Downloading headless Blender 4.3.2 LTS (Linux)...")
            urllib.request.urlretrieve(
                "https://download.blender.org/release/Blender4.3/blender-4.3.2-linux-x64.tar.xz",
                tar_path,
            )
            _run_cmd(["tar", "-xf", str(tar_path), "-C", "/content/"])
            tar_path.unlink(missing_ok=True)
    else:
        repo_dir = Path(__file__).resolve().parents[2]
        studio_root = repo_dir / "artifacts" / "studio_runs"
        hf_cache_dir = Path(os.environ.get("HF_HOME", r"F:\tmp\hf_cache"))
        weights_dir = Path(r"F:\models\d1_omni_600m_somi_v2")
        base_cfg = load_config(repo_dir / "harness.toml") if (repo_dir / "harness.toml").is_file() else HarnessConfig()
        blender_exe = base_cfg.blender_exe
        d1_omni_python = base_cfg.d1_omni_python if base_cfg.d1_omni_python.is_file() else Path(sys.executable)

    studio_root.mkdir(parents=True, exist_ok=True)
    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_cache_dir)

    # Fetch public Somi v2 weights + warm LiquidAI/d1-omni-600M if missing (zero separate siglip2-large download!)
    ckpt_file = weights_dir / "somi_d1_omni_v2_lora_and_head.pt"
    if not dry_run and "somi-d1-omni" in adversarial_reviewer and not ckpt_file.is_file():
        from huggingface_hub import hf_hub_download

        print("[Setup] Downloading public somi-adversarial-review-decision weights...")
        dl_dir = weights_dir.parent / "_hf_dl"
        for fname in ("somi_d1_omni_v2_lora_and_head.pt", "calibration.json"):
            hf_hub_download(
                repo_id="nikeshthapa255/somi-adversarial-review-decision",
                filename=f"d1_omni_600m_v2/{fname}",
                local_dir=str(dl_dir),
            )
            shutil.copy2(dl_dir / "d1_omni_600m_v2" / fname, weights_dir / fname)

    if not dry_run and in_colab and "d1-omni" in adversarial_reviewer:
        from transformers import AutoModel

        print("[Setup] Warming LiquidAI/d1-omni-600M cache (includes built-in vision tower)...")
        AutoModel.from_pretrained("LiquidAI/d1-omni-600M", trust_remote_code=True, dtype="auto")

    # Load or synthesize HarnessConfig
    if (repo_dir / "harness.toml").is_file() and not in_colab:
        hcfg = load_config(repo_dir / "harness.toml")
    else:
        hcfg = HarnessConfig(
            workspace_dir=repo_dir,
            artifacts_dir=studio_root,
            blender_exe=blender_exe,
            d1_omni_python=d1_omni_python,
            d1_omni_weights_dir=weights_dir,
            default_engine=target_engine,  # type: ignore[arg-type]
        )

    gpu_info = "CPU"
    try:
        import torch

        if torch.cuda.is_available():
            gpu_info = f"{torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)"
    except Exception:
        pass

    print(
        f"[Studio Ready] Env={'Colab' if in_colab else 'Local'} | GPU={gpu_info} | "
        f"MainLLM={main_llm} | Reviewer={adversarial_reviewer} | 3D={generator_3d}"
    )
    return StudioContext(
        in_colab=in_colab,
        is_windows=is_windows,
        repo_dir=repo_dir,
        studio_root=studio_root,
        hf_cache_dir=hf_cache_dir,
        weights_dir=weights_dir,
        blender_exe=blender_exe,
        d1_omni_python=d1_omni_python,
        harness_config=hcfg,
        cfg=cfg,
    )


def _auto_caption_image(image_path: Path, *, in_colab: bool) -> str | None:
    """Auto-generate a concise 3D subject prompt from the reference image when PROMPT is left blank.

    1. Tries a local OpenAI-compatible vision server (e.g. llama-server running Gemma-4) if reachable.
    2. On Colab GPU, falls back to lightweight ungated BLIP captioning (~1s) and immediately frees VRAM.
    """
    # 1. Local vision LLM server (e.g. Gemma-4 E2B/E4B via llama-server on :8080)
    try:
        import base64
        import httpx

        b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        resp = httpx.post(
            "http://127.0.0.1:8080/v1/chat/completions",
            json={
                "model": "local",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "Describe the single 3D subject in this image in one concise phrase "
                                    "(8-18 words, focusing on subject, clothing/colors, and style; no preamble)."
                                ),
                            },
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        ],
                    }
                ],
                "max_tokens": 40,
                "temperature": 0.1,
            },
            timeout=8.0,
        )
        if resp.status_code == 200:
            text = resp.json()["choices"][0]["message"]["content"].strip().strip('"').strip(".")
            if text:
                return text
    except Exception:
        pass

    # 2. Lightweight ungated vision captioner on Colab GPU
    if in_colab and os.environ.get("STUDIO_DRY_RUN", "0").strip() != "1":
        try:
            import gc
            import torch
            from transformers import BlipForConditionalGeneration, BlipProcessor

            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if device == "cuda" else torch.float32
            proc = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
            model = BlipForConditionalGeneration.from_pretrained(
                "Salesforce/blip-image-captioning-base", torch_dtype=dtype
            ).to(device)
            im = Image.open(image_path).convert("RGB")
            inputs = proc(images=im, text="a 3d model of", return_tensors="pt").to(device)
            if dtype == torch.float16 and "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].half()
            with torch.no_grad():
                out_ids = model.generate(**inputs, max_new_tokens=28)
            caption = proc.decode(out_ids[0], skip_special_tokens=True).strip()
            del model, proc, inputs
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if caption:
                return caption
        except Exception as exc:
            print(f"[Auto-Prompt] Skipped vision captioning ({exc}); using default prompt.")
    return None


def prepare_input(
    ctx: StudioContext,
    *,
    input_mode: str = "upload",
    local_image_path: str = "",
    image_url: str = "",
    prompt: str = "",
    asset_type: str = "prop_organic",
    auto_prompt: bool = True,
    input_size: int = 1024,
) -> StudioInput:
    """Resolve input image (upload | local_path | url | sample) and preview it."""
    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = ctx.studio_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    if input_mode == "upload" and ctx.in_colab:
        from google.colab import files

        uploaded = files.upload()
        fname = next(iter(uploaded))
        raw_path = run_dir / fname
        raw_path.write_bytes(uploaded[fname])
    elif input_mode == "url":
        if not image_url.strip():
            raise ValueError("Provide image_url when input_mode='url'")
        raw_path = run_dir / "url_input.png"
        urllib.request.urlretrieve(image_url.strip(), raw_path)
    elif input_mode == "local_path" and local_image_path.strip() and Path(local_image_path).is_file():
        src = Path(local_image_path)
        raw_path = run_dir / src.name
        shutil.copy2(src, raw_path)
    else:
        raw_path = run_dir / "sample_crate.png"
        im = Image.new("RGB", (512, 512), (220, 224, 230))
        d = ImageDraw.Draw(im)
        d.rectangle([120, 120, 392, 392], fill=(155, 98, 52), outline=(70, 42, 20), width=8)
        im.save(raw_path)
        if not prompt.strip():
            prompt = "wooden shipping crate with dark wood frame"

    # Optional in-process rembg preview on Colab (on local Windows, worker.py handles rembg in img23d_venv)
    clean_ref = raw_path
    cap_px = max(512, min(2048, int(input_size)))
    if ctx.in_colab and _has_module("rembg"):
        import rembg

        im = ImageOps.exif_transpose(Image.open(raw_path)).convert("RGB")
        im.thumbnail((cap_px, cap_px), Image.Resampling.LANCZOS)
        cutout = rembg.remove(im, session=rembg.new_session("u2net"))
        clean_ref = run_dir / "clean_ref_cutout.png"
        cutout.save(clean_ref)

    resolved_prompt = prompt.strip()
    if not resolved_prompt and auto_prompt:
        auto_cap = _auto_caption_image(clean_ref, in_colab=ctx.in_colab)
        if auto_cap:
            resolved_prompt = auto_cap
            print(f"[Auto-Prompt] Vision caption -> '{resolved_prompt}'")

    preview = ImageOps.contain(Image.open(clean_ref).convert("RGB"), (360, 360), Image.Resampling.LANCZOS)
    _display_safe(preview)
    final_prompt = resolved_prompt or "3D asset reconstructed from reference image"
    print(f"[Input Ready] {raw_path.name} | prompt='{final_prompt}'")
    return StudioInput(
        run_dir=run_dir,
        raw_photo_path=raw_path,
        clean_ref_path=clean_ref,
        prompt=final_prompt,
        asset_type=asset_type,
    )


def _remap_triposr_vit_state_dict(state_dict: dict[str, Any], expected_keys: set[str]) -> dict[str, Any]:
    """Remap transformers-4.x ViT/DINO encoder keys in TripoSR model.ckpt to transformers-5.x keys."""
    if not any(k.startswith("image_tokenizer.model.layers.") for k in expected_keys):
        return state_dict
    remapped: dict[str, Any] = {}
    for k, v in state_dict.items():
        nk = k
        if nk.startswith("image_tokenizer.model.encoder.layer."):
            nk = nk.replace("image_tokenizer.model.encoder.layer.", "image_tokenizer.model.layers.", 1)
            nk = nk.replace(".attention.attention.query.", ".attention.q_proj.")
            nk = nk.replace(".attention.attention.key.", ".attention.k_proj.")
            nk = nk.replace(".attention.attention.value.", ".attention.v_proj.")
            nk = nk.replace(".attention.output.dense.", ".attention.o_proj.")
            nk = nk.replace(".intermediate.dense.", ".mlp.fc1.")
            nk = nk.replace(".output.dense.", ".mlp.fc2.")
        remapped[nk] = v
    return remapped


def _generate_3d_colab_triposr(clean_ref: Path, out_glb: Path) -> Path:
    import numpy as np
    import torch
    import trimesh

    tsr_dir = Path("/content/TripoSR")
    if not tsr_dir.exists():
        _run_cmd(["git", "clone", "--depth", "1", "https://github.com/VAST-AI-Research/TripoSR.git", str(tsr_dir)])
        _run_cmd([sys.executable, "-m", "pip", "install", "-q", "omegaconf", "einops", "PyMCubes"])
    if str(tsr_dir) not in sys.path:
        sys.path.insert(0, str(tsr_dir))

    import mcubes

    shim = types.ModuleType("torchmcubes")

    def _mc(vol: Any, level: float = 0.0) -> tuple[Any, Any]:
        v, f = mcubes.marching_cubes(vol.detach().cpu().numpy(), float(level))
        return torch.from_numpy(v.astype(np.float32)), torch.from_numpy(f.astype(np.int64))

    shim.marching_cubes = _mc  # type: ignore[attr-defined]
    sys.modules["torchmcubes"] = shim

    from tsr.system import TSR
    from tsr.utils import resize_foreground

    fg = resize_foreground(Image.open(clean_ref).convert("RGBA"), 0.85)
    fg_np = np.array(fg).astype(np.float32) / 255.0
    fg_rgb = fg_np[:, :, :3] * fg_np[:, :, 3:4] + (1.0 - fg_np[:, :, 3:4]) * 0.5
    proc_img = Image.fromarray((fg_rgb * 255.0).astype(np.uint8))

    _orig_load = TSR.load_state_dict

    def _compat_load(self: Any, state_dict: dict[str, Any], strict: bool = True, assign: bool = False) -> Any:
        remapped = _remap_triposr_vit_state_dict(state_dict, set(self.state_dict().keys()))
        return _orig_load(self, remapped, strict=strict, assign=assign)

    TSR.load_state_dict = _compat_load  # type: ignore[method-assign]
    try:
        tsr = TSR.from_pretrained("stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt")
    finally:
        TSR.load_state_dict = _orig_load  # type: ignore[method-assign]
    tsr.renderer.set_chunk_size(8192)
    tsr.half().to("cuda")
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        sc = tsr([proc_img], device="cuda")
        mesh = tsr.extract_mesh(sc, has_vertex_color=True, resolution=256)[0]
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(out_glb)
    del tsr, sc
    torch.cuda.empty_cache()
    return out_glb


def _ensure_colab_hunyuan_repo() -> Path:
    """Clone Hunyuan3D-2 and build its Linux texture rasterizer/renderer extensions once on Colab."""
    hy_dir = Path("/content/Hunyuan3D-2")
    if not hy_dir.exists():
        print("[Setup] Cloning Tencent-Hunyuan/Hunyuan3D-2...")
        _run_cmd(["git", "clone", "--depth", "1", "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git", str(hy_dir)])

    hy_deps = [
        ("diffusers", "diffusers"),
        ("einops", "einops"),
        ("omegaconf", "omegaconf"),
        ("pymeshlab", "pymeshlab"),
        ("pygltflib", "pygltflib"),
        ("xatlas", "xatlas"),
        ("cv2", "opencv-python-headless"),
        ("skimage", "scikit-image"),
        ("pybind11", "pybind11"),
        ("ninja", "ninja"),
        ("pytorch_lightning", "pytorch-lightning"),
        ("kornia", "kornia"),
        ("fast_simplification", "fast-simplification"),
        ("spandrel", "spandrel"),
    ]
    missing = [pkg for mod, pkg in hy_deps if not _has_module(mod)]
    if missing:
        print(f"[Setup] Installing Hunyuan3D-2 deps: {', '.join(missing)}...")
        _run_cmd([sys.executable, "-m", "pip", "install", "-q", *missing])

    if str(hy_dir) not in sys.path:
        sys.path.insert(0, str(hy_dir))

    if not _has_module("custom_rasterizer"):
        cr_dir = hy_dir / "hy3dgen" / "texgen" / "custom_rasterizer"
        print("[Setup] Building Hunyuan3D-2 custom_rasterizer (1-time ~45s)...")
        _run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", str(cr_dir)])

    dr_dir = hy_dir / "hy3dgen" / "texgen" / "differentiable_renderer"
    if not list(dr_dir.glob("mesh_processor*.so")):
        print("[Setup] Building Hunyuan3D-2 mesh_processor extension (1-time ~15s)...")
        _run_cmd([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=dr_dir)

    importlib.invalidate_caches()
    return hy_dir


def _remap_dinov2_state_dict(state_dict: dict[str, Any], expected_keys: set[str]) -> dict[str, Any]:
    """Remap transformers-4.x Dinov2Model (attention + SwiGLU) keys to transformers-5.x keys."""
    if not any(".attention.q_proj." in k for k in expected_keys):
        return state_dict

    remapped: dict[str, Any] = {}
    for k, v in state_dict.items():
        if ".mlp.weights_in." in k:
            gate_k = k.replace(".mlp.weights_in.", ".mlp.gate_proj.")
            up_k = k.replace(".mlp.weights_in.", ".mlp.up_proj.")
            if gate_k in expected_keys and up_k in expected_keys:
                half = v.shape[0] // 2
                g, u = v[:half], v[half:]
                remapped[gate_k] = g.contiguous() if hasattr(g, "contiguous") else g
                remapped[up_k] = u.contiguous() if hasattr(u, "contiguous") else u
                continue
        nk = k
        nk = nk.replace(".attention.attention.query.", ".attention.q_proj.")
        nk = nk.replace(".attention.attention.key.", ".attention.k_proj.")
        nk = nk.replace(".attention.attention.value.", ".attention.v_proj.")
        nk = nk.replace(".attention.output.dense.", ".attention.o_proj.")
        nk = nk.replace(".mlp.weights_out.", ".mlp.down_proj.")
        if nk not in expected_keys:
            alt = nk.replace(".intermediate.dense.", ".mlp.fc1.").replace(".output.dense.", ".mlp.fc2.")
            if alt in expected_keys:
                nk = alt
        remapped[nk] = v
    return remapped


@contextmanager
def _patched_hunyuan_paint_loaders(diffusion_pipeline_cls: Any, torch_mod: Any) -> Any:
    """Temporarily inject trust_remote_code=True for custom_pipeline, .bin->.safetensors fallback,
    trimesh 4.5+ simplify_quadric_decimation compat, and clean diffusers_modules/local cache
    so switching between Hunyuan3D-2.0 and Hunyuan3D-2.1 never mixes custom pipeline modules."""
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        stale_local = Path(hf_home) / "modules" / "diffusers_modules" / "local"
        if stale_local.exists():
            shutil.rmtree(stale_local, ignore_errors=True)
    for mod_name in [k for k in sys.modules if k == "diffusers_modules.local" or k.startswith("diffusers_modules.local.")]:
        sys.modules.pop(mod_name, None)
    importlib.invalidate_caches()

    _orig_fp = diffusion_pipeline_cls.from_pretrained.__func__

    @classmethod
    def _trusted_fp(cls: Any, *args: Any, **kwargs: Any) -> Any:
        if "custom_pipeline" in kwargs:
            kwargs.setdefault("trust_remote_code", True)
        return _orig_fp(cls, *args, **kwargs)

    _orig_tload = torch_mod.load

    def _st_load(f: Any, *args: Any, **kwargs: Any) -> Any:
        if (
            isinstance(f, (str, os.PathLike))
            and str(f).endswith("diffusion_pytorch_model.bin")
            and not os.path.exists(f)
        ):
            st = str(f)[:-4] + ".safetensors"
            if os.path.exists(st):
                from safetensors.torch import load_file

                return load_file(st, device="cpu")
        return _orig_tload(f, *args, **kwargs)

    _orig_sqd = None
    _trimesh = None
    try:
        import trimesh as _trimesh_mod

        _trimesh = _trimesh_mod
        _orig_sqd = _trimesh.Trimesh.simplify_quadric_decimation

        def _compat_sqd(self: Any, percent: Any = None, face_count: Any = None, *args: Any, **kwargs: Any) -> Any:
            if percent is not None and face_count is None and float(percent) > 1.0:
                return _orig_sqd(self, percent=None, face_count=int(percent), *args, **kwargs)
            return _orig_sqd(self, percent, face_count, *args, **kwargs)

        _trimesh.Trimesh.simplify_quadric_decimation = _compat_sqd  # type: ignore[method-assign]
    except ImportError:
        pass

    diffusion_pipeline_cls.from_pretrained = _trusted_fp
    torch_mod.load = _st_load
    try:
        yield
    finally:
        diffusion_pipeline_cls.from_pretrained = classmethod(_orig_fp)
        torch_mod.load = _orig_tload
        if _trimesh is not None and _orig_sqd is not None:
            _trimesh.Trimesh.simplify_quadric_decimation = _orig_sqd  # type: ignore[method-assign]


def _generate_3d_colab_hunyuan(
    clean_ref: Path,
    out_glb: Path,
    *,
    full_model: bool,
    poly_budget: int,
    ultra_octree: bool = False,
) -> Path:
    """Run Hunyuan3D-2.0 Full/Ultra or 2mini shape generation + Hunyuan3D-Paint PBR texturing on Colab GPU."""
    import gc
    import torch

    _ensure_colab_hunyuan_repo()
    from diffusers import DiffusionPipeline
    from hy3dgen.shapegen import (
        DegenerateFaceRemover,
        FaceReducer,
        FloaterRemover,
        Hunyuan3DDiTFlowMatchingPipeline,
    )
    from hy3dgen.texgen import Hunyuan3DPaintPipeline

    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / 1e9
        if torch.cuda.is_available()
        else 0.0
    )
    rgba_img = Image.open(clean_ref).convert("RGBA")

    repo_id = "tencent/Hunyuan3D-2" if full_model else "tencent/Hunyuan3D-2mini"
    subfolder = "hunyuan3d-dit-v2-0" if full_model else "hunyuan3d-dit-v2-mini"
    steps = 50 if full_model else 30
    if ultra_octree and vram_gb >= 18.0:
        octree_res = 512
    elif full_model and vram_gb >= 18.0:
        octree_res = 384
    else:
        octree_res = 256
    min_faces = 50000 if ultra_octree else (25000 if full_model else 15000)
    target_faces = max(int(poly_budget), min_faces)

    print(f"  -> ShapeGen: {repo_id}/{subfolder} (steps={steps}, octree={octree_res}, VRAM={vram_gb:.1f} GB)")
    _orig_mod_load = torch.nn.Module.load_state_dict

    def _compat_mod_load(self: Any, state_dict: dict[str, Any], strict: bool = True, assign: bool = False) -> Any:
        if self.__class__.__name__ == "SingleImageEncoder":
            state_dict = _remap_dinov2_state_dict(state_dict, set(self.state_dict().keys()))
        return _orig_mod_load(self, state_dict, strict=strict, assign=assign)

    torch.nn.Module.load_state_dict = _compat_mod_load  # type: ignore[method-assign]
    try:
        shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            repo_id,
            subfolder=subfolder,
            use_safetensors=True,
            variant="fp16",
            dtype=torch.float16,
        )
    finally:
        torch.nn.Module.load_state_dict = _orig_mod_load  # type: ignore[method-assign]
    shape_pipe.to("cuda")
    mesh = shape_pipe(
        image=rgba_img,
        num_inference_steps=steps,
        guidance_scale=5.5,
        octree_resolution=octree_res,
        num_chunks=20000,
        generator=torch.Generator(device="cuda").manual_seed(1234),
    )[0]
    mesh = FloaterRemover()(mesh)
    mesh = DegenerateFaceRemover()(mesh)
    mesh = FaceReducer()(mesh, max_facenum=target_faces)

    del shape_pipe
    gc.collect()
    torch.cuda.empty_cache()

    # Patch diffusers trust_remote_code + safetensors fallback for Hunyuan3D-Paint
    with _patched_hunyuan_paint_loaders(DiffusionPipeline, torch):
        print("  -> TexGen: tencent/Hunyuan3D-2 (hunyuan3d-paint-v2-0, 360deg PBR paint)...")
        paint_pipe = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
        textured = paint_pipe(mesh, image=rgba_img)

    out_glb.parent.mkdir(parents=True, exist_ok=True)
    textured.export(out_glb)
    del paint_pipe, mesh, textured
    gc.collect()
    torch.cuda.empty_cache()
    return out_glb


def _generate_3d_colab_hunyuan21_pbr(
    clean_ref: Path,
    out_glb: Path,
    *,
    poly_budget: int,
    blender_exe: Path,
    paint_resolution: int = 768,
) -> Path:
    """Run Tencent Hunyuan3D-2.1 (3.3B DiT + Full PBR Albedo/Metallic/Roughness) on Colab L4/A100."""
    import gc
    import torch

    hy21_dir = Path("/content/Hunyuan3D-2.1")
    if not hy21_dir.exists():
        print("[Setup] Cloning Tencent-Hunyuan/Hunyuan3D-2.1...")
        _run_cmd(["git", "clone", "--depth", "1", "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git", str(hy21_dir)])

    hy_deps = [
        ("diffusers", "diffusers"),
        ("einops", "einops"),
        ("omegaconf", "omegaconf"),
        ("pymeshlab", "pymeshlab"),
        ("pygltflib", "pygltflib"),
        ("xatlas", "xatlas"),
        ("cv2", "opencv-python-headless"),
        ("skimage", "scikit-image"),
        ("pybind11", "pybind11"),
        ("ninja", "ninja"),
        ("pytorch_lightning", "pytorch-lightning"),
        ("kornia", "kornia"),
        ("fast_simplification", "fast-simplification"),
        ("spandrel", "spandrel"),
    ]
    missing = [pkg for mod, pkg in hy_deps if not _has_module(mod)]
    if missing:
        print(f"[Setup] Installing Hunyuan3D-2.1 deps: {', '.join(missing)}...")
        _run_cmd([sys.executable, "-m", "pip", "install", "-q", *missing])

    # basicsr fails to build from source on Python 3.13; use spandrel neural RealESRGAN (with Lanczos fallback)
    if not _has_module("realesrgan"):
        print("[Setup] Installing Python-3.13 RealESRGAN shim (spandrel neural 4x upscaler + Lanczos fallback).")
        import numpy as _np

        _rrdb_mod = types.ModuleType("basicsr.archs.rrdbnet_arch")

        class _DummyRRDBNet:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

        _rrdb_mod.RRDBNet = _DummyRRDBNet  # type: ignore[attr-defined]
        sys.modules.setdefault("basicsr", types.ModuleType("basicsr"))
        sys.modules.setdefault("basicsr.archs", types.ModuleType("basicsr.archs"))
        sys.modules["basicsr.archs.rrdbnet_arch"] = _rrdb_mod

        _re_mod = types.ModuleType("realesrgan")

        class _SpandrelESRGANer:
            def __init__(self, scale: int = 4, model_path: str = "", *args: Any, **kwargs: Any) -> None:
                self.scale = int(scale)
                self._net = None
                self._device = "cuda" if torch.cuda.is_available() else "cpu"
                if model_path and Path(model_path).is_file() and _has_module("spandrel"):
                    try:
                        import spandrel

                        desc = spandrel.ModelLoader(device=self._device).load_from_file(model_path)
                        net = desc.model.eval()
                        if self._device == "cuda":
                            net = net.half()
                        self._net = net
                    except Exception as exc:
                        print(f"[RealESRGAN] spandrel load skipped ({exc}); using Lanczos.")

            def enhance(self, img: Any, outscale: int | None = None) -> tuple[Any, None]:
                s = int(outscale or self.scale)
                if self._net is not None:
                    try:
                        # RealESRGANer receives BGR uint8 (OpenCV) -> convert to RGB float [0,1]
                        rgb = img[:, :, ::-1].copy() if img.ndim == 3 and img.shape[2] == 3 else img
                        ten = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div(255.0)
                        ten = ten.to(self._device, dtype=torch.float16 if self._device == "cuda" else torch.float32)
                        with torch.no_grad():
                            out = self._net(ten).clamp(0.0, 1.0).float().cpu()
                        out_rgb = (out.squeeze(0).permute(1, 2, 0).numpy() * 255.0).round().astype(_np.uint8)
                        out_bgr = out_rgb[:, :, ::-1].copy()
                        if s != self.scale:
                            pil = Image.fromarray(out_bgr)
                            out_bgr = _np.array(
                                pil.resize((img.shape[1] * s, img.shape[0] * s), Image.Resampling.LANCZOS)
                            )
                        return out_bgr, None
                    except Exception:
                        pass
                pil = Image.fromarray(img)
                up = pil.resize((pil.width * s, pil.height * s), Image.Resampling.LANCZOS)
                return _np.array(up), None

        _re_mod.RealESRGANer = _SpandrelESRGANer  # type: ignore[attr-defined]
        sys.modules["realesrgan"] = _re_mod

    cr_dir = hy21_dir / "hy3dpaint" / "custom_rasterizer"
    if not _has_module("custom_rasterizer") and cr_dir.is_dir():
        print("[Setup] Building Hunyuan3D-2.1 custom_rasterizer (1-time ~45s)...")
        _run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", str(cr_dir)])

    dr_dir = hy21_dir / "hy3dpaint" / "DifferentiableRenderer"
    if dr_dir.is_dir() and not list(dr_dir.glob("mesh_inpaint_processor*.so")):
        cpp_src = dr_dir / "mesh_inpaint_processor.cpp"
        if cpp_src.is_file():
            import sysconfig

            ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
            inc_proc = subprocess.run(
                [sys.executable, "-m", "pybind11", "--includes"],
                capture_output=True,
                text=True,
                check=False,
            )
            inc_flags = inc_proc.stdout.split()
            out_so = dr_dir / f"mesh_inpaint_processor{ext_suffix}"
            print(f"[Setup] Compiling {out_so.name} for Python {sys.version_info.major}.{sys.version_info.minor}...")
            _run_cmd(
                ["c++", "-O3", "-shared", "-std=c++11", "-fPIC", *inc_flags, str(cpp_src), "-o", str(out_so)],
                cwd=dr_dir,
                check=False,
            )

    ckpt_dir = hy21_dir / "hy3dpaint" / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    esrgan_pth = ckpt_dir / "RealESRGAN_x4plus.pth"
    if not esrgan_pth.is_file():
        print("[Setup] Downloading RealESRGAN_x4plus.pth for Hunyuan3D-2.1 PBR upscaling...")
        urllib.request.urlretrieve(
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
            esrgan_pth,
        )

    for sub in (hy21_dir / "hy3dshape", hy21_dir / "hy3dpaint", dr_dir, hy21_dir):
        if str(sub) not in sys.path:
            sys.path.insert(0, str(sub))
    importlib.invalidate_caches()

    # PyPI `bpy` has no Python 3.13 wheel, but `mesh_utils.py` only uses `bpy` inside `convert_obj_to_glb`.
    # Provide a dummy `bpy` so the real `mesh_utils.py` (`load_mesh`, `save_mesh`, etc.) imports natively,
    # then replace only `convert_obj_to_glb` with our installed headless Blender 4.3.2 binary.
    if not _has_module("bpy"):
        sys.modules["bpy"] = types.ModuleType("bpy")

    # Drop any old stub so the real DifferentiableRenderer.mesh_utils loads
    _existing_mu = sys.modules.get("DifferentiableRenderer.mesh_utils")
    if _existing_mu is not None and not hasattr(_existing_mu, "load_mesh"):
        sys.modules.pop("DifferentiableRenderer.mesh_utils", None)
        sys.modules.pop("DifferentiableRenderer.MeshRender", None)
        sys.modules.pop("textureGenPipeline", None)

    import DifferentiableRenderer.mesh_utils as _hy21_mesh_utils

    def _convert_obj_to_glb(obj_path: str, glb_path: str, *args: Any, **kwargs: Any) -> str:
        conv_py = Path(glb_path).parent / "_hy21_obj2glb.py"
        conv_py.write_text(
            f"""
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.obj_import(filepath=r"{obj_path}")
bpy.ops.export_scene.gltf(filepath=r"{glb_path}", export_format="GLB", export_image_format="AUTO")
""",
            encoding="utf-8",
        )
        _run_cmd([str(blender_exe), "--background", "--factory-startup", "--python", str(conv_py)])
        return str(glb_path)

    _hy21_mesh_utils.convert_obj_to_glb = _convert_obj_to_glb  # type: ignore[attr-defined]

    # Ensure MeshRender has meshVerticeInpaint even if C++ extension could not be imported
    import DifferentiableRenderer.MeshRender as _hy21_mesh_render

    if not hasattr(_hy21_mesh_render, "meshVerticeInpaint"):
        try:
            from DifferentiableRenderer.mesh_inpaint_processor import meshVerticeInpaint as _mvi

            _hy21_mesh_render.meshVerticeInpaint = _mvi  # type: ignore[attr-defined]
        except Exception:
            _hy21_mesh_render.meshVerticeInpaint = lambda tex, mask, *a, **kw: (tex, mask)  # type: ignore[attr-defined]

    try:
        from torchvision_fix import apply_fix

        apply_fix()
    except Exception:
        pass

    from diffusers import DiffusionPipeline
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
    from textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline

    rgba_img = Image.open(clean_ref).convert("RGBA")
    untextured_glb = out_glb.parent / "_hy21_untextured.glb"

    if untextured_glb.is_file():
        print(f"  -> Reusing cached untextured shape mesh: {untextured_glb.name}")
    else:
        _orig_mod_load = torch.nn.Module.load_state_dict

        def _compat_mod_load(self: Any, state_dict: dict[str, Any], strict: bool = True, assign: bool = False) -> Any:
            if self.__class__.__name__ == "SingleImageEncoder":
                state_dict = _remap_dinov2_state_dict(state_dict, set(self.state_dict().keys()))
            return _orig_mod_load(self, state_dict, strict=strict, assign=assign)

        torch.nn.Module.load_state_dict = _compat_mod_load  # type: ignore[method-assign]
        try:
            print("  -> ShapeGen (Hunyuan3D-2.1 3.3B DiT)...")
            shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2.1")
        finally:
            torch.nn.Module.load_state_dict = _orig_mod_load  # type: ignore[method-assign]

        mesh = shape_pipe(image=rgba_img)[0]
        mesh.export(untextured_glb)
        del shape_pipe, mesh
        gc.collect()
        torch.cuda.empty_cache()

    paint_res = 768 if int(paint_resolution) >= 768 else 512
    print(f"  -> PBR TexGen (Hunyuan3D-2.1 Albedo + Metallic + Roughness, res={paint_res}px)...")
    if hasattr(sys, "last_traceback"):
        sys.last_traceback = None
    gc.collect()
    torch.cuda.empty_cache()

    prev_cwd = os.getcwd()
    os.chdir(hy21_dir)
    paint_pipe = None
    try:
        with _patched_hunyuan_paint_loaders(DiffusionPipeline, torch):
            conf = Hunyuan3DPaintConfig(6, paint_res)
            conf.realesrgan_ckpt_path = str(esrgan_pth)
            conf.multiview_cfg_path = str(hy21_dir / "hy3dpaint" / "cfgs" / "hunyuan-paint-pbr.yaml")
            conf.custom_pipeline = str(hy21_dir / "hy3dpaint" / "hunyuanpaintpbr")
            paint_pipe = Hunyuan3DPaintPipeline(conf)
            out_glb.parent.mkdir(parents=True, exist_ok=True)
            paint_pipe(
                mesh_path=str(untextured_glb),
                image_path=str(clean_ref),
                output_mesh_path=str(out_glb),
            )
    finally:
        os.chdir(prev_cwd)
        if paint_pipe is not None:
            del paint_pipe
        gc.collect()
        torch.cuda.empty_cache()
    return out_glb


def _generate_3d_colab_trellis(clean_ref: Path, out_glb: Path, *, poly_budget: int) -> Path:
    """Run Microsoft TRELLIS (microsoft/TRELLIS-image-large) SLAT + PBR GLB baking on Colab L4/A100."""
    import gc
    import torch

    os.environ.setdefault("SPCONV_ALGO", "native")
    os.environ.setdefault("ATTN_BACKEND", "sdpa")
    tr_dir = Path("/content/TRELLIS")
    if not tr_dir.exists():
        print("[Setup] Cloning microsoft/TRELLIS...")
        _run_cmd(["git", "clone", "--recurse-submodules", "--depth", "1", "https://github.com/microsoft/TRELLIS.git", str(tr_dir)])
        _run_cmd(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "easydict",
                "imageio",
                "imageio-ffmpeg",
                "plyfile",
                "utils3d",
                "xatlas",
                "pyvista",
                "pymeshfix",
                "igraph",
                "spconv-cu120",
            ],
            check=False,
        )
    if str(tr_dir) not in sys.path:
        sys.path.insert(0, str(tr_dir))
    importlib.invalidate_caches()

    from trellis.pipelines import TrellisImageTo3DPipeline
    from trellis.utils import postprocessing_utils

    print("  -> Running microsoft/TRELLIS-image-large...")
    pipe = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
    pipe.cuda()
    img = Image.open(clean_ref).convert("RGBA")
    outputs = pipe.run(img, seed=1)
    simplify = 0.90 if poly_budget >= 40000 else 0.95
    glb = postprocessing_utils.to_glb(
        outputs["gaussian"][0],
        outputs["mesh"][0],
        simplify=simplify,
        texture_size=1024,
        fill_holes=True,
    )
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    glb.export(str(out_glb))
    del pipe, outputs, glb
    gc.collect()
    torch.cuda.empty_cache()
    return out_glb


def _render_views_blender(blender_exe: Path, in_glb: Path, out_glb: Path, views_dir: Path, yaw_deg: float = 0.0) -> dict[str, Path]:
    views_dir.mkdir(parents=True, exist_ok=True)
    script = views_dir / "_render_studio.py"
    script.write_text(
        f"""
import math
from pathlib import Path
import bpy
from mathutils import Euler, Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 12
scene.cycles.use_denoising = True
scene.render.resolution_x = 384
scene.render.resolution_y = 384
scene.render.image_settings.file_format = "PNG"
scene.view_settings.view_transform = "AgX"

world = bpy.data.worlds.new("Studio")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.14, 0.15, 0.17, 1.0)

for name, loc, energy in [("Key",(2.2,-2.4,2.6),140),("Fill",(-2.4,-1.6,1.8),75),("Rim",(0.2,2.6,2.2),95)]:
    ld = bpy.data.lights.new(name, type="AREA"); ld.energy = energy; ld.size = 2.0
    lo = bpy.data.objects.new(name, ld); scene.collection.objects.link(lo)
    lo.location = Vector(loc); lo.rotation_euler = (Vector((0,0,0.5))-lo.location).to_track_quat("-Z","Y").to_euler()

bpy.ops.import_scene.gltf(filepath=r"{in_glb}")
meshes = [o for o in scene.objects if o.type == "MESH" and len(o.data.polygons) > 0]
bpy.ops.object.select_all(action="DESELECT")
for o in meshes: o.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
if len(meshes) > 1: bpy.ops.object.join()
obj = bpy.context.view_layer.objects.active
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
if abs({yaw_deg}) > 1e-3:
    obj.rotation_euler = Euler((0.0, 0.0, math.radians({yaw_deg})), "XYZ")
    bpy.ops.object.transform_apply(rotation=True)

coords = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
mn = Vector((min(c.x for c in coords), min(c.y for c in coords), min(c.z for c in coords)))
mx = Vector((max(c.x for c in coords), max(c.y for c in coords), max(c.z for c in coords)))
sc = 1.0 / max((mx-mn).x, (mx-mn).y, (mx-mn).z, 1e-4)
obj.scale = (sc, sc, sc); bpy.ops.object.transform_apply(scale=True)
coords = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
mn = Vector((min(c.x for c in coords), min(c.y for c in coords), min(c.z for c in coords)))
mx = Vector((max(c.x for c in coords), max(c.y for c in coords), max(c.z for c in coords)))
obj.location = Vector((-(mn.x+mx.x)/2, -(mn.y+mx.y)/2, -mn.z))
bpy.ops.object.transform_apply(location=True)

me = obj.data
if getattr(me, "color_attributes", None) and len(me.color_attributes) > 0 and not me.materials:
    mat = bpy.data.materials.new("VCol"); mat.use_nodes = True
    nt = mat.node_tree; bsdf = nt.nodes["Principled BSDF"]
    vc = nt.nodes.new("ShaderNodeVertexColor"); vc.layer_name = me.color_attributes[0].name
    nt.links.new(vc.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.78
    me.materials.append(mat)

Path(r"{out_glb}").parent.mkdir(parents=True, exist_ok=True)
bpy.ops.export_scene.gltf(filepath=r"{out_glb}", export_format="GLB", use_selection=True, export_apply=True)

cam_d = bpy.data.cameras.new("Cam"); cam = bpy.data.objects.new("Cam", cam_d)
scene.collection.objects.link(cam); scene.camera = cam
target = Vector((0, 0, 0.5))
views = {{
    "hero_3q":(1.45,-1.65,1.15), "front":(0.0,-2.0,0.5), "back":(0.0,2.0,0.5),
    "left":(-2.0,0.0,0.5), "right":(2.0,0.0,0.5), "top":(0.0,-0.01,2.4),
    "macro_detail":(0.55,-0.85,0.72),
}}
out_dir = Path(r"{views_dir}")
for vname, loc in views.items():
    cam.location = Vector(loc)
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(out_dir / f"{{vname}}.png")
    bpy.ops.render.render(write_still=True)

# Crisp wireframe view
wf = bpy.data.materials.new("Wireframe"); wf.use_nodes = True
nt = wf.node_tree; nt.nodes.clear()
out_n = nt.nodes.new("ShaderNodeOutputMaterial")
mix = nt.nodes.new("ShaderNodeMixShader")
wn = nt.nodes.new("ShaderNodeWireframe"); wn.inputs["Size"].default_value = 0.004
d_bg = nt.nodes.new("ShaderNodeBsdfDiffuse"); d_bg.inputs["Color"].default_value = (0.78,0.80,0.84,1.0)
d_ln = nt.nodes.new("ShaderNodeBsdfDiffuse"); d_ln.inputs["Color"].default_value = (0.05,0.06,0.09,1.0)
nt.links.new(wn.outputs["Fac"], mix.inputs["Fac"])
nt.links.new(d_bg.outputs["BSDF"], mix.inputs[1]); nt.links.new(d_ln.outputs["BSDF"], mix.inputs[2])
nt.links.new(mix.outputs["Shader"], out_n.inputs["Surface"])
me.materials.clear(); me.materials.append(wf)
cam.location = Vector((1.45,-1.65,1.15))
cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
scene.render.filepath = str(out_dir / "wireframe.png")
bpy.ops.render.render(write_still=True)
""",
        encoding="utf-8",
    )
    _run_cmd([str(blender_exe), "--background", "--factory-startup", "--python", str(script)])
    return {p.stem: p for p in sorted(views_dir.glob("*.png"))}


def run_studio(ctx: StudioContext, inp: StudioInput) -> StudioResult:
    """1-click end-to-end 3D generation + Stage-5 Adversarial Review loop + visual dashboard."""
    t0 = time.perf_counter()
    gen_dir = inp.run_dir / "gen"
    gen_dir.mkdir(parents=True, exist_ok=True)
    raw_glb = gen_dir / "generated_raw.glb"
    clean_ref = inp.clean_ref_path

    # 1. Generate 3D mesh
    if not ctx.in_colab and ctx.harness_config.img23d_python.is_file():
        from harness.img23d.runner import Img23dRunner

        backend = "triposr" if "triposr" in ctx.cfg["generator_3d"] else "hunyuan2mini_paint"
        print(f"[1/3] Generating 3D mesh via local Img23dRunner (backend={backend}, isolated 2-step)...")
        runner = Img23dRunner(ctx.harness_config)
        res = _run_async(
            runner.generate(
                inp.raw_photo_path,
                gen_dir,
                backend=backend,
                remove_bg=True,
                bare_first=False,
                delight=False,
            )
        )
        shutil.copy2(res.mesh_path, raw_glb)
        if getattr(res, "clean_ref_path", None) and Path(res.clean_ref_path).is_file():
            clean_ref = Path(res.clean_ref_path)
    else:
        gen_choice = ctx.cfg["generator_3d"]
        if "triposr" in gen_choice:
            print("[1/3] Generating 3D mesh on Colab GPU (TripoSR)...")
            _generate_3d_colab_triposr(clean_ref, raw_glb)
        elif "hunyuan2_1" in gen_choice:
            print("[1/3] Generating 3D mesh on Colab GPU (Hunyuan3D-2.1 Full PBR)...")
            _generate_3d_colab_hunyuan21_pbr(
                clean_ref,
                raw_glb,
                poly_budget=ctx.cfg["poly_budget"],
                blender_exe=ctx.blender_exe,
                paint_resolution=ctx.cfg.get("paint_resolution", 768),
            )
        elif "trellis" in gen_choice:
            print("[1/3] Generating 3D mesh on Colab GPU (Microsoft TRELLIS PBR)...")
            _generate_3d_colab_trellis(clean_ref, raw_glb, poly_budget=ctx.cfg["poly_budget"])
        else:
            use_ultra = "ultra" in gen_choice
            use_full = use_ultra or ("hunyuan2_full" in gen_choice)
            label = (
                "Hunyuan3D-2.0 Ultra (Octree 512 + Paint)"
                if use_ultra
                else ("Hunyuan3D-2.0 Full + Paint" if use_full else "Hunyuan3D-2mini + Paint")
            )
            print(f"[1/3] Generating 3D mesh on Colab GPU ({label})...")
            _generate_3d_colab_hunyuan(
                clean_ref,
                raw_glb,
                full_model=use_full,
                poly_budget=ctx.cfg["poly_budget"],
                ultra_octree=use_ultra,
            )

    # 2. Render & Stage-5 Adversarial Review Loop (max 3)
    spec = AssetSpec(
        name=inp.run_dir.name,
        asset_type=inp.asset_type,  # type: ignore[arg-type]
        prompt=inp.prompt,
        pipeline_route="img23d",
        target_engine=ctx.cfg["target_engine"],
        poly_budget_tris=ctx.cfg["poly_budget"],
    )
    reviewer = VlmReviewer()
    best: tuple[int, Path, Path, Any, str] | None = None
    yaw_deg = 0.0

    for loop_i in range(1, ctx.cfg["max_adversarial_loops"] + 1):
        print(f"[2/3] Loop {loop_i}/{ctx.cfg['max_adversarial_loops']}: Blender 8-view render + Stage-5 review (yaw={yaw_deg:.0f}deg)...")
        iter_glb = inp.run_dir / f"iter_{loop_i}.glb"
        views = _render_views_blender(ctx.blender_exe, raw_glb, iter_glb, inp.run_dir / f"iter_{loop_i}_views", yaw_deg=yaw_deg)
        sheet = stitch_contact_sheet(views, inp.run_dir / f"iter_{loop_i}_sheet.png")

        async def _audit() -> tuple[Any, str]:
            return await reviewer.critique_renders_d1_omni(
                spec,
                sheet,
                d1_omni_python=ctx.d1_omni_python,
                weights_dir=ctx.weights_dir,
                view_paths=views,
                ref_image_path=clean_ref if ctx.cfg["strict_ref_gate"] else None,
            )

        critique, decision = _run_async(_audit())
        print(f"  -> decision={decision.upper()} | passed={critique.passed} | score={critique.overall_score}/100 | defects={len(critique.defects)}")
        if best is None or critique.overall_score > best[0]:
            best = (critique.overall_score, iter_glb, sheet, critique, decision)
        if critique.passed:
            break
        if any(d.category == "orientation" for d in critique.defects) and yaw_deg == 0.0:
            yaw_deg = 180.0
        else:
            break

    assert best is not None
    score, best_glb, best_sheet, critique, decision = best
    final_glb = inp.run_dir / "final_asset.glb"
    final_sheet = inp.run_dir / "final_contact_sheet.png"
    audit_json = inp.run_dir / "audit_report.json"
    shutil.copy2(best_glb, final_glb)
    shutil.copy2(best_sheet, final_sheet)
    audit_json.write_text(
        json.dumps(
            {
                "passed": critique.passed,
                "decision": decision,
                "score": score,
                "elapsed_s": round(time.perf_counter() - t0, 1),
                "summary": critique.summary,
                "defects": [d.model_dump() for d in critique.defects],
                "final_glb": str(final_glb),
                "final_sheet": str(final_sheet),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 3. Presentable Visual Dashboard
    if critique.passed:
        badge_color, badge_text = "#1b8a4b", "PASS"
    elif decision == "abstain" and not critique.defects:
        badge_color, badge_text = "#d48806", "REVIEW (0 DEFECTS)"
    else:
        badge_color, badge_text = "#c0392b", "DEGRADED"
    _display_html(
        f"<div style='padding:10px;border-left:5px solid {badge_color};background:#181a1f;color:#eee;'>"
        f"<b>Status:</b> <span style='color:{badge_color}'>{badge_text}</span> | "
        f"<b>Score:</b> {score}/100 | <b>Decision:</b> {decision} | "
        f"<b>Time:</b> {time.perf_counter()-t0:.1f}s<br><small>{critique.summary}</small></div>"
    )
    _display_safe(Image.open(final_sheet))

    print(f"[3/3] Done! GLB -> {final_glb} | Sheet -> {final_sheet}")
    if ctx.in_colab:
        print("Tip: Run Cell 4 (Download Results) only when you want to download the .glb / contact sheet.")

    return StudioResult(
        run_dir=inp.run_dir,
        final_glb=final_glb,
        final_sheet=final_sheet,
        audit_json=audit_json,
        passed=critique.passed,
        decision=decision,
        score=score,
        summary=critique.summary,
        defects=[d.model_dump() for d in critique.defects],
    )


def dry_run_preflight(ctx: StudioContext | None = None) -> dict[str, Any]:
    """Run an end-to-end idempotent dry-run preflight across presets, shims, and async/input paths.

    Designed to catch Colab/Jupyter session bugs (e.g. re-running after shim injection,
    missing module specs, running event loops, or bad preset wiring) before burning GPU time.
    """
    checks: dict[str, Any] = {}
    test_ctx = ctx or setup_studio(preset="Fast Smoke (TripoSR + Somi Jev)", dry_run=True)

    # 1. Verify all presets resolve cleanly
    for pname in PRESETS:
        c = setup_studio(preset=pname, dry_run=True)
        assert c.cfg["generator_3d"] and c.cfg["adversarial_reviewer"]
    checks["presets_ok"] = len(PRESETS)

    # 2. Verify _has_module is idempotent even when a shim with __spec__=None is in sys.modules
    dummy_name = "_studio_preflight_dummy_shim"
    sys.modules[dummy_name] = types.ModuleType(dummy_name)
    try:
        assert _has_module(dummy_name) is True
        assert _has_module(dummy_name) is True  # second call must not raise ValueError
    finally:
        sys.modules.pop(dummy_name, None)
    checks["shim_idempotency_ok"] = True

    # 3. Verify _run_async works inside an already-running event loop (Jupyter/Colab)
    async def _inner() -> int:
        await asyncio.sleep(0)
        return 42

    async def _outer() -> int:
        return _run_async(_inner())

    assert asyncio.run(_outer()) == 42
    checks["async_in_loop_ok"] = True

    # 4. Verify environment binaries / weights
    checks["blender_found"] = test_ctx.blender_exe.is_file()
    checks["d1_omni_weights_found"] = (test_ctx.weights_dir / "somi_d1_omni_v2_lora_and_head.pt").is_file()
    checks["in_colab"] = test_ctx.in_colab
    return checks


def download_results(
    ctx: StudioContext,
    result: StudioResult,
    *,
    include_sheet: bool = True,
    include_audit: bool = False,
) -> None:
    """Explicit opt-in download (Cell 4) so Colab does not trigger unwanted browser downloads."""
    targets = [result.final_glb]
    if include_sheet:
        targets.append(result.final_sheet)
    if include_audit:
        targets.append(result.audit_json)

    if ctx.in_colab:
        from google.colab import files

        for p in targets:
            if p.is_file():
                files.download(str(p))
    else:
        for p in targets:
            print(f"[Artifact] {p}")
