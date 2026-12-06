"""Unit tests for the local Image-to-3D subprocess adapter and worker CLI."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from harness.config import HarnessConfig, StylizerConfig
from harness.img23d import (
    ImageStylizer,
    Img23dError,
    Img23dResult,
    Img23dRunner,
    PIXAR_APOSE_PROMPT_TEMPLATE,
    StylizerError,
    parse_img23d_result,
)
from harness.schemas import Img23dRequest, StylizerRequest

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKER_PATH = REPO_ROOT / "python" / "img23d_worker" / "worker.py"


def _load_worker_module() -> Any:
    spec = importlib.util.spec_from_file_location("img23d_worker_test", WORKER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_command_defaults_and_flags(tmp_path: Path) -> None:
    cfg = HarnessConfig(
        img23d_python=Path(sys.executable),
        img23d_repo_root=tmp_path / "byte-dev-img2-3d",
    )
    runner = Img23dRunner(cfg, worker_script=WORKER_PATH)
    img = tmp_path / "input.png"
    out_dir = tmp_path / "out"

    cmd = runner.build_command(img, out_dir)
    assert cmd == [
        sys.executable,
        str(WORKER_PATH),
        "--image",
        str(img),
        "--out-dir",
        str(out_dir),
        "--backend",
        "hunyuan2mini_paint",
        "--remove-bg",
        "--no-delight",
        "--bare-first",
        "--stylize-input",
        "none",
        "--octree-res",
        "256",
        "--seed",
        "42",
        "--repo-root",
        str(cfg.img23d_repo_root),
    ]

    cmd_custom = runner.build_command(
        img,
        out_dir,
        backend="triposr",
        remove_bg=False,
        delight=True,
        bare_first=False,
        stylize_input="clean_studio",
        octree_res=384,
        seed=1234,
    )
    assert "--backend" in cmd_custom
    assert cmd_custom[cmd_custom.index("--backend") + 1] == "triposr"
    assert "--no-remove-bg" in cmd_custom
    assert "--delight" in cmd_custom
    assert "--no-bare-first" in cmd_custom
    assert cmd_custom[cmd_custom.index("--stylize-input") + 1] == "clean_studio"
    assert cmd_custom[cmd_custom.index("--octree-res") + 1] == "384"
    assert cmd_custom[cmd_custom.index("--seed") + 1] == "1234"


def test_build_command_validates_backend_and_octree(tmp_path: Path) -> None:
    cfg = HarnessConfig(img23d_python=Path(sys.executable), img23d_repo_root=tmp_path)
    runner = Img23dRunner(cfg, worker_script=WORKER_PATH)

    with pytest.raises(ValueError, match="Unsupported backend"):
        runner.build_command(tmp_path / "a.png", tmp_path / "out", backend="invalid")

    with pytest.raises(ValueError, match="Unsupported octree_res"):
        runner.build_command(tmp_path / "a.png", tmp_path / "out", octree_res=512)

    with pytest.raises(ValueError, match="Unsupported stylize_input"):
        runner.build_command(tmp_path / "a.png", tmp_path / "out", stylize_input="pixar_local")


def test_parse_img23d_result_extracts_final_line(tmp_path: Path) -> None:
    mesh = tmp_path / "model.glb"
    tex = tmp_path / "albedo.png"
    cutout = tmp_path / "cutout.png"
    noisy_stdout = "\n".join(
        [
            "[mmgp] offloading layers...",
            "Fetching 12 files: 100%",
            "IMG23D_RESULT "
            + json.dumps(
                {
                    "schema_version": "1.0",
                    "mesh_path": str(mesh),
                    "texture_paths": [str(tex)],
                    "cutout_path": str(cutout),
                    "backend": "hunyuan2mini_paint",
                    "elapsed_s": 12.34,
                    "peak_vram_mb": 3456.7,
                    "warnings": ["sample warning"],
                }
            ),
        ]
    )

    res = parse_img23d_result(noisy_stdout)
    assert isinstance(res, Img23dResult)
    assert res.schema_version == "1.0"
    assert res.mesh_path == mesh
    assert res.texture_paths == [tex]
    assert res.cutout_path == cutout
    assert res.backend == "hunyuan2mini_paint"
    assert res.elapsed_s == 12.34
    assert res.peak_vram_mb == 3456.7
    assert res.warnings == ["sample warning"]

    with pytest.raises(Img23dError, match="without emitting"):
        parse_img23d_result("normal log line\nanother line\n")

    with pytest.raises(Img23dError, match="Invalid IMG23D_RESULT JSON"):
        parse_img23d_result("IMG23D_RESULT {not-json}")


def test_env_isolation_forces_caches_off_c_drive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HOME", r"C:\Users\someone\.cache\huggingface")
    monkeypatch.setenv("TORCH_HOME", r"C:\Users\someone\.cache\torch")
    monkeypatch.setenv("U2NET_HOME", r"C:\Users\someone\.u2net")
    monkeypatch.setenv("TMP", r"C:\Windows\Temp")
    monkeypatch.setenv("TEMP", r"C:\Windows\Temp")

    default_cfg = HarnessConfig()
    default_env = Img23dRunner(default_cfg, worker_script=WORKER_PATH).build_env()
    assert default_env["HF_HOME"] == r"F:\byte-dev-img2-3d\.cache\huggingface"
    assert default_env["HY3DGEN_MODELS"] == r"F:\byte-dev-img2-3d\.cache\hy3dgen"
    assert default_env["TORCH_HOME"] == r"F:\byte-dev-img2-3d\.cache\torch"
    assert default_env["U2NET_HOME"] == r"F:\byte-dev-img2-3d\.cache\u2net"
    assert default_env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    for key in ("HF_HOME", "HY3DGEN_MODELS", "TORCH_HOME", "U2NET_HOME", "TMP", "TEMP"):
        assert not default_env[key].upper().startswith("C:\\"), f"{key} leaked to C:\\"

    repo_root = tmp_path / "byte-dev-img2-3d"
    cfg = HarnessConfig(img23d_python=Path(sys.executable), img23d_repo_root=repo_root)
    env = Img23dRunner(cfg, worker_script=WORKER_PATH).build_env()
    expected_cache = repo_root / ".cache"
    assert env["HF_HOME"] == str(expected_cache / "huggingface")
    assert env["HY3DGEN_MODELS"] == str(expected_cache / "hy3dgen")
    assert env["TORCH_HOME"] == str(expected_cache / "torch")
    assert env["U2NET_HOME"] == str(expected_cache / "u2net")
    if os.name == "nt" and Path("F:/").exists():
        assert env["TMP"] == r"F:\tmp"
        assert env["TEMP"] == r"F:\tmp"


def test_worker_parse_args_and_configure_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _load_worker_module()
    args = worker.parse_args(
        [
            "--image",
            str(tmp_path / "photo.png"),
            "--out-dir",
            str(tmp_path / "out"),
            "--backend",
            "hunyuan2mini",
            "--no-remove-bg",
            "--delight",
            "--no-bare-first",
            "--stylize-input",
            "clean_studio",
            "--octree-res",
            "384",
            "--seed",
            "77",
            "--repo-root",
            str(tmp_path / "repo"),
        ]
    )
    assert args.backend == "hunyuan2mini"
    assert args.remove_bg is False
    assert args.delight is True
    assert args.bare_first is False
    assert args.stylize_input == "clean_studio"
    assert args.octree_res == 384
    assert args.seed == 77

    # Isolate os.environ mutations for the test process
    for key in (
        "HF_HOME",
        "HF_MODULES_CACHE",
        "HY3DGEN_MODELS",
        "TORCH_HOME",
        "U2NET_HOME",
        "PIP_CACHE_DIR",
        "UV_CACHE_DIR",
        "TMP",
        "TEMP",
        "PYTORCH_CUDA_ALLOC_CONF",
    ):
        monkeypatch.delenv(key, raising=False)

    resolved = worker.configure_environment(tmp_path / "repo")
    assert resolved == (tmp_path / "repo").resolve()
    assert os.environ["HF_HOME"] == str(resolved / ".cache" / "huggingface")
    assert os.environ["HY3DGEN_MODELS"] == str(resolved / ".cache" / "hy3dgen")
    assert os.environ["TORCH_HOME"] == str(resolved / ".cache" / "torch")
    assert os.environ["U2NET_HOME"] == str(resolved / ".cache" / "u2net")
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"


@pytest.mark.asyncio
async def test_runner_executes_dummy_worker_and_closes_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dummy_worker = tmp_path / "dummy_worker.py"
    dummy_worker.write_text(
        "\n".join(
            [
                "import argparse, json, os, sys",
                "from pathlib import Path",
                "p = argparse.ArgumentParser()",
                "p.add_argument('--image', type=Path, required=True)",
                "p.add_argument('--out-dir', type=Path, required=True)",
                "p.add_argument('--backend', required=True)",
                "p.add_argument('--remove-bg', action=argparse.BooleanOptionalAction, default=True)",
                "p.add_argument('--delight', action=argparse.BooleanOptionalAction, default=False)",
                "p.add_argument('--bare-first', action=argparse.BooleanOptionalAction, default=True)",
                "p.add_argument('--stylize-input', default='none')",
                "p.add_argument('--octree-res', type=int, default=256)",
                "p.add_argument('--seed', type=int, default=42)",
                "p.add_argument('--repo-root', type=Path, required=True)",
                "args = p.parse_args()",
                "assert os.environ['PYTORCH_CUDA_ALLOC_CONF'] == 'expandable_segments:True'",
                "assert os.environ['HF_HOME'].startswith(str(args.repo_root))",
                "mesh = args.out_dir / 'dummy.glb'",
                "mesh.write_bytes(b'glTF')",
                "payload = {",
                "  'schema_version': '1.0',",
                "  'mesh_path': str(mesh),",
                "  'texture_paths': [],",
                "  'cutout_path': None,",
                "  'backend': args.backend,",
                "  'elapsed_s': 0.05,",
                "  'peak_vram_mb': 123.4,",
                "  'warnings': [f'delight={args.delight}', f'bare_first={args.bare_first}', f'octree={args.octree_res}'],",
                "}",
                "print('noisy log line', flush=True)",
                "print('IMG23D_RESULT ' + json.dumps(payload), flush=True)",
            ]
        ),
        encoding="utf-8",
    )

    events: list[str] = []

    class _SpyJob:
        def assign_pid(self, pid: int) -> None:
            events.append(f"assign:{pid}")

        def close(self) -> None:
            events.append("close")

    monkeypatch.setattr("harness.img23d.runner.Win32JobObject", _SpyJob)

    cfg = HarnessConfig(
        img23d_python=Path(sys.executable),
        img23d_repo_root=tmp_path / "repo",
    )
    runner = Img23dRunner(cfg, worker_script=dummy_worker)
    res = await runner.generate(
        tmp_path / "hero.png",
        tmp_path / "out",
        backend="hunyuan2mini",
        remove_bg=True,
        delight=True,
        octree_res=384,
        seed=99,
        timeout_s=15.0,
    )

    assert res.schema_version == "1.0"
    assert res.mesh_path == tmp_path / "out" / "dummy.glb"
    assert res.mesh_path.exists()
    assert res.backend == "hunyuan2mini"
    assert res.peak_vram_mb == 123.4
    assert res.warnings == ["delight=True", "bare_first=True", "octree=384"]
    assert len(events) == 2
    assert events[0].startswith("assign:")
    assert events[1] == "close"


@pytest.mark.asyncio
async def test_runner_generate_from_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dummy_worker = tmp_path / "dummy_req_worker.py"
    dummy_worker.write_text(
        "\n".join(
            [
                "import argparse, json",
                "from pathlib import Path",
                "p = argparse.ArgumentParser()",
                "p.add_argument('--image', type=Path, required=True)",
                "p.add_argument('--out-dir', type=Path, required=True)",
                "p.add_argument('--backend', required=True)",
                "p.add_argument('--remove-bg', action=argparse.BooleanOptionalAction, default=True)",
                "p.add_argument('--delight', action=argparse.BooleanOptionalAction, default=False)",
                "p.add_argument('--bare-first', action=argparse.BooleanOptionalAction, default=True)",
                "p.add_argument('--stylize-input', default='none')",
                "p.add_argument('--octree-res', type=int, default=256)",
                "p.add_argument('--seed', type=int, default=42)",
                "p.add_argument('--repo-root', type=Path, required=True)",
                "args = p.parse_args()",
                "mesh = args.out_dir / 'req_out.glb'",
                "mesh.write_bytes(b'glTF')",
                "payload = {",
                "  'schema_version': '1.0',",
                "  'mesh_path': str(mesh),",
                "  'texture_paths': [],",
                "  'cutout_path': None,",
                "  'backend': args.backend,",
                "  'elapsed_s': 0.02,",
                "  'peak_vram_mb': 99.0,",
                "  'warnings': [f'bare_first={args.bare_first}', f'stylize={args.stylize_input}', f'seed={args.seed}'],",
                "}",
                "print('IMG23D_RESULT ' + json.dumps(payload), flush=True)",
            ]
        ),
        encoding="utf-8",
    )

    class _SpyJob:
        def assign_pid(self, pid: int) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr("harness.img23d.runner.Win32JobObject", _SpyJob)

    cfg = HarnessConfig(
        img23d_python=Path(sys.executable),
        img23d_repo_root=tmp_path / "repo",
    )
    runner = Img23dRunner(cfg, worker_script=dummy_worker)
    req = Img23dRequest(
        image_path=str(tmp_path / "prop.png"),
        out_dir=str(tmp_path / "out_req"),
        backend="triposr",
        remove_bg=False,
        delight=True,
        bare_first=False,
        stylize_input="clean_studio",
        octree_res=384,
        seed=777,
    )
    assert req.schema_version == "1.0"
    res = await runner.generate_from_request(req, timeout_s=15.0)
    assert res.schema_version == "1.0"
    assert res.backend == "triposr"
    assert res.mesh_path == tmp_path / "out_req" / "req_out.glb"
    assert res.warnings == ["bare_first=False", "stylize=clean_studio", "seed=777"]


def test_cutout_hygiene_drops_scraps_defringes_and_pads() -> None:
    import numpy as np
    from PIL import Image

    worker = _load_worker_module()

    # Build a 128x128 synthetic RGBA cutout:
    # - Main 40x40 blue object at [30:70, 30:70] with a 1px white skirt around it
    # - Detached 6x6 red scrap at [6:12, 90:96]
    arr = np.zeros((128, 128, 4), dtype=np.uint8)
    arr[29:71, 29:71] = [255, 255, 255, 255]  # white fringe skirt
    arr[30:70, 30:70] = [40, 90, 200, 255]    # blue interior subject
    arr[6:12, 90:96] = [220, 40, 40, 255]     # detached red scrap
    raw_rgba = Image.fromarray(arr, mode="RGBA")

    cleaned = worker.apply_cutout_hygiene(raw_rgba, margin_ratio=0.11, erode_px=1)
    assert cleaned.mode == "RGBA"
    assert cleaned.size[0] == cleaned.size[1]

    c_arr = np.asarray(cleaned)
    fg = c_arr[:, :, 3] > 0
    assert fg.any()

    # Detached red scrap was dropped (no red-dominant pixels remain)
    fg_pixels = c_arr[fg][:, :3]
    assert not ((fg_pixels[:, 0] > 180) & (fg_pixels[:, 2] < 80)).any()

    # 1px white skirt was eroded + border decontaminated (no pure white pixels remain)
    assert not ((fg_pixels[:, 0] > 230) & (fg_pixels[:, 1] > 230) & (fg_pixels[:, 2] > 230)).any()

    # Foreground is centered with ~10-12% margin (bbox span ~78% of canvas)
    ys, xs = np.where(fg)
    fg_span = max(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
    margin_frac = (cleaned.size[0] - fg_span) / (2.0 * cleaned.size[0])
    assert 0.09 <= margin_frac <= 0.14

    # Transparent border RGB and studio RGB composite both use flat #E5E7EB (229, 231, 235)
    assert tuple(c_arr[0, 0, :3].tolist()) == (229, 231, 235)
    studio_rgb = worker.composite_studio_rgb(cleaned)
    assert studio_rgb.mode == "RGB"
    assert tuple(np.asarray(studio_rgb)[0, 0].tolist()) == (229, 231, 235)


def test_clean_studio_stylization_preserves_alpha_and_studio_bg() -> None:
    import numpy as np
    from PIL import Image

    worker = _load_worker_module()

    arr = np.zeros((64, 64, 4), dtype=np.uint8)
    arr[:, :, :3] = [229, 231, 235]
    # Harshly lit foreground block with extreme bright/dark stripes
    arr[16:48, 16:48, :3] = [30, 50, 90]
    arr[20:28, 20:44, :3] = [252, 250, 245]
    arr[16:48, 16:48, 3] = 255
    rgba = Image.fromarray(arr, mode="RGBA")

    styled = worker.apply_clean_studio_stylization(rgba)
    assert styled.mode == "RGBA"
    s_arr = np.asarray(styled)
    assert np.array_equal(s_arr[:, :, 3], arr[:, :, 3])
    assert tuple(s_arr[0, 0, :3].tolist()) == (229, 231, 235)


@pytest.mark.asyncio
async def test_runner_timeout_cancels_subprocess_and_closes_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slow_worker = tmp_path / "slow_worker.py"
    slow_worker.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")

    closed = {"count": 0}

    class _SpyJob:
        def assign_pid(self, pid: int) -> None:
            pass

        def close(self) -> None:
            closed["count"] += 1

    monkeypatch.setattr("harness.img23d.runner.Win32JobObject", _SpyJob)

    cfg = HarnessConfig(
        img23d_python=Path(sys.executable),
        img23d_repo_root=tmp_path / "repo",
    )
    runner = Img23dRunner(cfg, worker_script=slow_worker)

    with pytest.raises(Img23dError, match="timed out"):
        await runner.generate(
            tmp_path / "hero.png",
            tmp_path / "out",
            timeout_s=0.3,
        )

    assert closed["count"] == 1


@pytest.mark.asyncio
async def test_runner_mocked_subprocess_failure_closes_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed = {"count": 0}

    class _SpyJob:
        def assign_pid(self, pid: int) -> None:
            pass

        def close(self) -> None:
            closed["count"] += 1

    fake_proc = AsyncMock()
    fake_proc.pid = 42424
    fake_proc.returncode = 1
    fake_proc.communicate = AsyncMock(return_value=(b"", b"CUDA OOM boom"))

    async def _fake_exec(*_args: Any, **_kwargs: Any) -> Any:
        return fake_proc

    monkeypatch.setattr("harness.img23d.runner.Win32JobObject", _SpyJob)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)

    cfg = HarnessConfig(
        img23d_python=Path(sys.executable),
        img23d_repo_root=tmp_path / "repo",
    )
    runner = Img23dRunner(cfg, worker_script=WORKER_PATH)

    with pytest.raises(Img23dError, match="CUDA OOM boom"):
        await runner.generate(tmp_path / "hero.png", tmp_path / "out")

    assert closed["count"] == 1


def test_runner_and_worker_accept_pixar_stylize_input(tmp_path: Path) -> None:
    cfg = HarnessConfig(img23d_python=Path(sys.executable), img23d_repo_root=tmp_path)
    runner = Img23dRunner(cfg, worker_script=WORKER_PATH)
    cmd = runner.build_command(
        tmp_path / "portrait.png",
        tmp_path / "out",
        stylize_input="pixar",
    )
    assert cmd[cmd.index("--stylize-input") + 1] == "pixar"

    worker = _load_worker_module()
    args = worker.parse_args(
        [
            "--image",
            str(tmp_path / "portrait.png"),
            "--out-dir",
            str(tmp_path / "out"),
            "--stylize-input",
            "pixar",
            "--stylize-only",
            "--stylize-model-dir",
            str(tmp_path / "ckpt"),
        ]
    )
    assert args.stylize_input == "pixar"
    assert args.stylize_only is True
    assert args.stylize_model_dir == tmp_path / "ckpt"


@pytest.mark.asyncio
async def test_image_stylizer_none_clean_studio_and_pixar_fallback(tmp_path: Path) -> None:
    src_img = tmp_path / "portrait.png"
    src_img.write_bytes(b"png")
    out_dir = tmp_path / "stylizer_out"

    cfg = HarnessConfig(img23d_repo_root=tmp_path / "repo")
    stylizer = ImageStylizer(cfg)

    assert stylizer.requires_gpu("none") is False
    assert stylizer.requires_gpu("clean_studio") is False
    assert stylizer.requires_gpu("pixar") is False

    res_none = await stylizer.stylize(
        StylizerRequest(image_path=str(src_img), out_dir=str(out_dir), mode="none")
    )
    assert res_none.mode == "none"
    assert res_none.backend == "passthrough"
    assert res_none.output_image_path == str(src_img)

    res_clean = await stylizer.stylize(
        StylizerRequest(image_path=str(src_img), out_dir=str(out_dir), mode="clean_studio")
    )
    assert res_clean.mode == "clean_studio"
    assert res_clean.backend == "worker_clean_studio"
    assert res_clean.output_image_path == str(src_img)

    # Unconfigured pixar falls back gracefully to clean_studio with actionable warning
    res_fallback = await stylizer.stylize(
        StylizerRequest(
            image_path=str(src_img),
            out_dir=str(out_dir),
            mode="pixar",
            prompt="young man in cream kurta",
        )
    )
    assert res_fallback.mode == "clean_studio"
    assert res_fallback.backend == "clean_studio_fallback"
    assert res_fallback.output_image_path == str(src_img)
    assert len(res_fallback.warnings) == 1
    assert "harness.toml" in res_fallback.warnings[0]

    prompt_txt = (out_dir / "pixar_prompt.txt").read_text(encoding="utf-8")
    assert "young man in cream kurta" in prompt_txt
    assert "#E5E7EB" in prompt_txt
    assert "A-pose" in PIXAR_APOSE_PROMPT_TEMPLATE

    # When fallback_to_clean_studio=False, unconfigured pixar raises StylizerError
    strict_cfg = HarnessConfig(
        img23d_repo_root=tmp_path / "repo",
        stylizer=StylizerConfig(fallback_to_clean_studio=False),
    )
    with pytest.raises(StylizerError, match="harness.toml"):
        await ImageStylizer(strict_cfg).stylize(
            StylizerRequest(image_path=str(src_img), out_dir=str(out_dir), mode="pixar")
        )

    # requires_gpu("pixar") is True only when local_diffusers + existing local_model_dir
    ckpt_dir = tmp_path / "sdxl_ckpt"
    ckpt_dir.mkdir()
    gpu_cfg = HarnessConfig(
        img23d_repo_root=tmp_path / "repo",
        stylizer=StylizerConfig(pixar_backend="local_diffusers", local_model_dir=ckpt_dir),
    )
    assert ImageStylizer(gpu_cfg).requires_gpu("pixar") is True


@pytest.mark.asyncio
async def test_image_stylizer_pixar_external_cmd_creates_output_and_closes_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image

    src_img = tmp_path / "input portrait.png"
    Image.new("RGB", (32, 32), (100, 120, 140)).save(src_img)
    out_dir = tmp_path / "ext_out"

    ext_script = tmp_path / "fake_ext_stylizer.py"
    ext_script.write_text(
        "\n".join(
            [
                "import sys",
                "from pathlib import Path",
                "from PIL import Image",
                "in_p, out_p, prompt_file = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])",
                "assert in_p.is_file()",
                "assert prompt_file.is_file()",
                "assert 'A-pose' in prompt_file.read_text(encoding='utf-8')",
                "Image.new('RGB', (48, 48), (229, 231, 235)).save(out_p)",
            ]
        ),
        encoding="utf-8",
    )

    events: list[str] = []

    class _SpyJob:
        def assign_pid(self, pid: int) -> None:
            events.append(f"assign:{pid}")

        def close(self) -> None:
            events.append("close")

    monkeypatch.setattr("harness.img23d.stylizer.Win32JobObject", _SpyJob)

    cfg = HarnessConfig(
        img23d_repo_root=tmp_path / "repo",
        stylizer=StylizerConfig(
            pixar_backend="external_cmd",
            external_cmd=f'"{sys.executable}" "{ext_script}" "{{input}}" "{{output}}" "{{prompt_file}}"',
        ),
    )
    stylizer = ImageStylizer(cfg)
    assert stylizer.requires_gpu("pixar") is False

    res = await stylizer.stylize(
        StylizerRequest(
            image_path=str(src_img),
            out_dir=str(out_dir),
            mode="pixar",
            prompt="kurta portrait",
        ),
        timeout_s=15.0,
    )
    assert res.mode == "pixar"
    assert res.backend == "external_cmd"
    expected_out = out_dir / "input portrait_pixar.png"
    assert Path(res.output_image_path) == expected_out
    assert expected_out.is_file()
    assert len(events) == 2
    assert events[0].startswith("assign:")
    assert events[1] == "close"
