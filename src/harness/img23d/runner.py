"""Async subprocess runner for the isolated one-shot Image-to-3D worker."""

from __future__ import annotations

import asyncio
from contextlib import suppress
import json
import os
from pathlib import Path
import time
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field

from harness.config import HarnessConfig
from harness.gpu_lease import Win32JobObject

if TYPE_CHECKING:
    from harness.schemas import Img23dRequest

Img23dBackend = Literal["triposr", "hunyuan2mini", "hunyuan2mini_paint"]

_RESULT_PREFIX = "IMG23D_RESULT "
_VALID_BACKENDS = ("triposr", "hunyuan2mini", "hunyuan2mini_paint")
_VALID_OCTREE_RES = (256, 384)
_VALID_STYLIZE_MODES = ("none", "clean_studio", "pixar")


class Img23dError(RuntimeError):
    """Raised when the Image-to-3D worker fails, times out, or emits invalid output."""


class Img23dResult(BaseModel):
    """Structured result emitted by ``python/img23d_worker/worker.py``."""

    schema_version: str = "1.0"
    mesh_path: Path
    texture_paths: list[Path] = Field(default_factory=list)
    cutout_path: Path | None = None
    clean_ref_path: Path | None = None
    backend: str
    elapsed_s: float
    peak_vram_mb: float = 0.0
    warnings: list[str] = Field(default_factory=list)
    paint_failed: bool = False
    paint_error: str | None = None


def parse_img23d_result(stdout_text: str) -> Img23dResult:
    """Extract and validate the final ``IMG23D_RESULT {...}`` JSON line from stdout."""
    for raw_line in reversed(stdout_text.splitlines()):
        line = raw_line.strip()
        if not line.startswith(_RESULT_PREFIX):
            continue
        payload_str = line[len(_RESULT_PREFIX) :].strip()
        if not payload_str:
            break
        try:
            payload = json.loads(payload_str)
        except json.JSONDecodeError as exc:
            raise Img23dError(f"Invalid IMG23D_RESULT JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise Img23dError("IMG23D_RESULT payload must be a JSON object.")
        try:
            return Img23dResult.model_validate(payload)
        except Exception as exc:
            raise Img23dError(f"IMG23D_RESULT schema validation failed: {exc}") from exc

    raise Img23dError("Worker exited without emitting an IMG23D_RESULT line.")


class Img23dRunner:
    """Runs ``python/img23d_worker/worker.py`` in a Win32 Job Object subprocess."""

    def __init__(
        self,
        config: HarnessConfig,
        *,
        worker_script: Path | None = None,
    ) -> None:
        self.config = config
        self.worker_script = (
            Path(worker_script)
            if worker_script is not None
            else self._default_worker_script()
        )

    def _default_worker_script(self) -> Path:
        repo_candidate = (
            Path(__file__).resolve().parents[3] / "python" / "img23d_worker" / "worker.py"
        )
        if repo_candidate.exists():
            return repo_candidate
        ws_candidate = (
            Path(self.config.workspace_dir) / "python" / "img23d_worker" / "worker.py"
        )
        if ws_candidate.exists():
            return ws_candidate
        return repo_candidate

    def build_command(
        self,
        image_path: Path,
        out_dir: Path,
        *,
        backend: str = "hunyuan2mini_paint",
        remove_bg: bool = True,
        delight: bool = False,
        bare_first: bool = True,
        stylize_input: str = "none",
        octree_res: int = 256,
        seed: int = 42,
    ) -> list[str]:
        """Build the exact CLI argument list for the one-shot Image-to-3D worker."""
        if backend not in _VALID_BACKENDS:
            raise ValueError(
                f"Unsupported backend {backend!r}; expected one of {_VALID_BACKENDS}"
            )
        if octree_res not in _VALID_OCTREE_RES:
            raise ValueError(
                f"Unsupported octree_res {octree_res!r}; expected one of {_VALID_OCTREE_RES}"
            )
        if stylize_input not in _VALID_STYLIZE_MODES:
            raise ValueError(
                f"Unsupported stylize_input {stylize_input!r}; expected one of {_VALID_STYLIZE_MODES}"
            )

        return [
            str(self.config.img23d_python),
            str(self.worker_script),
            "--image",
            str(image_path),
            "--out-dir",
            str(out_dir),
            "--backend",
            backend,
            "--remove-bg" if remove_bg else "--no-remove-bg",
            "--delight" if delight else "--no-delight",
            "--bare-first" if bare_first else "--no-bare-first",
            "--stylize-input",
            stylize_input,
            "--octree-res",
            str(octree_res),
            "--seed",
            str(seed),
            "--repo-root",
            str(self.config.img23d_repo_root),
        ]

    def build_paint_command(
        self,
        image_path: Path,
        base_mesh_path: Path,
        out_dir: Path,
        *,
        remove_bg: bool = True,
        texture_size: int = 1024,
        delight: bool = False,
        profile: int = 4,
    ) -> list[str]:
        """Build the CLI argument list for an isolated ``--paint-only`` subprocess."""
        cmd = [
            str(self.config.img23d_python),
            str(self.worker_script),
            "--image",
            str(image_path),
            "--out-dir",
            str(out_dir),
            "--backend",
            "hunyuan2mini_paint",
            "--paint-only",
            "--base-mesh",
            str(base_mesh_path),
            "--remove-bg" if remove_bg else "--no-remove-bg",
            "--no-delight",
            "--texture-size",
            str(texture_size),
            "--profile",
            str(profile),
            "--repo-root",
            str(self.config.img23d_repo_root),
        ]
        if delight:
            cmd.append("--gpu-delight")
        return cmd

    def build_env(self) -> dict[str, str]:
        """Build an isolated environment forcing caches/temps onto F:\\ instead of C:\\."""
        repo_root = Path(self.config.img23d_repo_root)
        cache_root = repo_root / ".cache"

        if os.name == "nt" and Path("F:/").exists():
            tmp_dir = Path(r"F:\tmp")
        else:
            tmp_dir = repo_root / ".tmp"

        with suppress(OSError):
            tmp_dir.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env.update(
            {
                "HF_HOME": str(cache_root / "huggingface"),
                "HF_MODULES_CACHE": str(cache_root / "huggingface" / "modules"),
                "HY3DGEN_MODELS": str(cache_root / "hy3dgen"),
                "TORCH_HOME": str(cache_root / "torch"),
                "U2NET_HOME": str(cache_root / "u2net"),
                "PIP_CACHE_DIR": str(cache_root / "pip"),
                "UV_CACHE_DIR": str(cache_root / "uv"),
                "TMP": str(tmp_dir),
                "TEMP": str(tmp_dir),
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "PYTHONUNBUFFERED": "1",
            }
        )
        return env

    async def _run_subprocess(
        self,
        cmd: list[str],
        *,
        backend_label: str,
        timeout_s: float,
    ) -> Img23dResult:
        """Execute a single worker command inside a Win32 Job Object and parse its result."""
        env = self.build_env()
        repo_root = Path(self.config.img23d_repo_root)
        cwd = str(repo_root) if repo_root.is_dir() else None

        job = Win32JobObject()
        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                cwd=cwd,
            )
            if proc.pid is not None:
                try:
                    job.assign_pid(proc.pid)
                except OSError as exc:
                    # Short-lived processes can exit before OpenProcess runs (winerror 87).
                    if getattr(exc, "winerror", None) != 87 and proc.returncode is None:
                        raise

            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=timeout_s,
                )
            except asyncio.TimeoutError as exc:
                await _terminate_process(proc)
                raise Img23dError(
                    f"Image-to-3D worker timed out after {timeout_s:.1f}s (backend={backend_label})."
                ) from exc
            except asyncio.CancelledError:
                await _terminate_process(proc)
                raise

            stdout_text = stdout_bytes.decode("utf-8", errors="replace")
            stderr_text = stderr_bytes.decode("utf-8", errors="replace")

            if proc.returncode != 0:
                tail = "\n".join((stderr_text or stdout_text).splitlines()[-25:])
                raise Img23dError(
                    f"Image-to-3D worker failed with exit code {proc.returncode}:\n{tail}"
                )

            return parse_img23d_result(stdout_text)
        finally:
            if proc is not None and proc.returncode is None:
                await _terminate_process(proc)
            job.close()

    async def paint_mesh(
        self,
        image_path: Path,
        base_mesh_path: Path,
        out_dir: Path,
        *,
        texture_size: int = 1024,
        delight: bool = False,
        remove_bg: bool = True,
        timeout_s: float = 600.0,
    ) -> Img23dResult:
        """Run isolated Hunyuan3D-Paint on an existing base mesh in a clean OS subprocess."""
        image_path = Path(image_path)
        base_mesh_path = Path(base_mesh_path)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        cmd = self.build_paint_command(
            image_path,
            base_mesh_path,
            out_dir,
            remove_bg=remove_bg,
            texture_size=texture_size,
            delight=delight,
        )
        return await self._run_subprocess(
            cmd,
            backend_label="hunyuan2mini_paint(paint-only)",
            timeout_s=timeout_s,
        )

    async def generate(
        self,
        image_path: Path,
        out_dir: Path,
        backend: str = "hunyuan2mini_paint",
        remove_bg: bool = True,
        delight: bool = False,
        bare_first: bool = True,
        stylize_input: str = "none",
        octree_res: int = 256,
        seed: int = 42,
        timeout_s: float = 600.0,
    ) -> Img23dResult:
        """Spawn the one-shot worker inside a Win32 Job Object and return its result.

        When ``backend == "hunyuan2mini_paint"`` and ``not bare_first``, runs two
        sequential OS subprocesses: first ``hunyuan2mini`` (which exits cleanly so
        Windows releases pagefile commit charge and pinned memory), then
        ``--paint-only --base-mesh <base_glb>`` in a fresh process.
        """
        image_path = Path(image_path)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        if backend == "hunyuan2mini_paint" and not bare_first:
            t_start = time.monotonic()
            shape_cmd = self.build_command(
                image_path,
                out_dir,
                backend="hunyuan2mini",
                remove_bg=remove_bg,
                delight=delight,
                bare_first=True,
                stylize_input=stylize_input,
                octree_res=octree_res,
                seed=seed,
            )
            shape_res = await self._run_subprocess(
                shape_cmd,
                backend_label="hunyuan2mini",
                timeout_s=timeout_s,
            )

            elapsed = time.monotonic() - t_start
            remaining_s = max(1.0, timeout_s - elapsed)

            paint_image = (
                shape_res.cutout_path
                if shape_res.cutout_path is not None and shape_res.cutout_path.is_file()
                else image_path
            )
            paint_remove_bg = False if paint_image == shape_res.cutout_path else remove_bg

            try:
                paint_res = await self.paint_mesh(
                    paint_image,
                    shape_res.mesh_path,
                    out_dir,
                    texture_size=1024,
                    delight=False,
                    remove_bg=paint_remove_bg,
                    timeout_s=remaining_s,
                )
            except Img23dError as exc:
                if "timed out" in str(exc):
                    raise
                return Img23dResult(
                    schema_version=shape_res.schema_version,
                    mesh_path=shape_res.mesh_path,
                    texture_paths=shape_res.texture_paths,
                    cutout_path=shape_res.cutout_path,
                    clean_ref_path=shape_res.clean_ref_path,
                    backend="hunyuan2mini_paint",
                    elapsed_s=round(shape_res.elapsed_s, 3),
                    peak_vram_mb=shape_res.peak_vram_mb,
                    warnings=[
                        *shape_res.warnings,
                        f"Hunyuan3D-Paint subprocess failed ({exc}); returning untextured base mesh.",
                    ],
                    paint_failed=True,
                    paint_error=str(exc),
                )

            return Img23dResult(
                schema_version=paint_res.schema_version,
                mesh_path=paint_res.mesh_path,
                texture_paths=paint_res.texture_paths,
                cutout_path=shape_res.cutout_path or paint_res.cutout_path,
                clean_ref_path=shape_res.clean_ref_path or paint_res.clean_ref_path,
                backend="hunyuan2mini_paint",
                elapsed_s=round(shape_res.elapsed_s + paint_res.elapsed_s, 3),
                peak_vram_mb=max(shape_res.peak_vram_mb, paint_res.peak_vram_mb),
                warnings=[*shape_res.warnings, *paint_res.warnings],
                paint_failed=paint_res.paint_failed,
                paint_error=paint_res.paint_error,
            )

        cmd = self.build_command(
            image_path,
            out_dir,
            backend=backend,
            remove_bg=remove_bg,
            delight=delight,
            bare_first=bare_first,
            stylize_input=stylize_input,
            octree_res=octree_res,
            seed=seed,
        )
        return await self._run_subprocess(
            cmd,
            backend_label=backend,
            timeout_s=timeout_s,
        )

    async def generate_from_request(
        self,
        request: Img23dRequest,
        timeout_s: float = 600.0,
    ) -> Img23dResult:
        """Execute an ``Img23dRequest`` contract through the isolated worker."""
        return await self.generate(
            image_path=Path(request.image_path),
            out_dir=Path(request.out_dir),
            backend=request.backend,
            remove_bg=request.remove_bg,
            delight=request.delight,
            bare_first=request.bare_first,
            stylize_input=request.stylize_input,
            octree_res=request.octree_res,
            seed=request.seed,
            timeout_s=timeout_s,
        )


async def _terminate_process(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    with suppress(ProcessLookupError, OSError):
        proc.kill()
    with suppress(Exception):
        await asyncio.wait_for(proc.wait(), timeout=5.0)
