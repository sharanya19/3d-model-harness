"""Pluggable image stylization pre-processor for Image-to-3D inputs."""

from __future__ import annotations

import asyncio
from contextlib import suppress
import json
import os
from pathlib import Path
import shlex
import time

from harness.config import HarnessConfig
from harness.gpu_lease import Win32JobObject
from harness.schemas import StylizerRequest, StylizerResult

PIXAR_APOSE_PROMPT_TEMPLATE = (
    "Stylized 3D Pixar-inspired character or prop render of: {subject}. "
    "Centered 0-degree front-facing symmetrical standing A-pose with clear arm/leg separation, "
    "clean simplified silhouette, bare-first geometry with no room clutter, props, or detachable accessories, "
    "soft neutral diffused studio lighting without harsh cast shadows, "
    "solid flat {bg_hex} light-gray studio background."
)

_STYLIZER_RESULT_PREFIX = "STYLIZER_RESULT "


class StylizerError(RuntimeError):
    """Raised when image stylization fails, times out, or produces no output."""


class ImageStylizer:
    """Routes ``--stylize-input`` modes across passthrough, CPU cleanup, or Pixar stylization."""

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

    def requires_gpu(self, mode: str) -> bool:
        """Return True only when ``mode == 'pixar'`` uses a configured local diffusers checkpoint."""
        if mode != "pixar":
            return False
        scfg = self.config.stylizer
        return (
            scfg.pixar_backend == "local_diffusers"
            and scfg.local_model_dir is not None
            and Path(scfg.local_model_dir).exists()
        )

    def build_pixar_prompt(self, prompt: str, bg_hex: str = "#E5E7EB") -> str:
        """Expand the proven A-pose studio stylization prompt template."""
        subject = prompt.strip() or "clean stylized 3D subject"
        return PIXAR_APOSE_PROMPT_TEMPLATE.format(subject=subject, bg_hex=bg_hex)

    def _build_external_argv(
        self,
        template: str,
        *,
        input_path: Path,
        output_path: Path,
        prompt_text: str,
        prompt_file: Path,
    ) -> list[str]:
        raw_tokens = shlex.split(template, posix=(os.name != "nt"))
        replacements = {
            "{input}": str(input_path),
            "{output}": str(output_path),
            "{prompt}": prompt_text,
            "{prompt_file}": str(prompt_file),
        }
        argv: list[str] = []
        for token in raw_tokens:
            if len(token) >= 2 and token[0] == token[-1] and token[0] in ("'", '"'):
                token = token[1:-1]
            for key, val in replacements.items():
                if key in token:
                    token = token.replace(key, val)
            argv.append(token)
        if not argv:
            raise StylizerError("Configured [stylizer].external_cmd is empty.")
        return argv

    def _build_worker_env(self) -> dict[str, str]:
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
                "TMP": str(tmp_dir),
                "TEMP": str(tmp_dir),
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "PYTHONUNBUFFERED": "1",
            }
        )
        return env

    async def _run_subprocess(
        self,
        argv: list[str],
        *,
        timeout_s: float,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
    ) -> tuple[str, str]:
        job = Win32JobObject()
        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                cwd=cwd,
            )
            if proc.pid is not None:
                try:
                    job.assign_pid(proc.pid)
                except OSError as exc:
                    if getattr(exc, "winerror", None) != 87 and proc.returncode is None:
                        raise

            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=timeout_s,
                )
            except asyncio.TimeoutError as exc:
                await _terminate_process(proc)
                raise StylizerError(
                    f"Image stylizer subprocess timed out after {timeout_s:.1f}s."
                ) from exc
            except asyncio.CancelledError:
                await _terminate_process(proc)
                raise

            stdout_text = stdout_b.decode("utf-8", errors="replace")
            stderr_text = stderr_b.decode("utf-8", errors="replace")
            if proc.returncode != 0:
                tail = "\n".join((stderr_text or stdout_text).splitlines()[-20:])
                raise StylizerError(
                    f"Image stylizer exited with code {proc.returncode}:\n{tail}"
                )
            return stdout_text, stderr_text
        finally:
            if proc is not None and proc.returncode is None:
                await _terminate_process(proc)
            job.close()

    async def stylize(
        self,
        request: StylizerRequest,
        timeout_s: float = 300.0,
    ) -> StylizerResult:
        """Run or delegate the requested stylization mode and return a ``StylizerResult``."""
        mode = request.mode
        if mode == "none":
            return StylizerResult(
                output_image_path=str(request.image_path),
                mode="none",
                backend="passthrough",
            )
        if mode == "clean_studio":
            return StylizerResult(
                output_image_path=str(request.image_path),
                mode="clean_studio",
                backend="worker_clean_studio",
            )

        t0 = time.perf_counter()
        src_path = Path(request.image_path)
        out_dir = Path(request.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        prompt_text = self.build_pixar_prompt(request.prompt, bg_hex=request.bg_hex)
        prompt_file = out_dir / "pixar_prompt.txt"
        prompt_file.write_text(prompt_text, encoding="utf-8")

        scfg = self.config.stylizer
        out_image = out_dir / f"{src_path.stem}_pixar.png"

        if scfg.pixar_backend == "external_cmd" and scfg.external_cmd:
            argv = self._build_external_argv(
                scfg.external_cmd,
                input_path=src_path,
                output_path=out_image,
                prompt_text=prompt_text,
                prompt_file=prompt_file,
            )
            await self._run_subprocess(
                argv,
                timeout_s=timeout_s,
                env=self._build_worker_env(),
            )
            if not out_image.is_file():
                raise StylizerError(
                    f"External stylizer did not create expected output image: {out_image}"
                )
            return StylizerResult(
                output_image_path=str(out_image),
                mode="pixar",
                backend="external_cmd",
                elapsed_s=round(time.perf_counter() - t0, 3),
            )

        if (
            scfg.pixar_backend == "local_diffusers"
            and scfg.local_model_dir is not None
            and Path(scfg.local_model_dir).exists()
        ):
            argv = [
                str(self.config.img23d_python),
                str(self.worker_script),
                "--image",
                str(src_path),
                "--out-dir",
                str(out_dir),
                "--stylize-only",
                "--stylize-input",
                "pixar",
                "--stylize-model-dir",
                str(scfg.local_model_dir),
                "--seed",
                str(request.seed),
                "--repo-root",
                str(self.config.img23d_repo_root),
            ]
            repo_root = Path(self.config.img23d_repo_root)
            stdout_text, _ = await self._run_subprocess(
                argv,
                timeout_s=timeout_s,
                env=self._build_worker_env(),
                cwd=str(repo_root) if repo_root.is_dir() else None,
            )
            parsed = _parse_stylizer_result(stdout_text)
            if parsed is not None:
                return parsed
            if not out_image.is_file():
                raise StylizerError(
                    "Local diffusers stylizer exited without STYLIZER_RESULT or output image."
                )
            return StylizerResult(
                output_image_path=str(out_image),
                mode="pixar",
                backend="local_diffusers",
                elapsed_s=round(time.perf_counter() - t0, 3),
            )

        warning_msg = (
            "Pixar stylizer requested, but [stylizer].external_cmd and "
            "[stylizer].local_model_dir are not configured in harness.toml; "
            "configure external_cmd (e.g. with {input} {output} {prompt_file}) "
            "or a local diffusers checkpoint path in local_model_dir. "
            "Falling back to CPU clean_studio."
        )
        if not scfg.fallback_to_clean_studio:
            raise StylizerError(warning_msg)

        return StylizerResult(
            output_image_path=str(request.image_path),
            mode="clean_studio",
            backend="clean_studio_fallback",
            elapsed_s=round(time.perf_counter() - t0, 3),
            warnings=[warning_msg],
        )


def _parse_stylizer_result(stdout_text: str) -> StylizerResult | None:
    for raw_line in reversed(stdout_text.splitlines()):
        line = raw_line.strip()
        if not line.startswith(_STYLIZER_RESULT_PREFIX):
            continue
        payload_raw = line[len(_STYLIZER_RESULT_PREFIX) :].strip()
        if not payload_raw:
            return None
        try:
            payload = json.loads(payload_raw)
            return StylizerResult.model_validate(payload)
        except Exception as exc:
            raise StylizerError(f"Invalid STYLIZER_RESULT payload: {exc}") from exc
    return None


async def _terminate_process(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    with suppress(ProcessLookupError, OSError):
        proc.kill()
    with suppress(Exception):
        await asyncio.wait_for(proc.wait(), timeout=5.0)
