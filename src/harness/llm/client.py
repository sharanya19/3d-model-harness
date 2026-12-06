"""Async local LLM & VLM client with llama-server supervision and Ollama fallback."""

from __future__ import annotations

import asyncio
import copy
import logging
import os
import re
import socket
import subprocess
import time
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from harness.config import HarnessConfig
from harness.gpu_lease import Win32JobObject
from harness.schemas import flatten_json_schema

if TYPE_CHECKING:
    from harness.config import ModelProfile

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)


class LlmError(RuntimeError):
    """Base exception for local LLM client failures."""


class LlmStartupError(LlmError):
    """Raised when llama-server fails to start or pass /health."""


class LlmResponseError(LlmError):
    """Raised when an LLM response fails HTTP, truncation, or schema validation."""


def _find_free_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral TCP port on loopback and return its port number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def build_llama_server_command(
    llama_server_exe: Path | str,
    model_path: Path | str,
    *,
    host: str = "127.0.0.1",
    port: int,
    ctx_size: int = 8192,
    ngl: int = 26,
    mmproj_path: Path | str | None = None,
    no_warmup: bool = True,
    extra_args: Sequence[str] | None = None,
) -> list[str]:
    """Build llama-server CLI arguments tuned for 6 GB VRAM."""
    cmd = [
        str(llama_server_exe),
        "--model",
        str(model_path),
        "--host",
        host,
        "--port",
        str(port),
        "-c",
        str(ctx_size),
        "-ngl",
        str(ngl),
        "-fa",
        "on",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "--parallel",
        "1",
    ]
    if no_warmup:
        cmd.append("--no-warmup")
    if mmproj_path is not None:
        cmd.extend(["--mmproj", str(mmproj_path)])
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def make_multimodal_message(
    text: str,
    image_urls: Sequence[str],
    *,
    role: str = "user",
) -> dict[str, Any]:
    """Construct an OpenAI-compatible multimodal chat message with base64/URL images."""
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for url in image_urls:
        content.append({"type": "image_url", "image_url": {"url": url}})
    return {"role": role, "content": content}


def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deep-copy messages and normalize multimodal image_url parts cleanly."""
    normalized: list[dict[str, Any]] = copy.deepcopy(messages)
    for msg in normalized:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "image_url":
                continue
            image_val = part.get("image_url")
            if isinstance(image_val, str):
                part["image_url"] = {"url": image_val}
            elif isinstance(image_val, dict) and "url" in image_val:
                image_val["url"] = str(image_val["url"])
    return normalized


def _extract_choice_text(choice: dict[str, Any]) -> str:
    """Extract string content from an OpenAI chat completion choice."""
    message = choice.get("message") or {}
    content = message.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(content)


def _parse_json_model(raw_text: str, response_model: type[T]) -> T:
    """Validate JSON text against a Pydantic model, stripping optional code fences."""
    try:
        return response_model.model_validate_json(raw_text)
    except ValidationError:
        match = _CODE_FENCE_RE.match(raw_text)
        if not match:
            raise
        return response_model.model_validate_json(match.group(1))


async def _drain_stream(
    stream: asyncio.StreamReader | None,
    buffer: deque[str],
) -> None:
    """Drain a subprocess pipe into a bounded line buffer to prevent pipe deadlocks."""
    if stream is None:
        return
    try:
        while True:
            line = await stream.readline()
            if not line:
                break
            buffer.append(line.decode("utf-8", errors="replace").rstrip("\r\n"))
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.debug("Subprocess stream reader ended unexpectedly", exc_info=True)


class LocalLlmClient:
    """Async client supervising llama-server (primary) or Ollama (optional fallback)."""

    def __init__(
        self,
        config: HarnessConfig,
        backend: Literal["llama_server", "llama-server", "ollama"] = "llama_server",
        *,
        startup_timeout_s: float = 120.0,
        request_timeout_s: float = 180.0,
        poll_interval_s: float = 0.25,
        no_warmup: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        normalized = "llama_server" if backend in ("llama_server", "llama-server") else backend
        if normalized not in ("llama_server", "ollama"):
            raise ValueError(f"Unsupported backend: {backend!r}")
        if normalized == "ollama" and not config.ollama_url:
            raise ValueError("config.ollama_url must be set when using backend='ollama'")

        self.config = config
        self._backend: Literal["llama_server", "ollama"] = normalized
        self.startup_timeout_s = startup_timeout_s
        self.request_timeout_s = request_timeout_s
        self.poll_interval_s = poll_interval_s
        self.no_warmup = no_warmup
        self._transport = transport

        self._http_client: httpx.AsyncClient | None = None
        self._process: asyncio.subprocess.Process | None = None
        self._job_object: Win32JobObject | None = None
        self._port: int | None = None
        self._base_url: str | None = None
        self._model_name: str | None = None
        self._stdout_lines: deque[str] = deque(maxlen=200)
        self._stderr_lines: deque[str] = deque(maxlen=200)
        self._stream_tasks: list[asyncio.Task[None]] = []
        self.last_call_meta: dict[str, Any] = {}

    @property
    def backend(self) -> Literal["llama_server", "ollama"]:
        return self._backend

    @property
    def base_url(self) -> str | None:
        return self._base_url

    @property
    def port(self) -> int | None:
        return self._port

    @property
    def is_running(self) -> bool:
        return self._http_client is not None

    @property
    def stderr_tail(self) -> str:
        return "\n".join(self._stderr_lines)

    async def __aenter__(self) -> LocalLlmClient:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.stop_model()

    async def start_profile(
        self,
        profile: ModelProfile,
        role: Literal["coder", "vlm"] = "coder",
    ) -> None:
        """Start the model defined by a ``ModelProfile`` for ``coder`` or ``vlm`` role."""
        if role not in ("coder", "vlm"):
            raise ValueError(f"Unsupported profile role: {role!r}")

        # Stop any active server/model before changing backend or profile.
        await self.stop_model()

        target_backend: Literal["llama_server", "ollama"] = (
            "llama_server"
            if profile.backend in ("llama_server", "llama-server")
            else "ollama"
        )
        if target_backend not in ("llama_server", "ollama"):
            raise ValueError(f"Unsupported profile backend: {profile.backend!r}")

        self._backend = target_backend

        if target_backend == "ollama":
            model_tag = (profile.vlm_model or profile.model) if role == "vlm" else profile.model
            await self.start_model(
                model_path=model_tag,
                ctx_size=profile.ctx_size,
                ngl=profile.ngl,
            )
            return

        model_path = (
            Path(profile.vlm_model or profile.model)
            if role == "vlm"
            else Path(profile.model)
        )
        mmproj_path = (
            Path(profile.vlm_mmproj)
            if role == "vlm" and profile.vlm_mmproj and str(profile.vlm_mmproj).strip()
            else None
        )
        await self.start_model(
            model_path=model_path,
            mmproj_path=mmproj_path,
            ctx_size=profile.ctx_size,
            ngl=profile.ngl,
        )

    async def start_model(
        self,
        model_path: Path | str,
        mmproj_path: Path | str | None = None,
        ctx_size: int = 8192,
        ngl: int = 26,
        extra_args: list[str] | None = None,
    ) -> None:
        """Start the configured model server and wait until ready for inference."""
        await self.stop_model()
        self._stdout_lines.clear()
        self._stderr_lines.clear()

        if self._backend == "ollama":
            base_url = str(self.config.ollama_url or "http://127.0.0.1:11434").rstrip("/")
            if isinstance(model_path, str):
                model_id = model_path
            else:
                model_id = model_path.name if model_path.is_absolute() else model_path.as_posix()
            self._model_name = model_id
            self._base_url = base_url
            self._http_client = httpx.AsyncClient(
                base_url=base_url,
                timeout=httpx.Timeout(self.request_timeout_s, connect=10.0),
                transport=self._transport,
            )
            return

        model_p = Path(model_path)
        mmproj_p = Path(mmproj_path) if mmproj_path is not None else None
        port = _find_free_port("127.0.0.1")
        cmd = build_llama_server_command(
            self.config.llama_server_exe,
            model_p,
            host="127.0.0.1",
            port=port,
            ctx_size=ctx_size,
            ngl=ngl,
            mmproj_path=mmproj_p,
            no_warmup=self.no_warmup,
            extra_args=extra_args,
        )

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        job = Win32JobObject()
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=os.environ.copy(),
                creationflags=creationflags,
            )
            job.assign_pid(proc.pid)
        except BaseException:
            job.close()
            raise

        self._job_object = job
        self._process = proc
        self._port = port
        self._base_url = f"http://127.0.0.1:{port}"
        self._model_name = model_p.name
        self._stream_tasks = [
            asyncio.create_task(_drain_stream(proc.stdout, self._stdout_lines)),
            asyncio.create_task(_drain_stream(proc.stderr, self._stderr_lines)),
        ]
        self._http_client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(self.request_timeout_s, connect=5.0),
            transport=self._transport,
        )

        try:
            await self._wait_until_healthy()
        except BaseException:
            await self.stop_model()
            raise

    async def _flush_stream_tasks(self, timeout_s: float = 0.5) -> None:
        if not self._stream_tasks:
            return
        await asyncio.wait(self._stream_tasks, timeout=timeout_s)

    async def _wait_until_healthy(self) -> None:
        assert self._http_client is not None
        assert self._process is not None
        deadline = time.monotonic() + self.startup_timeout_s

        while True:
            if self._process.returncode is not None:
                await self._flush_stream_tasks()
                raise LlmStartupError(
                    f"llama-server exited with code {self._process.returncode} before /health succeeded.\n"
                    f"stderr:\n{self.stderr_tail}"
                )

            try:
                resp = await self._http_client.get("/health", timeout=2.0)
                if resp.status_code == 200:
                    return
            except httpx.HTTPError:
                pass

            if time.monotonic() >= deadline:
                await self._flush_stream_tasks(timeout_s=0.2)
                raise LlmStartupError(
                    f"Timed out after {self.startup_timeout_s:.1f}s waiting for llama-server /health.\n"
                    f"stderr:\n{self.stderr_tail}"
                )

            await asyncio.sleep(self.poll_interval_s)

    async def stop_model(self) -> None:
        """Close HTTP client, evict Ollama VRAM if active, and close Win32JobObject."""
        http_client = self._http_client
        backend = self._backend
        model_name = self._model_name
        proc = self._process
        job = self._job_object
        tasks = list(self._stream_tasks)

        self._http_client = None
        self._process = None
        self._job_object = None
        self._port = None
        self._base_url = None
        self._model_name = None
        self._stream_tasks.clear()

        try:
            if http_client is not None:
                if backend == "ollama" and model_name:
                    try:
                        await http_client.post(
                            "/api/generate",
                            json={"model": model_name, "keep_alive": 0},
                            timeout=10.0,
                        )
                    except httpx.HTTPError:
                        logger.warning(
                            "Failed to evict Ollama model %s via keep_alive=0",
                            model_name,
                        )
                await http_client.aclose()
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

            if proc is not None and proc.returncode is None:
                try:
                    proc.terminate()
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=3.0)
                    except asyncio.TimeoutError:
                        proc.kill()
                        await proc.wait()
                except ProcessLookupError:
                    pass

            if job is not None:
                job.close()

    async def chat_json(
        self,
        messages: list[dict[str, Any]],
        response_model: type[T],
        max_tokens: int = 2048,
        temperature: float = 0.2,
        retries: int = 2,
    ) -> T:
        """Send structured JSON-schema chat completion with truncation & parse retries."""
        if self._http_client is None:
            raise LlmError("No model is running; call start_model() before chat_json().")

        base_messages = _normalize_messages(messages)
        schema = flatten_json_schema(response_model)
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": response_model.__name__,
                "strict": True,
                "schema": schema,
            },
        }

        retry_hint: str | None = None
        last_error: str = "Unknown error"
        started_at = time.monotonic()
        total_prompt_tokens = 0
        total_completion_tokens = 0
        retries_used = 0

        try:
            for attempt in range(retries + 1):
                retries_used = attempt
                attempt_messages = (
                    base_messages
                    if retry_hint is None
                    else [*base_messages, {"role": "user", "content": retry_hint}]
                )
                payload: dict[str, Any] = {
                    "messages": attempt_messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "response_format": response_format,
                }
                if self._model_name:
                    payload["model"] = self._model_name

                try:
                    resp = await self._http_client.post("/v1/chat/completions", json=payload)
                    resp.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    raise LlmResponseError(
                        f"LLM /v1/chat/completions failed ({exc.response.status_code}): "
                        f"{exc.response.text}"
                    ) from exc
                except httpx.HTTPError as exc:
                    raise LlmResponseError(
                        f"LLM /v1/chat/completions transport error: {exc}"
                    ) from exc

                data = resp.json()
                usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
                timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}
                p_tok = usage.get("prompt_tokens", timings.get("prompt_n"))
                c_tok = usage.get("completion_tokens", timings.get("predicted_n"))
                if isinstance(p_tok, (int, float)):
                    total_prompt_tokens += int(p_tok)
                if isinstance(c_tok, (int, float)):
                    total_completion_tokens += int(c_tok)

                choices = data.get("choices") or []
                if not choices:
                    last_error = "Empty choices list in LLM response"
                    retry_hint = (
                        f"Previous response returned no choices. Return a single compact, valid "
                        f"{response_model.__name__} JSON object."
                    )
                    continue

                choice = choices[0]
                finish_reason = choice.get("finish_reason")
                raw_text = _extract_choice_text(choice)

                if finish_reason == "length":
                    last_error = (
                        f"Response truncated (finish_reason='length') at max_tokens={max_tokens}"
                    )
                    retry_hint = (
                        "Your previous JSON response was truncated (finish_reason='length') before "
                        "finishing. Output a valid, complete, and more compact JSON object matching "
                        "the schema: keep string descriptions brief and avoid unnecessary verbosity."
                    )
                    logger.warning(
                        "Attempt %d/%d for %s hit finish_reason='length'; retrying compactly.",
                        attempt + 1,
                        retries + 1,
                        response_model.__name__,
                    )
                    continue

                try:
                    return _parse_json_model(raw_text, response_model)
                except (ValidationError, ValueError) as exc:
                    last_error = f"JSON validation error: {exc}"
                    retry_hint = (
                        f"Your previous output could not be parsed as valid "
                        f"{response_model.__name__} JSON ({exc}). Output ONLY a compact, valid "
                        f"JSON object strictly matching the requested schema."
                    )
                    logger.warning(
                        "Attempt %d/%d for %s failed JSON validation: %s",
                        attempt + 1,
                        retries + 1,
                        response_model.__name__,
                        exc,
                    )

            raise LlmResponseError(
                f"Failed to obtain valid {response_model.__name__} after {retries + 1} attempts: "
                f"{last_error}"
            )
        finally:
            self.last_call_meta = {
                "elapsed_s": round(time.monotonic() - started_at, 4),
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "model": self._model_name,
                "backend": self._backend,
                "retries_used": retries_used,
            }
