"""Unit tests for LocalLlmClient using mocked httpx.MockTransport and subprocesses."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from harness.config import HarnessConfig, ModelProfile
from harness.llm.client import (
    LlmResponseError,
    LlmStartupError,
    LocalLlmClient,
    build_llama_server_command,
    make_multimodal_message,
)


class _SubPart(BaseModel):
    label: str
    count: int


class _SampleSpec(BaseModel):
    name: str
    parts: list[_SubPart]
    note: str | None = None


class _FakeStream:
    def __init__(self, lines: list[bytes]) -> None:
        self._lines = list(lines)

    async def readline(self) -> bytes:
        if self._lines:
            return self._lines.pop(0)
        return b""


class _FakeProcess:
    def __init__(
        self,
        *,
        pid: int = 42424,
        returncode: int | None = None,
        stdout_lines: list[bytes] | None = None,
        stderr_lines: list[bytes] | None = None,
    ) -> None:
        self.pid = pid
        self.returncode = returncode
        self.stdout = _FakeStream(stdout_lines or [])
        self.stderr = _FakeStream(stderr_lines or [])
        self.terminated = False
        self.killed = False

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = 0

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


class _FakeJobObject:
    def __init__(self) -> None:
        self.assigned_pids: list[int] = []
        self.closed = False

    def assign_pid(self, pid: int) -> None:
        self.assigned_pids.append(pid)

    def close(self) -> None:
        self.closed = True


def _make_config(tmp_path: Path, *, ollama_url: str | None = None) -> HarnessConfig:
    return HarnessConfig(
        workspace_dir=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        blender_exe=tmp_path / "blender.exe",
        blender_cfg_dir=tmp_path / "blender_cfg",
        llama_server_exe=tmp_path / "llama-server.exe",
        models_dir=tmp_path / "models",
        coder_model=tmp_path / "models" / "coder.gguf",
        vlm_model=tmp_path / "models" / "vlm.gguf",
        vlm_mmproj=tmp_path / "models" / "mmproj.gguf",
        img23d_python=tmp_path / "python.exe",
        img23d_repo_root=tmp_path / "img23d",
        ollama_url=ollama_url,
    )


def test_build_llama_server_command_flags(tmp_path: Path) -> None:
    cmd = build_llama_server_command(
        tmp_path / "llama-server.exe",
        tmp_path / "vlm.gguf",
        port=18080,
        ctx_size=8192,
        ngl=26,
        mmproj_path=tmp_path / "mmproj.gguf",
        no_warmup=True,
        extra_args=["--threads", "6"],
    )
    assert cmd[0].endswith("llama-server.exe")
    assert ["--host", "127.0.0.1", "--port", "18080"] == cmd[3:7]
    assert "-c" in cmd and cmd[cmd.index("-c") + 1] == "8192"
    assert "-ngl" in cmd and cmd[cmd.index("-ngl") + 1] == "26"
    assert "-fa" in cmd and cmd[cmd.index("-fa") + 1] == "on"
    assert "-ctk" in cmd and cmd[cmd.index("-ctk") + 1] == "q8_0"
    assert "-ctv" in cmd and cmd[cmd.index("-ctv") + 1] == "q8_0"
    assert "--parallel" in cmd and cmd[cmd.index("--parallel") + 1] == "1"
    assert "--no-warmup" in cmd
    assert "--mmproj" in cmd and cmd[cmd.index("--mmproj") + 1].endswith("mmproj.gguf")
    assert cmd[-2:] == ["--threads", "6"]


async def test_llama_server_health_gbnf_payload_and_stop_teardown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_config(tmp_path)
    fake_proc = _FakeProcess()
    fake_job = _FakeJobObject()
    captured_cmds: list[tuple[Any, ...]] = []

    async def fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> _FakeProcess:
        captured_cmds.append(args)
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr("harness.llm.client.Win32JobObject", lambda: fake_job)

    health_calls = 0
    chat_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal health_calls
        if request.url.path == "/health":
            health_calls += 1
            if health_calls == 1:
                return httpx.Response(503, json={"error": {"message": "Loading model"}})
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            chat_payloads.append(body)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "name": "crate",
                                        "parts": [{"label": "body", "count": 1}],
                                        "note": None,
                                    }
                                ),
                            },
                        }
                    ]
                },
            )
        raise AssertionError(f"Unexpected path: {request.url.path}")

    client = LocalLlmClient(
        cfg,
        backend="llama_server",
        poll_interval_s=0.01,
        transport=httpx.MockTransport(handler),
    )

    await client.start_model(cfg.coder_model, ctx_size=8192, ngl=26)
    assert client.is_running
    assert health_calls == 2
    assert fake_job.assigned_pids == [42424]
    assert len(captured_cmds) == 1

    result = await client.chat_json(
        [{"role": "user", "content": "Generate a crate spec"}],
        _SampleSpec,
    )
    assert result.name == "crate"
    assert result.parts[0].label == "body"

    assert len(chat_payloads) == 1
    rf = chat_payloads[0]["response_format"]
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["name"] == "_SampleSpec"
    assert rf["json_schema"]["strict"] is True
    schema_str = json.dumps(rf["json_schema"]["schema"])
    assert "$defs" not in schema_str
    assert "$ref" not in schema_str

    await client.stop_model()
    assert not client.is_running
    assert fake_proc.terminated
    assert fake_job.closed

    # Idempotent second stop
    await client.stop_model()


async def test_llama_server_startup_crash_captures_stderr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_config(tmp_path)
    crashed_proc = _FakeProcess(
        returncode=1,
        stderr_lines=[b"ggml_cuda_init: out of memory\n"],
    )
    fake_job = _FakeJobObject()

    async def fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> _FakeProcess:
        return crashed_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr("harness.llm.client.Win32JobObject", lambda: fake_job)

    client = LocalLlmClient(
        cfg,
        backend="llama_server",
        poll_interval_s=0.01,
        transport=httpx.MockTransport(lambda req: httpx.Response(503)),
    )

    with pytest.raises(LlmStartupError, match="out of memory"):
        await client.start_model(cfg.coder_model)

    assert fake_job.closed
    assert not client.is_running


async def test_truncation_guard_retries_with_compact_hint(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, ollama_url="http://127.0.0.1:11434")
    attempts: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            attempts.append(body)
            if len(attempts) == 1:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "finish_reason": "length",
                                "message": {"role": "assistant", "content": '{"name": "cut'},
                            }
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": '{"name": "crate", "parts": [{"label": "lid", "count": 1}]}',
                            },
                        }
                    ]
                },
            )
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"done": True})
        raise AssertionError(f"Unexpected path: {request.url.path}")

    client = LocalLlmClient(
        cfg,
        backend="ollama",
        transport=httpx.MockTransport(handler),
    )
    original_messages = [{"role": "user", "content": "Make a crate"}]
    await client.start_model("qwen2.5-coder:7b")
    parsed = await client.chat_json(original_messages, _SampleSpec, max_tokens=512, retries=2)

    assert parsed.name == "crate"
    assert len(attempts) == 2
    assert len(original_messages) == 1  # Caller's list was not mutated
    assert len(attempts[1]["messages"]) == 2
    assert "compact" in attempts[1]["messages"][1]["content"].lower()
    assert "length" in attempts[1]["messages"][1]["content"].lower()

    await client.stop_model()


async def test_truncation_exhausted_raises_error(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, ollama_url="http://127.0.0.1:11434")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "length",
                            "message": {"role": "assistant", "content": '{"name": "crate"}'},
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"done": True})

    client = LocalLlmClient(cfg, backend="ollama", transport=httpx.MockTransport(handler))
    await client.start_model("qwen2.5-coder:7b")
    with pytest.raises(LlmResponseError, match="length"):
        await client.chat_json([{"role": "user", "content": "hi"}], _SampleSpec, retries=1)
    await client.stop_model()


async def test_multimodal_base64_and_ollama_keep_alive_zero(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, ollama_url="http://127.0.0.1:11434")
    b64_png = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")
    data_url = f"data:image/png;base64,{b64_png}"

    seen_chat: list[dict[str, Any]] = []
    seen_evict: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if request.url.path == "/v1/chat/completions":
            seen_chat.append(body)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": '{"name": "sword", "parts": [{"label": "blade", "count": 1}]}',
                            },
                        }
                    ]
                },
            )
        if request.url.path == "/api/generate":
            seen_evict.append(body)
            return httpx.Response(200, json={"done": True})
        raise AssertionError(f"Unexpected path: {request.url.path}")

    client = LocalLlmClient(cfg, backend="ollama", transport=httpx.MockTransport(handler))
    await client.start_model("qwen2.5-vl:3b")

    msg = make_multimodal_message("Inspect this contact sheet", [data_url])
    res = await client.chat_json([msg], _SampleSpec)
    assert res.name == "sword"

    sent_content = seen_chat[0]["messages"][0]["content"]
    assert sent_content[0] == {"type": "text", "text": "Inspect this contact sheet"}
    assert sent_content[1] == {"type": "image_url", "image_url": {"url": data_url}}
    assert seen_chat[0]["model"] == "qwen2.5-vl:3b"

    await client.stop_model()
    assert seen_evict == [{"model": "qwen2.5-vl:3b", "keep_alive": 0}]


async def test_json_validation_retry_and_shorthand_image_url(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, ollama_url="http://127.0.0.1:11434")
    attempts: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            attempts.append(body)
            content = (
                "not json"
                if len(attempts) == 1
                else '```json\n{"name": "shield", "parts": [{"label": "boss", "count": 1}]}\n```'
            )
            return httpx.Response(
                200,
                json={"choices": [{"finish_reason": "stop", "message": {"content": content}}]},
            )
        return httpx.Response(200, json={"done": True})

    client = LocalLlmClient(cfg, backend="ollama", transport=httpx.MockTransport(handler))
    await client.start_model("qwen2.5-vl:3b")

    res = await client.chat_json(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Check"},
                    {"type": "image_url", "image_url": "data:image/png;base64,AAAA"},
                ],
            }
        ],
        _SampleSpec,
        retries=2,
    )
    assert res.name == "shield"
    assert len(attempts) == 2
    assert attempts[0]["messages"][0]["content"][1]["image_url"] == {
        "url": "data:image/png;base64,AAAA"
    }
    await client.stop_model()


async def test_start_profile_llama_server_roles_and_last_call_meta(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_config(tmp_path)
    high_profile = ModelProfile(
        name="high",
        backend="llama_server",
        model=str(cfg.coder_model),
        vlm_model=str(cfg.vlm_model),
        vlm_mmproj=str(cfg.vlm_mmproj),
        supports_vision=True,
        ctx_size=8192,
        ngl=26,
        min_free_vram_mb=4400,
        allow_exec_bpy=True,
    )

    spawned_cmds: list[tuple[Any, ...]] = []
    procs: list[_FakeProcess] = []
    jobs: list[_FakeJobObject] = []

    async def fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> _FakeProcess:
        spawned_cmds.append(args)
        proc = _FakeProcess(pid=5000 + len(procs))
        procs.append(proc)
        return proc

    def fake_job_factory() -> _FakeJobObject:
        job = _FakeJobObject()
        jobs.append(job)
        return job

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr("harness.llm.client.Win32JobObject", fake_job_factory)

    call_num = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_num
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/chat/completions":
            call_num += 1
            if call_num == 1:
                return httpx.Response(
                    200,
                    json={
                        "usage": {"prompt_tokens": 110, "completion_tokens": 25},
                        "choices": [
                            {
                                "finish_reason": "length",
                                "message": {"content": '{"name": "cut'},
                            }
                        ],
                    },
                )
            return httpx.Response(
                200,
                json={
                    "usage": {"prompt_tokens": 140, "completion_tokens": 30},
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": '{"name": "crate", "parts": [{"label": "box", "count": 1}]}'
                            },
                        }
                    ],
                },
            )
        raise AssertionError(f"Unexpected path: {request.url.path}")

    client = LocalLlmClient(
        cfg,
        backend="llama_server",
        poll_interval_s=0.01,
        transport=httpx.MockTransport(handler),
    )

    await client.start_profile(high_profile, role="coder")
    coder_cmd = list(spawned_cmds[0])
    assert coder_cmd[coder_cmd.index("--model") + 1] == str(cfg.coder_model)
    assert "--mmproj" not in coder_cmd
    assert coder_cmd[coder_cmd.index("-c") + 1] == "8192"
    assert coder_cmd[coder_cmd.index("-ngl") + 1] == "26"

    spec = await client.chat_json([{"role": "user", "content": "Crate"}], _SampleSpec, retries=2)
    assert spec.name == "crate"
    assert client.last_call_meta["backend"] == "llama_server"
    assert client.last_call_meta["model"] == "coder.gguf"
    assert client.last_call_meta["prompt_tokens"] == 250
    assert client.last_call_meta["completion_tokens"] == 55
    assert client.last_call_meta["retries_used"] == 1
    assert isinstance(client.last_call_meta["elapsed_s"], float)

    # Switch to VLM role on same profile; previous coder process + job must close first.
    await client.start_profile(high_profile, role="vlm")
    assert procs[0].terminated
    assert jobs[0].closed
    vlm_cmd = list(spawned_cmds[1])
    assert vlm_cmd[vlm_cmd.index("--model") + 1] == str(cfg.vlm_model)
    assert vlm_cmd[vlm_cmd.index("--mmproj") + 1] == str(cfg.vlm_mmproj)

    await client.stop_model()
    assert procs[1].terminated
    assert jobs[1].closed


async def test_start_profile_ollama_low_tier_switching_and_eviction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_config(tmp_path, ollama_url=None)
    low_profile = ModelProfile(
        name="low",
        backend="ollama",
        model="gemma4:e2b",
        vlm_model="gemma4:e2b",
        supports_vision=True,
        ctx_size=4096,
        ngl=99,
        min_free_vram_mb=2800,
        allow_exec_bpy=False,
    )
    high_profile = ModelProfile(
        name="high",
        backend="llama_server",
        model=str(cfg.coder_model),
        ctx_size=8192,
        ngl=26,
    )

    fake_proc = _FakeProcess(pid=6001)
    fake_job = _FakeJobObject()

    async def fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> _FakeProcess:
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr("harness.llm.client.Win32JobObject", lambda: fake_job)

    evictions: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                json={
                    "usage": {"prompt_tokens": 80, "completion_tokens": 20},
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": '{"name": "barrel", "parts": [{"label": "stave", "count": 8}]}'
                            },
                        }
                    ],
                },
            )
        if request.url.path == "/api/generate":
            evictions.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"done": True})
        raise AssertionError(f"Unexpected path: {request.url.path}")

    client = LocalLlmClient(
        cfg,
        backend="llama_server",
        poll_interval_s=0.01,
        transport=httpx.MockTransport(handler),
    )

    # Start high (llama_server) first, then switch via start_profile to low (ollama)
    await client.start_profile(high_profile, role="coder")
    assert client.backend == "llama_server"

    await client.start_profile(low_profile, role="vlm")
    assert fake_proc.terminated
    assert fake_job.closed
    assert client.backend == "ollama"

    res = await client.chat_json([{"role": "user", "content": "Inspect"}], _SampleSpec)
    assert res.name == "barrel"
    assert client.last_call_meta["backend"] == "ollama"
    assert client.last_call_meta["model"] == "gemma4:e2b"
    assert client.last_call_meta["prompt_tokens"] == 80
    assert client.last_call_meta["completion_tokens"] == 20
    assert client.last_call_meta["retries_used"] == 0

    await client.stop_model()
    assert evictions == [{"model": "gemma4:e2b", "keep_alive": 0}]
