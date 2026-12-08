"""Configuration loader for the 3D asset production harness."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


EngineConvention = Literal["gltf_opengl", "unreal_dx", "unity", "godot"]
ModelBackend = Literal["llama_server", "ollama"]
VlmBackend = Literal["llama_server", "ollama", "d1_omni"]


class ModelProfile(BaseModel):
    """Configuration for a selectable LLM/VLM model tier."""

    name: str
    backend: ModelBackend = "llama_server"
    vlm_backend: VlmBackend | None = None
    model: str
    vlm_model: str | None = None
    vlm_mmproj: str | None = None
    vlm_fallback_model: str | None = None
    vlm_fallback_mmproj: str | None = None
    supports_vision: bool = True
    ctx_size: int = 4096
    ngl: int = 26
    min_free_vram_mb: int = 2800
    allow_exec_bpy: bool = True


class StylizerConfig(BaseModel):
    """Configuration for optional input stylization (``--stylize-input pixar``)."""

    pixar_backend: Literal["external_cmd", "local_diffusers", "clean_studio_fallback"] = (
        "external_cmd"
    )
    external_cmd: str | None = None
    local_model_dir: Path | None = None
    fallback_to_clean_studio: bool = True
    min_free_vram_mb: int = 3800


class HarnessConfig(BaseModel):
    """Runtime configuration loaded from ``harness.toml`` and ``HARNESS_*`` env vars."""

    workspace_dir: Path = Path(r"F:\Ai model harness")
    artifacts_dir: Path = Path(r"F:\Ai model harness\artifacts")
    conversations_dir: Path = Path(r"F:\Ai model harness\conversations")
    scratch_dir: Path = Path(r"F:\Ai model harness\scratch")
    benchmarks_dir: Path = Path(r"F:\Ai model harness\benchmarks")
    blender_exe: Path = Path(
        r"C:\Users\sharanya\Desktop\Nikesh\byte-dev-blender-mcp\tools\blender\blender.exe"
    )
    blender_cfg_dir: Path = Path(r"F:\Ai model harness\.blender_cfg")
    llama_server_exe: Path = Path(r"F:\tools\llama.cpp\llama-server.exe")
    models_dir: Path = Path(r"F:\models\gguf")
    coder_model: Path = Path(r"F:\models\gguf\Qwen2.5-Coder-7B-Instruct-Q4_K_S.gguf")
    vlm_model: Path = Path(r"F:\models\gguf\Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf")
    vlm_mmproj: Path = Path(r"F:\models\gguf\mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf")
    img23d_python: Path = Path(r"F:\byte-dev-img2-3d\.venv\Scripts\python.exe")
    img23d_repo_root: Path = Path(r"F:\byte-dev-img2-3d")
    d1_omni_python: Path = Path(r"F:\tmp\siglip2_venv\Scripts\python.exe")
    d1_omni_weights_dir: Path = Path(r"F:\models\d1_omni_600m_somi_v2")
    d1_omni_threshold: float = 0.50
    d1_omni_tau_low: float = 0.35
    d1_omni_tau_high: float = 0.72
    d1_omni_max_disagreement: float = 0.25
    vram_budget_mb: int = 5300
    min_free_vram_llm_mb: int = 4400
    min_free_vram_img23d_mb: int = 4000
    default_engine: EngineConvention = "gltf_opengl"
    default_model_tier: str = "low"
    default_img23d_backend: str = "hunyuan2mini_paint"
    detail_img23d_backend: str | None = "triposr"
    max_bpy_syntax_retries: int = 3
    max_geo_qa_repairs: int = 4
    max_visual_qa_repairs: int = 3
    max_total_wall_time_s: int = 900
    ollama_url: str | None = None
    models: dict[str, ModelProfile] = Field(default_factory=dict)
    stylizer: StylizerConfig = Field(default_factory=StylizerConfig)

    def resolve_model_profile(self, tier: str | None = None) -> ModelProfile:
        """Resolve a configured ``ModelProfile`` by tier, falling back to legacy fields."""
        chosen_tier = tier or self.default_model_tier
        if chosen_tier in self.models:
            return self.models[chosen_tier]
        if self.models and tier is not None:
            raise KeyError(
                f"Unknown model tier {tier!r}; configured tiers: {sorted(self.models)}"
            )
        return ModelProfile(
            name=chosen_tier,
            backend="ollama" if self.ollama_url else "llama_server",
            model=str(self.coder_model),
            vlm_model=str(self.vlm_model),
            vlm_mmproj=str(self.vlm_mmproj),
            supports_vision=True,
            ctx_size=8192,
            ngl=26,
            min_free_vram_mb=self.min_free_vram_llm_mb,
            allow_exec_bpy=True,
        )


def _discover_config_path() -> Path | None:
    """Locate ``harness.toml`` from ``HARNESS_CONFIG``, cwd, or repo ancestors."""
    env_path = os.environ.get("HARNESS_CONFIG", "").strip()
    if env_path:
        candidate = Path(env_path)
        if not candidate.is_file():
            raise FileNotFoundError(f"HARNESS_CONFIG points to missing file: {candidate}")
        return candidate

    candidates: list[Path] = [Path.cwd() / "harness.toml"]
    here = Path(__file__).resolve()
    candidates.extend(parent / "harness.toml" for parent in here.parents)

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def load_config(path: Path | None = None) -> HarnessConfig:
    """Load configuration from ``harness.toml`` and apply ``HARNESS_*`` overrides."""
    data: dict[str, Any] = {}
    if path is not None:
        cfg_path = Path(path)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Config file not found: {cfg_path}")
    else:
        cfg_path = _discover_config_path()

    if cfg_path is not None:
        with cfg_path.open("rb") as fh:
            raw = tomllib.load(fh)
        if isinstance(raw.get("harness"), dict) and len(raw) == 1:
            data = dict(raw["harness"])
        else:
            data = dict(raw)

    if isinstance(data.get("models"), dict):
        normalized_models: dict[str, Any] = {}
        for tier_key, profile_raw in data["models"].items():
            if isinstance(profile_raw, dict):
                entry = dict(profile_raw)
                entry.setdefault("name", tier_key)
                normalized_models[tier_key] = entry
            else:
                normalized_models[tier_key] = profile_raw
        data["models"] = normalized_models

    for field_name in HarnessConfig.model_fields:
        env_key = f"HARNESS_{field_name.upper()}"
        if env_key not in os.environ:
            continue
        raw_val = os.environ[env_key]
        if field_name in {"ollama_url", "detail_img23d_backend"} and (
            raw_val.strip().lower() in {"", "none", "null"}
        ):
            data[field_name] = None
        else:
            data[field_name] = raw_val

    return HarnessConfig.model_validate(data)
