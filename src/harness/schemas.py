"""Pydantic v2 data contracts and GBNF-safe JSON Schema flattener."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


SCHEMA_VERSION: Literal["1.0"] = "1.0"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class AssetSpec(BaseModel):
    """Normalized specification for a 3D asset production run."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    name: str
    prompt: str
    asset_type: Literal[
        "prop_hard_surface", "prop_organic", "character_rigged", "environment"
    ]
    pipeline_route: Literal["procedural_bpy", "img23d", "hybrid"]
    target_engine: Literal["gltf_opengl", "unreal_dx", "unity", "godot"] = "gltf_opengl"
    dimensions_m: list[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0])
    poly_budget_tris: int = 15000
    require_watertight: bool = True
    bare_first: bool = True
    generate_lods: bool = True
    export_formats: list[str] = Field(default_factory=lambda: ["glb"])
    material_hints: list[str] = Field(default_factory=list)
    parts: list[str] = Field(default_factory=list)
    pivot_mode: Literal["bottom_center", "centroid"] = "bottom_center"


class TopologyStats(BaseModel):
    """Mesh topology metrics gathered from Blender bmesh inspection."""

    vertex_count: int = 0
    edge_count: int = 0
    face_count: int = 0
    triangle_count: int = 0
    quad_count: int = 0
    ngon_count: int = 0
    non_manifold_edge_count: int = 0
    boundary_edge_count: int = 0
    wire_edge_count: int = 0
    loose_vertex_count: int = 0
    loose_face_count: int = 0
    zero_area_face_count: int = 0
    duplicate_vertex_clusters: int = 0


class NormalStats(BaseModel):
    """Face normal orientation and winding consistency metrics."""

    flipped_or_inconsistent_faces: int = 0
    winding_volume_sign: float = 1.0


class TransformStats(BaseModel):
    """World-space scale, bounds, pivot, and coordinate sanity metrics."""

    unapplied_transforms: bool = False
    dimensions_meters: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    min_z_meters: float = 0.0
    pivot_at_bottom_center: bool = True
    has_nan_or_inf_coords: bool = False


class UvStats(BaseModel):
    """UV map presence, coverage, bounds, and overlap metrics."""

    has_uv_map: bool = False
    uv_layer_count: int = 0
    missing_uv_faces: int = 0
    out_of_bounds_loops: int = 0
    has_uv_overlap: bool = False
    uv_coverage_ratio: float = 0.0


class MaterialStats(BaseModel):
    """Material slot, Principled BSDF, texture path, and colorspace metrics."""

    material_slot_count: int = 0
    empty_material_slots: int = 0
    unassigned_faces: int = 0
    uses_principled_bsdf: bool = False
    missing_image_textures: int = 0
    non_color_colorspace_errors: int = 0


class RiggingStats(BaseModel):
    """Armature and vertex skinning compliance metrics."""

    has_armature: bool = False
    bone_count: int = 0
    unweighted_vertex_count: int = 0
    verts_exceeding_4_bones: int = 0


class QaReport(BaseModel):
    """Deterministic geometric QA report emitted by Blender validator."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    passed: bool
    asset_name: str
    object_count: int
    topology: TopologyStats
    normals: NormalStats
    transform_and_scale: TransformStats
    uvs: UvStats
    materials: MaterialStats
    rigging: RiggingStats | None = None
    violations: list[str] = Field(default_factory=list)
    score: float = 0.0


class VisualDefect(BaseModel):
    """Single visual defect identified by the VLM reviewer."""

    view: str
    severity: Literal["critical", "major", "minor"] = "major"
    category: str = "geometry"
    description: str
    suggested_fix: str = ""


class VisualCritique(BaseModel):
    """Structured VLM visual QA critique of multi-view renders (evidence-first order)."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    summary: str
    defects: list[VisualDefect] = Field(default_factory=list)
    overall_score: int = Field(ge=0, le=100)
    passed: bool


class AgentAction(BaseModel):
    """Single structured action emitted by the coding LLM during modeling/repair."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    thought: str
    action_type: Literal["tier1_op", "exec_bpy", "finish"]
    op_name: str | None = None
    op_params: dict[str, Any] = Field(default_factory=dict)
    bpy_code: str | None = None


StylizeInputMode = Literal["none", "clean_studio", "pixar"]


class Img23dRequest(BaseModel):
    """Versioned subprocess request contract for ``img23d_worker/worker.py``."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    image_path: Path
    out_dir: Path
    backend: Literal["hunyuan2mini_paint", "hunyuan2mini", "triposr"] = (
        "hunyuan2mini_paint"
    )
    remove_bg: bool = True
    delight: bool = False
    bare_first: bool = True
    stylize_input: StylizeInputMode = "none"
    octree_res: int = 256
    seed: int = 42


class StylizerRequest(BaseModel):
    """Versioned input contract for pluggable image stylization pre-processing."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    image_path: str
    out_dir: str
    mode: StylizeInputMode = "none"
    prompt: str = ""
    bg_hex: str = "#E5E7EB"
    seed: int = 42


class StylizerResult(BaseModel):
    """Versioned output contract emitted by ``ImageStylizer.stylize``."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    output_image_path: str
    mode: str
    backend: str
    elapsed_s: float = 0.0
    peak_vram_mb: float = 0.0
    warnings: list[str] = Field(default_factory=list)


class ConversationTurn(BaseModel):
    """Single append-only turn entry persisted to ``conversations/<run_id>/history.jsonl``."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    turn_index: int = 0
    timestamp_utc: str = Field(default_factory=_utc_now_iso)
    stage: str
    role: Literal["user", "system", "assistant", "tool", "qa", "vlm"]
    model_tier: str | None = None
    model_id: str | None = None
    prompt_summary: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)
    qa_score_before: float | None = None
    qa_score_after: float | None = None
    vram_peak_mb: int | None = None
    elapsed_s: float | None = None


class BenchmarkCaseSpec(BaseModel):
    """Declarative benchmark case definition loaded from ``benchmarks/cases.toml``."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    case_id: str
    split: Literal["eval", "holdout"] = "eval"
    mode: Literal["procedural", "img23d", "qa_repair"]
    prompt: str = ""
    image_path: str | None = None
    img23d_backend: str = "triposr"
    detail_backend: str | None = None
    stylize_input: StylizeInputMode = "none"
    bare_first: bool = True
    target_engine: Literal["gltf_opengl", "unreal_dx", "unity", "godot"] = "gltf_opengl"
    poly_budget_tris: int = 15000
    require_watertight: bool = True
    min_qa_score: float = 80.0
    skip_vlm: bool = True
    min_vlm_score: int | None = 80
    require_non_degraded: bool = True


class BenchmarkCaseResult(BaseModel):
    """Execution telemetry and pass/fail outcome for a single benchmark case."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    case_id: str
    split: Literal["eval", "holdout"] = "eval"
    run_id: str = ""
    model_tier: str = "low"
    model_id: str = ""
    passed: bool = False
    manifest_status: str = ""
    qa_score: float = 0.0
    initial_qa_score: float | None = None
    qa_delta: float | None = None
    vlm_score: int | None = None
    vlm_passed: bool | None = None
    repair_attempts: int = 0
    rollbacks: int = 0
    llm_retries: int = 0
    tool_failures: int = 0
    active_elapsed_s: float = 0.0
    cooldown_wait_s: float = 0.0
    peak_vram_mb: int = 0
    peak_gpu_temp_c: int | None = None
    export_path: str | None = None
    conversation_log: str | None = None
    error: str | None = None


class BenchmarkReport(BaseModel):
    """Aggregated benchmark scoreboard persisted to ``benchmarks/results/``."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    bench_id: str
    timestamp_utc: str = Field(default_factory=_utc_now_iso)
    model_tier: str = "low"
    cases: list[BenchmarkCaseResult] = Field(default_factory=list)
    pass_rate: float = 0.0
    avg_qa_score: float = 0.0
    avg_vlm_score: float | None = None
    total_llm_retries: int = 0
    total_tool_failures: int = 0
    total_active_s: float = 0.0
    total_cooldown_s: float = 0.0


def _is_null_schema(node: Any) -> bool:
    return isinstance(node, dict) and node.get("type") == "null" and len(node) <= 2


def _resolve_ref(ref: str, defs: dict[str, Any]) -> dict[str, Any]:
    for prefix in ("#/$defs/", "#/definitions/"):
        if ref.startswith(prefix):
            name = ref[len(prefix) :]
            if name in defs:
                return deepcopy(defs[name])
    raise ValueError(f"Unresolvable JSON Schema $ref: {ref}")


def _flatten_node(
    node: Any,
    defs: dict[str, Any],
    active_refs: frozenset[str],
) -> Any:
    if not isinstance(node, dict):
        return node

    working = deepcopy(node)
    working.pop("$defs", None)
    working.pop("definitions", None)

    if "$ref" in working:
        ref = working.pop("$ref")
        if ref in active_refs:
            return {"type": "object", "additionalProperties": True}
        target = _resolve_ref(ref, defs)
        # Sibling keywords (e.g. description/default) overlay the referenced definition.
        merged = {**target, **working}
        return _flatten_node(merged, defs, active_refs | {ref})

    if "properties" in working and isinstance(working["properties"], dict):
        working["properties"] = {
            key: _flatten_node(val, defs, active_refs)
            for key, val in working["properties"].items()
        }

    if "items" in working:
        working["items"] = _flatten_node(working["items"], defs, active_refs)

    if "prefixItems" in working and isinstance(working["prefixItems"], list):
        working["prefixItems"] = [
            _flatten_node(item, defs, active_refs) for item in working["prefixItems"]
        ]

    if isinstance(working.get("additionalProperties"), dict):
        working["additionalProperties"] = _flatten_node(
            working["additionalProperties"], defs, active_refs
        )

    for key in ("allOf", "anyOf", "oneOf"):
        if key in working and isinstance(working[key], list):
            working[key] = [
                _flatten_node(branch, defs, active_refs) for branch in working[key]
            ]

    if "not" in working:
        working["not"] = _flatten_node(working["not"], defs, active_refs)

    # Normalize nullable anyOf/oneOf: [T, {"type": "null"}] for llama-server GBNF.
    for union_key in ("anyOf", "oneOf"):
        branches = working.get(union_key)
        if isinstance(branches, list) and len(branches) == 2:
            non_null = [b for b in branches if not _is_null_schema(b)]
            nulls = [b for b in branches if _is_null_schema(b)]
            if len(non_null) == 1 and len(nulls) == 1:
                inner = non_null[0]
                is_simple_primitive = (
                    isinstance(inner, dict)
                    and isinstance(inner.get("type"), str)
                    and "properties" not in inner
                    and "items" not in inner
                    and "anyOf" not in inner
                    and "oneOf" not in inner
                    and "enum" not in inner
                    and "const" not in inner
                    and "additionalProperties" not in inner
                )
                if is_simple_primitive:
                    working.pop(union_key)
                    inner_type = inner["type"]
                    for k, v in inner.items():
                        if k == "type":
                            working["type"] = [inner_type, "null"]
                        elif k not in working:
                            working[k] = v
                elif union_key == "oneOf":
                    working["anyOf"] = working.pop("oneOf")

    # Enforce strict object boundaries on structured objects while leaving open dicts open.
    if "properties" in working:
        working.setdefault("type", "object")
        if working.get("additionalProperties") is not True:
            working["additionalProperties"] = False
    elif working.get("type") == "object" and "additionalProperties" not in working:
        working["additionalProperties"] = True

    return working


def flatten_json_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Return a self-contained JSON Schema with all ``$ref``/``$defs`` inlined.

    Converts nullable ``anyOf`` primitives to ``["<type>", "null"]`` and sets
    ``additionalProperties: false`` on structured object schemas while keeping
    open ``dict[str, Any]`` fields unconstrained for ``llama-server`` GBNF.
    """
    raw = model_cls.model_json_schema()
    defs: dict[str, Any] = {}
    if isinstance(raw.get("definitions"), dict):
        defs.update(raw["definitions"])
    if isinstance(raw.get("$defs"), dict):
        defs.update(raw["$defs"])

    flattened = _flatten_node(raw, defs, frozenset())
    flattened.pop("$defs", None)
    flattened.pop("definitions", None)
    return flattened
