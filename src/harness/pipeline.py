"""End-to-end 6-stage 3D asset production state machine."""

from __future__ import annotations

from contextlib import suppress
import inspect
import json
from pathlib import Path
import re
import time
from typing import Any, Literal

import numpy as np
from PIL import Image

from harness.artifacts import RunManifest, RunStore
from harness.blender.supervisor import BlenderSupervisor
from harness.config import HarnessConfig, ModelProfile
from harness.gpu_lease import GpuLeaseManager
from harness.img23d.runner import Img23dRunner
from harness.img23d.stylizer import ImageStylizer
from harness.llm.client import LocalLlmClient
from harness.llm.vlm import VlmReviewer, stitch_contact_sheet
from harness.schemas import (
    AgentAction,
    AssetSpec,
    ConversationTurn,
    Img23dRequest,
    QaReport,
    StylizerRequest,
    VisualCritique,
)

PIPELINE_STAGES: tuple[str, ...] = (
    "plan",
    "base_gen",
    "productionize",
    "geo_qa",
    "visual_qa",
    "export",
)

_PLAN_SYSTEM_PROMPT = """\
You are a technical 3D asset planner for a deterministic Blender + Image-to-3D production pipeline.
Produce a strict AssetSpec JSON object describing the asset's name, type, route, dimensions in meters,
triangle budget, target engine, material hints, parts breakdown, and pivot mode.
CRITICAL: Blender is Z-up, so `dimensions_m` MUST be `[width_x_m, depth_y_m, height_z_m]`
where height is ALWAYS index 2 (e.g., `[0.60, 0.45, 1.75]` for a 1.75 m standing character).
Keep names snake_case and descriptions concise.\
"""

_MODELER_SYSTEM_PROMPT_FULL = """\
You are a senior Blender 4.3 Python technical artist operating a headless Blender scene.
You emit ONE AgentAction JSON per turn:
- action_type="tier1_op": invoke a typed handler (create_primitive, apply_bmesh_ops, add_modifier, apply_modifiers, cleanup_mesh, normalize_transform_pivot, retopo_mesh, unwrap_pack_uvs, set_units_metric).
- action_type="exec_bpy": run short, clean bpy/bmesh/mathutils Python code (NO os/sys/open/underscore attrs).
- action_type="finish": stop modeling once the base silhouette and all parts are complete.
Keep `thought` brief and `bpy_code` focused.\
"""

_MODELER_SYSTEM_PROMPT_TIER1_ONLY = """\
You are a senior Blender 4.3 technical artist operating a headless Blender scene.
You emit ONE AgentAction JSON per turn using ONLY typed Tier-1 operations:
- action_type="tier1_op": invoke a typed handler (create_primitive, apply_bmesh_ops, add_modifier, apply_modifiers, cleanup_mesh, normalize_transform_pivot, retopo_mesh, unwrap_pack_uvs, set_units_metric).
- action_type="finish": stop modeling once the base silhouette and all parts are complete.
Do NOT emit action_type="exec_bpy" on this model tier; bpy_code must be null.\
"""


_LOD_SUFFIX_RE = re.compile(r"_LOD[1-9]\d*$")
_CHARACTER_PROMPT_KEYWORDS = (
    "character",
    "humanoid",
    "person",
    "knight",
    "warrior",
    "hero",
    "girl",
    "boy",
    "man",
    "woman",
)


def _safe_stem(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")
    return cleaned or "asset"


def _compact_json(data: Any, max_chars: int = 2400) -> str:
    text = json.dumps(data, separators=(",", ":"), ensure_ascii=False, default=str)
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text


def _is_character_spec(spec: AssetSpec) -> bool:
    if spec.asset_type == "character_rigged":
        return True
    prompt_lower = spec.prompt.lower()
    return any(re.search(rf"\b{kw}\b", prompt_lower) for kw in _CHARACTER_PROMPT_KEYWORDS)


def _normalize_dimensions_m(dimensions_m: list[float], *, is_character: bool) -> list[float]:
    """Ensure Blender Z-up ``[width_x, depth_y, height_z]`` for standing characters."""
    dims = [float(v) for v in dimensions_m]
    if is_character and len(dims) == 3 and dims[2] > 0 and dims[0] > dims[2] * 1.5:
        return [dims[2], dims[1], dims[0]]
    return dims


def _resolve_octree_res(
    octree_res: str | int,
    *,
    prompt: str = "",
    image_path: Path | None = None,
) -> int:
    """Resolve ``auto | 256 | 384`` into a valid Hunyuan3D octree resolution."""
    if isinstance(octree_res, int) and not isinstance(octree_res, bool):
        if octree_res not in (256, 384):
            raise ValueError(f"Unsupported octree_res {octree_res!r}; expected 256 or 384")
        return octree_res
    raw = str(octree_res).strip().lower()
    if raw in ("256", "384"):
        return int(raw)
    if raw == "auto":
        combined = f"{prompt} {image_path.stem if image_path else ''}".lower()
        return 384 if any(kw in combined for kw in ("head", "bust", "portrait", "face")) else 256
    raise ValueError(f"Unsupported octree_res {octree_res!r}; expected 'auto', '256', or '384'")


def _albedo_has_specular_hotspots(albedo_path: Path) -> bool:
    """Return True if >5% of non-black/non-transparent pixels exceed 0.92 luminance."""
    if not albedo_path.is_file():
        return False
    try:
        with Image.open(albedo_path) as raw_img:
            arr = np.asarray(raw_img.convert("RGBA"), dtype=np.float32) / 255.0
    except Exception:
        return False
    valid = (arr[..., 3] > (16.0 / 255.0)) & (np.max(arr[..., :3], axis=-1) > (10.0 / 255.0))
    if not np.any(valid):
        return False
    lum = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    return bool(np.mean(lum[valid] > 0.92) > 0.05)


def _action_signature(action: AgentAction) -> tuple[str, str | None, str]:
    """Canonical hashable key for deduplicating repeated GeoQA repair actions."""
    if action.action_type == "tier1_op":
        params_key = json.dumps(
            action.op_params or {},
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        return (action.action_type, action.op_name, params_key)
    return (action.action_type, action.op_name, (action.bpy_code or "").strip())


def _pick_primary_mesh_names(
    scene_summary: dict[str, Any],
    preferred_names: list[str] | None = None,
) -> tuple[str | None, str | None]:
    """Select the primary lowpoly mesh name and optional *_highpoly source name."""
    objs = scene_summary.get("objects") or []
    mesh_names = [
        str(obj["name"])
        for obj in objs
        if obj.get("type") == "MESH" and obj.get("name")
    ]
    candidates = [
        name
        for name in mesh_names
        if not name.endswith("_highpoly")
        and not _LOD_SUFFIX_RE.search(name)
        and not name.startswith(("_Studio", "_Harness"))
    ]

    lowpoly: str | None = None
    if preferred_names:
        candidate_set = set(candidates)
        for name in preferred_names:
            if name in candidate_set:
                lowpoly = name
                break

    if lowpoly is None and candidates:
        non_cube = [name for name in candidates if name != "Cube"]
        lowpoly = non_cube[0] if non_cube else candidates[0]
    elif lowpoly is None and mesh_names:
        lowpoly = mesh_names[0]

    highpoly: str | None = None
    if lowpoly is not None:
        candidate = f"{lowpoly}_highpoly"
        if candidate in mesh_names:
            highpoly = candidate
    return lowpoly, highpoly


class ProductionPipeline:
    """Orchestrates the 6-stage 3D production FSM with strictly sequential GPU leases."""

    def __init__(
        self,
        config: HarnessConfig,
        *,
        llm_client: LocalLlmClient | None = None,
        blender: BlenderSupervisor | None = None,
        img23d: Img23dRunner | None = None,
        stylizer: ImageStylizer | None = None,
        gpu_lease: GpuLeaseManager | None = None,
        vlm_reviewer: VlmReviewer | None = None,
        max_base_gen_steps: int = 12,
    ) -> None:
        self.config = config
        self.llm_client = llm_client or LocalLlmClient(config)
        self.blender = blender or BlenderSupervisor(config, cpu_only=True)
        self.img23d = img23d or Img23dRunner(config)
        self.stylizer = stylizer or ImageStylizer(config)
        self.gpu_lease = gpu_lease or GpuLeaseManager()
        self.vlm_reviewer = vlm_reviewer or VlmReviewer()
        self.max_base_gen_steps = max_base_gen_steps

    # ------------------------------------------------------------------
    # Public entrypoints
    # ------------------------------------------------------------------

    async def run(
        self,
        prompt: str,
        *,
        image_path: Path | None = None,
        backend: str | None = None,
        detail_backend: str | None = None,
        bare_first: bool = True,
        delight: bool = False,
        octree_res: str | int = "auto",
        stylize_input: str = "none",
        engine: str | None = None,
        poly_budget: int | None = None,
        skip_vlm: bool = False,
        rig: bool = False,
        export_formats: list[str] | None = None,
        model_tier: str | None = None,
        spec_override: AssetSpec | None = None,
        run_id: str | None = None,
    ) -> RunManifest:
        """Execute all 6 stages for a text or image-to-3D asset request."""
        if stylize_input not in ("none", "clean_studio", "pixar"):
            raise ValueError(
                f"Unsupported stylize_input {stylize_input!r}; expected 'none', 'clean_studio', or 'pixar'"
            )
        resolved_octree = _resolve_octree_res(
            octree_res,
            prompt=prompt,
            image_path=image_path,
        )
        profile = self.config.resolve_model_profile(model_tier)
        eff_backend = backend or self.config.default_img23d_backend
        store = RunStore.create(
            self.config.artifacts_dir,
            run_id=run_id,
            conversations_dir=self.config.conversations_dir,
            scratch_dir=self.config.scratch_dir,
        )
        run_options = {
            "prompt": prompt,
            "image_path": str(image_path) if image_path is not None else None,
            "backend": eff_backend,
            "detail_backend": detail_backend,
            "bare_first": bare_first,
            "delight": delight,
            "octree_res": resolved_octree,
            "stylize_input": stylize_input,
            "engine": engine or self.config.default_engine,
            "poly_budget": poly_budget,
            "skip_vlm": skip_vlm,
            "rig": rig,
            "export_formats": export_formats or ["glb"],
            "model_tier": profile.name,
        }
        self._save_run_options(store, run_options)
        store.append_turn(
            ConversationTurn(
                stage="init",
                role="user",
                model_tier=profile.name,
                model_id=profile.model,
                prompt_summary=prompt[:200],
                payload=run_options,
            )
        )

        try:
            spec = await self.plan_asset(
                store=store,
                profile=profile,
                prompt=prompt,
                image_path=image_path,
                engine=engine,
                poly_budget=poly_budget,
                bare_first=bare_first,
                rig=rig,
                export_formats=export_formats,
                spec_override=spec_override,
            )
            return await self._execute_from_stage(
                store=store,
                spec=spec,
                profile=profile,
                start_stage="base_gen",
                image_path=image_path,
                backend=eff_backend,
                detail_backend=detail_backend,
                bare_first=bare_first,
                delight=delight,
                octree_res=resolved_octree,
                stylize_input=stylize_input,
                skip_vlm=skip_vlm,
                rig=rig,
            )
        except Exception as exc:
            store.finalize(status="failed", error=str(exc))
            raise
        finally:
            store.write_summary_md()
            await self._cleanup_resources()

    async def run_generate(
        self,
        prompt: str,
        *,
        engine: str | None = None,
        poly_budget: int | None = None,
        skip_vlm: bool = False,
        rig: bool = False,
        export_formats: list[str] | None = None,
        model_tier: str | None = None,
        bare_first: bool = True,
        spec_override: AssetSpec | None = None,
        run_id: str | None = None,
    ) -> RunManifest:
        """Execute text-to-3D generation pipeline with selectable model tier."""
        return await self.run(
            prompt=prompt,
            engine=engine,
            poly_budget=poly_budget,
            skip_vlm=skip_vlm,
            rig=rig,
            export_formats=export_formats,
            model_tier=model_tier,
            bare_first=bare_first,
            spec_override=spec_override,
            run_id=run_id,
        )

    async def run_img23d(
        self,
        image_path: Path,
        *,
        prompt: str = "",
        backend: str | None = None,
        detail_backend: str | None = None,
        bare_first: bool = True,
        delight: bool = False,
        octree_res: str | int = "auto",
        stylize_input: str = "none",
        engine: str | None = None,
        poly_budget: int | None = None,
        skip_vlm: bool = False,
        rig: bool = False,
        export_formats: list[str] | None = None,
        model_tier: str | None = None,
        spec_override: AssetSpec | None = None,
        run_id: str | None = None,
    ) -> RunManifest:
        """Execute bare-first image-to-3D production pipeline with optional detail backend."""
        effective_prompt = prompt.strip() or f"3D asset reconstructed from {Path(image_path).stem}"
        return await self.run(
            prompt=effective_prompt,
            image_path=Path(image_path),
            backend=backend,
            detail_backend=detail_backend,
            bare_first=bare_first,
            delight=delight,
            octree_res=octree_res,
            stylize_input=stylize_input,
            engine=engine,
            poly_budget=poly_budget,
            skip_vlm=skip_vlm,
            rig=rig,
            export_formats=export_formats,
            model_tier=model_tier,
            spec_override=spec_override,
            run_id=run_id,
        )

    async def resume_run(
        self,
        run_id: str,
        *,
        skip_vlm: bool | None = None,
        model_tier: str | None = None,
    ) -> RunManifest:
        """Load ``RunStore.resume`` and continue from the first incomplete stage."""
        store = RunStore.resume(
            self.config.artifacts_dir,
            run_id,
            conversations_dir=self.config.conversations_dir,
            scratch_dir=self.config.scratch_dir,
        )
        options = self._load_run_options(store)
        effective_tier = model_tier or options.get("model_tier")
        profile = self.config.resolve_model_profile(effective_tier)
        effective_skip_vlm = (
            skip_vlm if skip_vlm is not None else bool(options.get("skip_vlm", False))
        )
        image_raw = options.get("image_path")
        image_path = Path(image_raw) if image_raw else None
        backend = str(options.get("backend") or self.config.default_img23d_backend)
        detail_backend = options.get("detail_backend")
        bare_first = bool(options.get("bare_first", True))
        delight = bool(options.get("delight", False))
        octree_res = int(options.get("octree_res", 256))
        stylize_input = str(options.get("stylize_input", "none"))
        rig = bool(options.get("rig", False))

        completed = set(store.manifest.completed_stages)
        spec = store.load_spec()

        store.append_turn(
            ConversationTurn(
                stage="resume",
                role="system",
                model_tier=profile.name,
                model_id=profile.model,
                prompt_summary=f"Resuming run {run_id} with model_tier={profile.name}",
                payload={"completed_stages": list(completed), "model_tier": profile.name},
            )
        )

        try:
            if "plan" not in completed or spec is None:
                prompt = str(options.get("prompt") or "3D production asset")
                spec = await self.plan_asset(
                    store=store,
                    profile=profile,
                    prompt=prompt,
                    image_path=image_path,
                    engine=options.get("engine"),
                    poly_budget=options.get("poly_budget"),
                    bare_first=bare_first,
                    rig=rig,
                    export_formats=options.get("export_formats"),
                )
                completed = set(store.manifest.completed_stages)

            next_stage = "export"
            for stage in PIPELINE_STAGES:
                if stage not in completed:
                    next_stage = stage
                    break

            resume_ckpt = store.best_blend_path or store.latest_blend_path
            if next_stage != "base_gen" and resume_ckpt is not None and resume_ckpt.exists():
                await self.blender.start()
                await self.blender.load_checkpoint(resume_ckpt)

            return await self._execute_from_stage(
                store=store,
                spec=spec,
                profile=profile,
                start_stage=next_stage,
                image_path=image_path,
                backend=backend,
                detail_backend=detail_backend,
                bare_first=bare_first,
                delight=delight,
                octree_res=octree_res,
                stylize_input=stylize_input,
                skip_vlm=effective_skip_vlm,
                rig=rig,
            )
        except Exception as exc:
            store.finalize(status="failed", error=str(exc))
            raise
        finally:
            store.write_summary_md()
            await self._cleanup_resources()

    async def run_qa_only(
        self,
        mesh_or_blend_path: Path,
        *,
        poly_budget: int = 15000,
        require_watertight: bool = True,
        out_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Run standalone Blender geometric QA and render a multi-view contact sheet."""
        asset_path = Path(mesh_or_blend_path)
        target_out = (
            Path(out_dir)
            if out_dir is not None
            else self.config.scratch_dir / f"qa_{_safe_stem(asset_path.stem)}_{int(time.time())}"
        )
        target_out.mkdir(parents=True, exist_ok=True)

        try:
            await self.blender.start()
            if asset_path.suffix.lower() == ".blend":
                await self.blender.load_checkpoint(asset_path)
            else:
                await self.blender.call(
                    "import_asset",
                    {"filepath": str(asset_path), "apply_default_base_color": True},
                )

            qa_raw = await self.blender.call(
                "validate_qa",
                {
                    "poly_budget_tris": poly_budget,
                    "require_watertight": require_watertight,
                    "asset_name": asset_path.stem,
                },
            )
            qa_report = QaReport.model_validate(qa_raw)
            (target_out / "qa_report.json").write_text(
                qa_report.model_dump_json(indent=2),
                encoding="utf-8",
            )

            render_res = await self.blender.call(
                "render_multiview",
                {
                    "out_dir": str(target_out / "views"),
                    "resolution": 512,
                    "include_wireframe": True,
                    "include_macro": True,
                },
            )
            uv_res: dict[str, Any] | None = None
            try:
                uv_res = await self.blender.call(
                    "export_uv_layout",
                    {"out_path": str(target_out / "uv_layout.png")},
                )
            except Exception:
                uv_res = None

            view_paths = {
                str(k): Path(v) for k, v in (render_res.get("views") or {}).items()
            }
            if uv_res and uv_res.get("uv_layout_path"):
                uv_p = Path(uv_res["uv_layout_path"])
                if uv_p.is_file():
                    view_paths["uv_layout"] = uv_p

            sheet_path: Path | None = None
            if view_paths:
                sheet_path = stitch_contact_sheet(
                    view_paths,
                    target_out / "contact_sheet.png",
                )

            return {
                "qa_report": qa_report,
                "contact_sheet_path": sheet_path,
                "out_dir": target_out,
            }
        finally:
            await self._cleanup_resources()

    # ------------------------------------------------------------------
    # Stage 1: Plan
    # ------------------------------------------------------------------

    async def plan_asset(
        self,
        *,
        store: RunStore,
        profile: ModelProfile | None = None,
        prompt: str,
        image_path: Path | None = None,
        engine: str | None = None,
        poly_budget: int | None = None,
        bare_first: bool = True,
        rig: bool = False,
        export_formats: list[str] | None = None,
        spec_override: AssetSpec | None = None,
    ) -> AssetSpec:
        """Stage 1: Acquire GPU lease, plan ``AssetSpec`` via coding LLM, and save ``spec.json``."""
        active_profile = profile or self.config.resolve_model_profile(None)
        target_engine = engine or self.config.default_engine
        formats = list(export_formats) if export_formats else ["glb"]

        if spec_override is not None:
            spec = spec_override
        else:
            messages = self._build_plan_messages(
                prompt=prompt,
                image_path=image_path,
                target_engine=target_engine,
                poly_budget=poly_budget or 15000,
                bare_first=bare_first,
                rig=rig,
                export_formats=formats,
            )
            async with self.gpu_lease.acquire(
                owner="plan_llm",
                min_free_vram_mb=active_profile.min_free_vram_mb,
            ) as lease:
                await self._start_llm_for_profile(active_profile, role="coder")
                try:
                    spec = await self.llm_client.chat_json(messages, AssetSpec)
                finally:
                    await self.llm_client.stop_model()

            spec = self._apply_cli_overrides(
                spec,
                prompt=prompt,
                image_path=image_path,
                engine=engine,
                poly_budget=poly_budget,
                bare_first=bare_first,
                rig=rig,
                export_formats=export_formats,
            )
            self._log_llm_turn(
                store=store,
                stage="plan",
                role="assistant",
                profile=active_profile,
                prompt_summary=f"Planned AssetSpec '{spec.name}' ({spec.pipeline_route})",
                payload=spec.model_dump(),
                vram_peak_mb=lease.vram_used_mb,
            )

        store.save_spec(spec)
        store.record_step(
            "plan",
            status="completed",
            notes=f"tier={active_profile.name}, route={spec.pipeline_route}, budget={spec.poly_budget_tris}",
            artifacts={"spec": str(store.spec_path)},
        )
        store.mark_stage_completed("plan")
        return spec

    # ------------------------------------------------------------------
    # Internal stage execution & resume dispatch
    # ------------------------------------------------------------------

    async def _execute_from_stage(
        self,
        *,
        store: RunStore,
        spec: AssetSpec,
        profile: ModelProfile,
        start_stage: str,
        image_path: Path | None,
        backend: str,
        detail_backend: str | None,
        bare_first: bool,
        delight: bool,
        octree_res: int = 256,
        stylize_input: str = "none",
        skip_vlm: bool,
        rig: bool,
    ) -> RunManifest:
        start_idx = PIPELINE_STAGES.index(start_stage)
        completed = set(store.manifest.completed_stages)

        preferred_meshes: list[str] = []
        if start_idx <= PIPELINE_STAGES.index("base_gen") and "base_gen" not in completed:
            _, preferred_meshes = await self._stage_base_gen(
                store=store,
                spec=spec,
                profile=profile,
                image_path=image_path,
                backend=backend,
                detail_backend=detail_backend,
                bare_first=bare_first,
                delight=delight,
                octree_res=octree_res,
                stylize_input=stylize_input,
            )
            if preferred_meshes:
                opts = self._load_run_options(store)
                opts["preferred_mesh_names"] = preferred_meshes
                self._save_run_options(store, opts)
        else:
            opts = self._load_run_options(store)
            preferred_meshes = list(opts.get("preferred_mesh_names") or [])

        bake_maps: dict[str, str] = {}
        if start_idx <= PIPELINE_STAGES.index("productionize") and "productionize" not in completed:
            bake_maps = await self._stage_productionize(
                store=store,
                spec=spec,
                bare_first=bare_first,
                delight=delight,
                rig=rig,
                preferred_meshes=preferred_meshes,
            )

        qa_report: QaReport | None = None
        if start_idx <= PIPELINE_STAGES.index("geo_qa") and "geo_qa" not in completed:
            qa_report = await self._stage_geo_qa(
                store=store,
                spec=spec,
                profile=profile,
                rig=rig,
            )
        elif start_idx > PIPELINE_STAGES.index("geo_qa"):
            qa_report = await self._run_validate_qa(spec, rig=rig)

        critique: VisualCritique | None = None
        if start_idx <= PIPELINE_STAGES.index("visual_qa") and "visual_qa" not in completed:
            assert qa_report is not None
            critique, qa_report = await self._stage_visual_qa(
                store=store,
                spec=spec,
                profile=profile,
                qa_report=qa_report,
                skip_vlm=skip_vlm,
                rig=rig,
                bake_maps=bake_maps,
            )

        if "export" not in completed:
            await self._stage_export(
                store=store,
                spec=spec,
                qa_report=qa_report,
                critique=critique,
                skip_vlm=skip_vlm or not profile.supports_vision,
                rig=rig,
            )

        return store.manifest

    # ------------------------------------------------------------------
    # Stage 2: Base Generation
    # ------------------------------------------------------------------

    async def _stage_base_gen(
        self,
        *,
        store: RunStore,
        spec: AssetSpec,
        profile: ModelProfile,
        image_path: Path | None,
        backend: str,
        detail_backend: str | None,
        bare_first: bool,
        delight: bool,
        octree_res: int = 256,
        stylize_input: str = "none",
    ) -> tuple[Path, list[str]]:
        step_idx, _step_dir = store.next_step_dir("base_gen")

        if image_path is not None and spec.pipeline_route in ("img23d", "hybrid"):
            effective_image_path = Path(image_path)
            effective_stylize = stylize_input
            artifacts_map: dict[str, str] = {}

            if stylize_input == "pixar":
                stylize_dir = store.img23d_raw_dir / "stylized"
                stylize_req = StylizerRequest(
                    image_path=str(effective_image_path),
                    out_dir=str(stylize_dir),
                    mode="pixar",
                    prompt=spec.prompt,
                )
                if self.stylizer.requires_gpu("pixar"):
                    async with self.gpu_lease.acquire(
                        owner="stylizer",
                        min_free_vram_mb=self.config.stylizer.min_free_vram_mb,
                    ):
                        stylize_res = await self.stylizer.stylize(stylize_req)
                else:
                    stylize_res = await self.stylizer.stylize(stylize_req)

                store.append_turn(
                    ConversationTurn(
                        stage="base_gen",
                        role="tool",
                        model_tier=profile.name,
                        model_id=stylize_res.backend,
                        prompt_summary=(
                            f"Stylizer ({stylize_res.mode} via {stylize_res.backend}): "
                            f"{stylize_res.output_image_path}"
                        ),
                        payload=stylize_res.model_dump(mode="json"),
                        vram_peak_mb=(
                            int(round(stylize_res.peak_vram_mb))
                            if stylize_res.peak_vram_mb
                            else None
                        ),
                        elapsed_s=stylize_res.elapsed_s,
                    )
                )
                effective_image_path = Path(stylize_res.output_image_path)
                effective_stylize = "none" if stylize_res.mode == "pixar" else stylize_res.mode
                if stylize_res.mode == "pixar":
                    artifacts_map["stylized_image"] = str(effective_image_path)

            primary_dir = store.img23d_raw_dir / "primary"
            Img23dRequest(
                image_path=effective_image_path,
                out_dir=primary_dir,
                backend=backend,  # type: ignore[arg-type]
                remove_bg=True,
                delight=delight,
                bare_first=bare_first,
                stylize_input=effective_stylize,  # type: ignore[arg-type]
                octree_res=octree_res,
            )
            async with self.gpu_lease.acquire(
                owner="img23d",
                min_free_vram_mb=self.config.min_free_vram_img23d_mb,
            ):
                img_result = await self._invoke_img23d(
                    image_path=effective_image_path,
                    out_dir=primary_dir,
                    backend=backend,
                    delight=delight,
                    bare_first=bare_first,
                    octree_res=octree_res,
                    stylize_input=effective_stylize,
                )

            store.append_turn(
                ConversationTurn(
                    stage="base_gen",
                    role="tool",
                    model_tier=profile.name,
                    model_id=img_result.backend,
                    prompt_summary=(
                        f"Img23D primary ({img_result.backend}, octree={octree_res}, "
                        f"stylize={effective_stylize}, bare_first={bare_first})"
                    ),
                    payload=img_result.model_dump(mode="json"),
                    vram_peak_mb=int(round(img_result.peak_vram_mb)),
                    elapsed_s=img_result.elapsed_s,
                )
            )

            await self.blender.start()
            await self.blender.call("clear_scene", {})
            await self.blender.call("set_units_metric", {})
            import_res = await self.blender.call(
                "import_asset",
                {
                    "filepath": str(img_result.mesh_path),
                    "apply_default_base_color": bare_first,
                    "clear_scene": True,
                },
            )
            imported_meshes = list(
                (import_res or {}).get("mesh_objects")
                or (import_res or {}).get("imported_objects")
                or []
            )

            artifacts_map["raw_mesh"] = str(img_result.mesh_path)

            if detail_backend and detail_backend != backend:
                detail_dir = store.img23d_raw_dir / "detail"
                async with self.gpu_lease.acquire(
                    owner="img23d_detail",
                    min_free_vram_mb=self.config.min_free_vram_img23d_mb,
                ):
                    detail_result = await self._invoke_img23d(
                        image_path=effective_image_path,
                        out_dir=detail_dir,
                        backend=detail_backend,
                        delight=delight,
                        bare_first=False,
                        octree_res=octree_res,
                        stylize_input=effective_stylize,
                    )

                store.append_turn(
                    ConversationTurn(
                        stage="base_gen",
                        role="tool",
                        model_tier=profile.name,
                        model_id=detail_result.backend,
                        prompt_summary=f"Img23D detail pass ({detail_result.backend})",
                        payload=detail_result.model_dump(mode="json"),
                        vram_peak_mb=int(round(detail_result.peak_vram_mb)),
                        elapsed_s=detail_result.elapsed_s,
                    )
                )
                detail_import = await self.blender.call(
                    "import_asset",
                    {
                        "filepath": str(detail_result.mesh_path),
                        "apply_default_base_color": bare_first,
                        "clear_scene": False,
                    },
                )
                for name in (detail_import or {}).get("mesh_objects") or []:
                    if name not in imported_meshes:
                        imported_meshes.append(name)
                artifacts_map["detail_mesh"] = str(detail_result.mesh_path)

            if spec.pipeline_route == "hybrid":
                await self._run_procedural_modeling_loop(
                    store=store,
                    spec=spec,
                    profile=profile,
                    max_steps=max(2, self.max_base_gen_steps // 2),
                )
            ckpt = store.checkpoint_path("stage2_base")
            await self.blender.save_checkpoint(ckpt)
            store.record_step(
                "base_gen",
                status="completed",
                checkpoint_path=ckpt,
                notes=(
                    f"route={spec.pipeline_route}, backend={img_result.backend}"
                    + (f", detail={detail_backend}" if "detail_mesh" in artifacts_map else "")
                ),
                artifacts=artifacts_map,
                step_index=step_idx,
            )
            store.mark_stage_completed("base_gen")
            return ckpt, imported_meshes

        # Route A: procedural_bpy (CPU-only Blender + sequential Coding LLM)
        await self.blender.start()
        await self.blender.call("clear_scene", {})
        await self.blender.call("set_units_metric", {})
        steps_taken = await self._run_procedural_modeling_loop(
            store=store,
            spec=spec,
            profile=profile,
            max_steps=self.max_base_gen_steps,
        )
        ckpt = store.checkpoint_path("stage2_base")
        await self.blender.save_checkpoint(ckpt)
        store.record_step(
            "base_gen",
            status="completed",
            checkpoint_path=ckpt,
            notes=f"route=procedural_bpy, tier={profile.name}, steps={steps_taken}",
            step_index=step_idx,
        )
        store.mark_stage_completed("base_gen")
        return ckpt, []

    async def _run_procedural_modeling_loop(
        self,
        *,
        store: RunStore,
        spec: AssetSpec,
        profile: ModelProfile,
        max_steps: int,
    ) -> int:
        steps_taken = 0
        syntax_errors = 0
        last_error: str | None = None

        async with self.gpu_lease.acquire(
            owner="base_gen_llm",
            min_free_vram_mb=profile.min_free_vram_mb,
        ) as lease:
            await self._start_llm_for_profile(profile, role="coder")
            try:
                for step in range(max_steps):
                    summary = await self.blender.call("get_scene_summary", {})
                    messages = self._build_modeling_messages(
                        spec=spec,
                        scene_summary=summary,
                        step=step,
                        max_steps=max_steps,
                        last_error=last_error,
                        allow_exec_bpy=profile.allow_exec_bpy,
                    )
                    action = await self.llm_client.chat_json(messages, AgentAction)
                    self._log_llm_turn(
                        store=store,
                        stage="base_gen",
                        role="assistant",
                        profile=profile,
                        prompt_summary=f"Step {step + 1}: {action.thought[:140]}",
                        payload=action.model_dump(),
                        vram_peak_mb=lease.vram_used_mb,
                    )
                    steps_taken += 1
                    if action.action_type == "finish":
                        break

                    ok, err_msg = await self._apply_agent_action(
                        action,
                        store=store,
                        allow_exec_bpy=profile.allow_exec_bpy,
                    )
                    store.append_turn(
                        ConversationTurn(
                            stage="base_gen",
                            role="tool",
                            model_tier=profile.name,
                            model_id=action.op_name or action.action_type,
                            prompt_summary=(
                                f"Executed {action.action_type}"
                                if ok
                                else f"Rejected/failed {action.action_type}: {err_msg}"
                            ),
                            payload={"ok": ok, "error": err_msg},
                        )
                    )
                    if ok:
                        last_error = None
                        syntax_errors = 0
                    else:
                        last_error = err_msg
                        syntax_errors += 1
                        if syntax_errors >= self.config.max_bpy_syntax_retries:
                            break
            finally:
                await self.llm_client.stop_model()

        return steps_taken

    # ------------------------------------------------------------------
    # Stage 3: Productionization
    # ------------------------------------------------------------------

    async def _stage_productionize(
        self,
        *,
        store: RunStore,
        spec: AssetSpec,
        bare_first: bool,
        delight: bool,
        rig: bool,
        preferred_meshes: list[str] | None = None,
    ) -> dict[str, str]:
        step_idx, _step_dir = store.next_step_dir("productionize")
        bake_dir = store.textures_dir
        bake_dir.mkdir(parents=True, exist_ok=True)

        await self.blender.start()
        await self.blender.call("set_units_metric", {})

        norm_params: dict[str, Any] = {"pivot_mode": spec.pivot_mode}
        is_character = rig or _is_character_spec(spec)
        if spec.dimensions_m:
            if is_character and len(spec.dimensions_m) >= 3:
                norm_params["target_height_m"] = float(spec.dimensions_m[2])
            else:
                norm_params["target_max_dim_m"] = float(max(spec.dimensions_m))
        await self.blender.call("normalize_transform_pivot", norm_params)
        await self.blender.call(
            "cleanup_mesh",
            {"apply_default_base_color": bare_first},
        )
        retopo_params: dict[str, Any] = {
            "mode": "auto",
            "target_tris": spec.poly_budget_tris,
            "keep_highpoly": True,
        }
        if is_character:
            retopo_params["protect_vertex_group"] = "Face_Hero"
        await self.blender.call("retopo_mesh", retopo_params)
        await self.blender.call("unwrap_pack_uvs", {})

        prebake_ckpt = store.checkpoint_path("stage3_prebake")
        await self.blender.save_checkpoint(prebake_ckpt)

        summary = await self.blender.call("get_scene_summary", {})
        lowpoly_name, highpoly_name = _pick_primary_mesh_names(
            summary,
            preferred_names=preferred_meshes,
        )

        bake_maps: dict[str, str] = {}
        is_matte_organic = is_character or spec.asset_type == "prop_organic"
        if lowpoly_name is not None:
            bake_params: dict[str, Any] = {
                "lowpoly_name": lowpoly_name,
                "out_dir": str(bake_dir),
                "target_engine": spec.target_engine,
                "use_gpu": True,
            }
            if highpoly_name is not None:
                bake_params["highpoly_name"] = highpoly_name
            if is_matte_organic:
                bake_params["roughness_base"] = 0.72
                bake_params["metallic_base"] = 0.0

            async with self.gpu_lease.acquire(
                owner="cycles_bake",
                min_free_vram_mb=self.config.min_free_vram_img23d_mb,
            ):
                bake_res = await self.blender.run_isolated_cycles_op(
                    prebake_ckpt,
                    "bake_pbr_maps",
                    bake_params,
                    timeout_s=300.0,
                )

            await self.blender.load_checkpoint(prebake_ckpt)
            bake_maps = {
                str(k): str(v) for k, v in ((bake_res or {}).get("maps") or {}).items()
            }

            albedo_path = bake_maps.get("albedo")
            should_delight = bool(
                albedo_path
                and (delight or _albedo_has_specular_hotspots(Path(albedo_path)))
            )
            if should_delight and albedo_path:
                delight_res = await self.blender.call(
                    "delight_albedo_cpu",
                    {
                        "albedo_path": albedo_path,
                        "ao_path": bake_maps.get("ao"),
                        "out_path": str(bake_dir / "albedo_delighted.png"),
                    },
                )
                albedo_path = str(
                    delight_res.get("albedo_delighted_path") or albedo_path
                )
                bake_maps["albedo"] = albedo_path

            mat_params: dict[str, Any] = {
                "object_names": [lowpoly_name],
                "lock_agx": True,
            }
            if is_matte_organic:
                mat_params["material_preset"] = "matte_fabric"
            for key in ("albedo", "normal", "roughness", "metallic", "ao", "orm"):
                if bake_maps.get(key):
                    mat_params[f"{key}_path"] = bake_maps[key]
            await self.blender.call("build_pbr_material", mat_params)

        if rig:
            rig_params = {"object_names": [lowpoly_name]} if lowpoly_name else {}
            await self.blender.call("auto_rig_humanoid", rig_params)

        if spec.generate_lods and lowpoly_name is not None:
            lod_params: dict[str, Any] = {"object_name": lowpoly_name}
            if is_character:
                lod_params["protect_vertex_group"] = "Face_Hero"
            await self.blender.call("generate_lods", lod_params)

        prod_ckpt = store.checkpoint_path("stage3_productionized")
        await self.blender.save_checkpoint(prod_ckpt)
        store.record_step(
            "productionize",
            status="completed",
            checkpoint_path=prod_ckpt,
            notes=f"baked={list(bake_maps.keys())}",
            artifacts=bake_maps,
            step_index=step_idx,
        )
        store.append_turn(
            ConversationTurn(
                stage="productionize",
                role="tool",
                prompt_summary=f"Productionized {lowpoly_name or 'scene'}; baked={list(bake_maps.keys())}",
                payload=bake_maps,
            )
        )
        store.mark_stage_completed("productionize")
        return bake_maps

    # ------------------------------------------------------------------
    # Stage 4: Deterministic Geometric QA & Monotone Repair Loop
    # ------------------------------------------------------------------

    async def _run_validate_qa(self, spec: AssetSpec, *, rig: bool) -> QaReport:
        params: dict[str, Any] = {
            "poly_budget_tris": spec.poly_budget_tris,
            "require_watertight": spec.require_watertight,
            "expected_dimensions_m": spec.dimensions_m,
            "pivot_mode": spec.pivot_mode,
            "check_rigging": bool(rig),
            "asset_name": spec.name,
        }
        if spec.pipeline_route in {"img23d", "hybrid"}:
            params["check_primary_dim_only"] = True
            params["primary_dim_axis"] = 2 if (rig or _is_character_spec(spec)) else None
        raw = await self.blender.call("validate_qa", params)
        return QaReport.model_validate(raw)

    async def _stage_geo_qa(
        self,
        *,
        store: RunStore,
        spec: AssetSpec,
        profile: ModelProfile,
        rig: bool,
    ) -> QaReport:
        await self.blender.start()
        qa = await self._run_validate_qa(spec, rig=rig)
        base_ckpt = store.latest_blend_path or store.checkpoint_path("stage4_baseline")
        if not base_ckpt.exists():
            await self.blender.save_checkpoint(base_ckpt)

        store.record_qa(qa.score, base_ckpt)
        best_qa = qa
        store.record_step(
            "geo_qa",
            status="completed" if qa.passed else "started",
            checkpoint_path=base_ckpt,
            qa_score=qa.score,
            notes=f"initial passed={qa.passed}, violations={len(qa.violations)}",
        )
        store.append_turn(
            ConversationTurn(
                stage="geo_qa",
                role="qa",
                prompt_summary=f"Initial GeoQA passed={qa.passed} ({len(qa.violations)} violations)",
                payload={"violations": qa.violations},
                qa_score_after=qa.score,
            )
        )

        repairs = 0
        last_feedback: str | None = None
        attempted_signatures: set[tuple[str, str | None, str]] = set()
        while not best_qa.passed and repairs < self.config.max_geo_qa_repairs:
            summary = await self.blender.call("get_scene_summary", {})
            action, vram_used = await self._request_repair_action(
                self._build_geo_repair_messages(
                    spec,
                    best_qa,
                    summary,
                    repairs + 1,
                    allow_exec_bpy=profile.allow_exec_bpy,
                    last_feedback=last_feedback,
                ),
                profile=profile,
                owner="geo_repair_llm",
            )
            self._log_llm_turn(
                store=store,
                stage="geo_qa",
                role="assistant",
                profile=profile,
                prompt_summary=f"GeoQA repair {repairs + 1}: {action.thought[:140]}",
                payload=action.model_dump(),
                qa_before=best_qa.score,
                vram_peak_mb=vram_used,
            )
            if action.action_type == "finish":
                repairs += 1
                last_feedback = (
                    "Blocking GeoQA violations remain; do NOT return finish yet. "
                    "Call a Tier-1 repair op from the routing table instead of finish."
                )
                store.append_turn(
                    ConversationTurn(
                        stage="geo_qa",
                        role="tool",
                        model_tier=profile.name,
                        model_id="finish",
                        prompt_summary=(
                            f"Rejected premature finish on repair {repairs}; violations remain"
                        ),
                        payload={"ok": False, "error": last_feedback},
                    )
                )
                continue

            sig = _action_signature(action)
            if sig in attempted_signatures:
                repairs += 1
                op_label = action.op_name or action.action_type
                last_feedback = (
                    f"Do not repeat `{op_label}` with identical parameters; it already ran "
                    "and did not pass GeoQA. Pick a different Tier-1 op from the routing table."
                )
                store.append_turn(
                    ConversationTurn(
                        stage="geo_qa",
                        role="tool",
                        model_tier=profile.name,
                        model_id=op_label,
                        prompt_summary=f"Skipped duplicate repair {repairs} ({op_label})",
                        payload={"ok": False, "error": last_feedback},
                    )
                )
                continue
            attempted_signatures.add(sig)

            ok, err_msg = await self._apply_agent_action(
                action,
                store=store,
                allow_exec_bpy=profile.allow_exec_bpy,
            )
            repairs += 1
            store.append_turn(
                ConversationTurn(
                    stage="geo_qa",
                    role="tool",
                    model_tier=profile.name,
                    model_id=action.op_name or action.action_type,
                    prompt_summary=(
                        f"Applied repair {repairs} ({action.action_type})"
                        if ok
                        else f"Repair {repairs} failed: {err_msg}"
                    ),
                    payload={"ok": ok, "error": err_msg},
                )
            )
            if not ok:
                last_feedback = (
                    f"Previous attempt ({action.action_type}, op={action.op_name}) FAILED: {err_msg}. "
                    "Do NOT repeat that failing call; choose a Tier-1 typed op instead."
                )
                store.record_step(
                    "geo_qa",
                    status="failed",
                    qa_score=best_qa.score,
                    notes=f"repair_{repairs} action failed: {err_msg}",
                )
                continue

            cand_ckpt = store.checkpoint_path(f"stage4_repair_{repairs}")
            await self.blender.save_checkpoint(cand_ckpt)
            new_qa = await self._run_validate_qa(spec, rig=rig)

            prev_best_score = store.manifest.best_qa_score
            improved = store.record_qa(new_qa.score, cand_ckpt)

            store.append_turn(
                ConversationTurn(
                    stage="geo_qa",
                    role="qa",
                    prompt_summary=f"Post-repair {repairs} GeoQA passed={new_qa.passed}",
                    payload={"violations": new_qa.violations},
                    qa_score_before=prev_best_score,
                    qa_score_after=new_qa.score,
                )
            )

            if prev_best_score is not None and new_qa.score < prev_best_score:
                rollback_target = store.best_blend_path
                if rollback_target is not None:
                    await self.blender.load_checkpoint(rollback_target)
                last_feedback = (
                    f"Previous attempt ({action.action_type}, op={action.op_name}) WORSENED "
                    f"score ({new_qa.score:.1f} < {prev_best_score:.1f}) and was rolled back. "
                    "Choose a different Tier-1 op (e.g. retopo_mesh, cleanup_mesh, unwrap_pack_uvs, normalize_transform_pivot)."
                )
                store.record_step(
                    "geo_qa",
                    status="completed",
                    checkpoint_path=rollback_target,
                    qa_score=prev_best_score,
                    notes=(
                        f"repair_{repairs} worsened score ({new_qa.score:.1f} < "
                        f"{prev_best_score:.1f}); rolled back to best checkpoint"
                    ),
                )
            else:
                if improved or new_qa.score >= best_qa.score:
                    best_qa = new_qa
                last_feedback = (
                    f"Previous attempt ({action.action_type}, op={action.op_name}) achieved "
                    f"score={new_qa.score:.1f}; remaining violations: {_compact_json(new_qa.violations, 500)}"
                )
                store.record_step(
                    "geo_qa",
                    status="completed",
                    checkpoint_path=cand_ckpt,
                    qa_score=new_qa.score,
                    notes=f"repair_{repairs} passed={new_qa.passed}",
                )

        store.mark_stage_completed("geo_qa")
        return best_qa

    # ------------------------------------------------------------------
    # Stage 5: Multi-View Render + VLM Visual Critique Loop
    # ------------------------------------------------------------------

    async def _stage_visual_qa(
        self,
        *,
        store: RunStore,
        spec: AssetSpec,
        profile: ModelProfile,
        qa_report: QaReport,
        skip_vlm: bool,
        rig: bool,
        bake_maps: dict[str, str],
    ) -> tuple[VisualCritique | None, QaReport]:
        if skip_vlm or not profile.supports_vision:
            reason = (
                "Skipped via --skip-vlm"
                if skip_vlm
                else f"Skipped: profile '{profile.name}' supports_vision=False"
            )
            store.record_step(
                "visual_qa",
                status="skipped",
                notes=reason,
            )
            store.append_turn(
                ConversationTurn(
                    stage="visual_qa",
                    role="vlm",
                    model_tier=profile.name,
                    prompt_summary=reason,
                )
            )
            store.mark_stage_completed("visual_qa")
            return None, qa_report

        await self.blender.start()
        current_qa = qa_report
        last_critique: VisualCritique | None = None
        visual_repairs = 0
        last_visual_feedback: str | None = None

        while True:
            step_idx, _step_dir = store.next_step_dir(f"visual_qa_{visual_repairs}")
            render_dir = store.renders_dir / f"visual_qa_{visual_repairs}"
            render_dir.mkdir(parents=True, exist_ok=True)
            render_res = await self.blender.call(
                "render_multiview",
                {
                    "out_dir": str(render_dir),
                    "resolution": 512,
                    "include_wireframe": True,
                    "include_macro": True,
                },
            )
            uv_res: dict[str, Any] | None = None
            try:
                uv_res = await self.blender.call(
                    "export_uv_layout",
                    {"out_path": str(render_dir / "uv_layout.png")},
                )
            except Exception:
                uv_res = None

            view_paths = {
                str(k): Path(v) for k, v in (render_res.get("views") or {}).items()
            }
            uv_layout_path: Path | None = None
            if uv_res and uv_res.get("uv_layout_path"):
                candidate_uv = Path(uv_res["uv_layout_path"])
                if candidate_uv.is_file():
                    uv_layout_path = candidate_uv

            sheet_path = stitch_contact_sheet(
                view_paths,
                store.run_dir / "contact_sheet.png",
            )

            async with self.gpu_lease.acquire(
                owner="vlm_critique",
                min_free_vram_mb=profile.min_free_vram_mb,
            ) as lease:
                if profile.vlm_backend == "d1_omni":
                    last_critique, jev_decision = await self.vlm_reviewer.critique_renders_d1_omni(
                        spec,
                        sheet_path,
                        d1_omni_python=self.config.d1_omni_python,
                        weights_dir=self.config.d1_omni_weights_dir,
                        threshold=self.config.d1_omni_threshold,
                        tau_low=self.config.d1_omni_tau_low,
                        tau_high=self.config.d1_omni_tau_high,
                        max_disagreement=self.config.d1_omni_max_disagreement,
                    )
                    # Jev selective abstention: escalate ONLY ambiguous assets to Tier-2 VLM if configured
                    if jev_decision == "abstain" and profile.vlm_fallback_model:
                        fallback_profile = profile.model_copy(
                            update={
                                "vlm_model": profile.vlm_fallback_model,
                                "vlm_mmproj": profile.vlm_fallback_mmproj,
                                "min_free_vram_mb": max(profile.min_free_vram_mb, 2800),
                            }
                        )
                        await self._start_llm_for_profile(fallback_profile, role="vlm")
                        try:
                            last_critique = await self.vlm_reviewer.critique_renders(
                                self.llm_client,
                                spec,
                                sheet_path,
                                current_qa,
                                uv_layout_path=uv_layout_path,
                            )
                        finally:
                            await self.llm_client.stop_model()
                else:
                    await self._start_llm_for_profile(profile, role="vlm")
                    try:
                        last_critique = await self.vlm_reviewer.critique_renders(
                            self.llm_client,
                            spec,
                            sheet_path,
                            current_qa,
                            uv_layout_path=uv_layout_path,
                        )
                    finally:
                        await self.llm_client.stop_model()

            self._log_llm_turn(
                store=store,
                stage="visual_qa",
                role="vlm",
                profile=profile,
                prompt_summary=(
                    f"VLM critique passed={last_critique.passed}, "
                    f"score={last_critique.overall_score}, defects={len(last_critique.defects)}"
                ),
                payload=last_critique.model_dump(),
                qa_before=current_qa.score,
                vram_peak_mb=lease.vram_used_mb,
                model_override=profile.vlm_model or profile.model,
            )

            store.record_step(
                "visual_qa",
                status="completed",
                qa_score=float(last_critique.overall_score),
                notes=f"passed={last_critique.passed}, defects={len(last_critique.defects)}",
                artifacts={"contact_sheet": str(sheet_path)},
                step_index=step_idx,
            )

            if last_critique.passed or visual_repairs >= self.config.max_visual_qa_repairs:
                break

            summary = await self.blender.call("get_scene_summary", {})
            action, vram_used = await self._request_repair_action(
                self._build_visual_repair_messages(
                    spec,
                    last_critique,
                    current_qa,
                    summary,
                    visual_repairs + 1,
                    allow_exec_bpy=profile.allow_exec_bpy,
                    last_feedback=last_visual_feedback,
                ),
                profile=profile,
                owner="visual_repair_llm",
            )
            self._log_llm_turn(
                store=store,
                stage="visual_qa",
                role="assistant",
                profile=profile,
                prompt_summary=f"Visual repair {visual_repairs + 1}: {action.thought[:140]}",
                payload=action.model_dump(),
                vram_peak_mb=vram_used,
            )
            visual_repairs += 1
            if action.action_type == "finish":
                break

            ok, err_msg = await self._apply_agent_action(
                action,
                store=store,
                allow_exec_bpy=profile.allow_exec_bpy,
            )
            store.append_turn(
                ConversationTurn(
                    stage="visual_qa",
                    role="tool",
                    model_tier=profile.name,
                    model_id=action.op_name or action.action_type,
                    prompt_summary=(
                        f"Applied visual repair {visual_repairs}"
                        if ok
                        else f"Visual repair {visual_repairs} failed: {err_msg}"
                    ),
                    payload={"ok": ok, "error": err_msg},
                )
            )
            if not ok:
                last_visual_feedback = (
                    f"Previous visual repair ({action.action_type}, op={action.op_name}) FAILED: {err_msg}. "
                    "Do NOT repeat that failing call; prefer Tier-1 typed ops."
                )
                continue

            cand_ckpt = store.checkpoint_path(f"stage5_visual_repair_{visual_repairs}")
            await self.blender.save_checkpoint(cand_ckpt)
            new_qa = await self._run_validate_qa(spec, rig=rig)
            prev_best = store.manifest.best_qa_score
            improved = store.record_qa(new_qa.score, cand_ckpt)

            if prev_best is not None and new_qa.score < prev_best:
                if store.best_blend_path is not None:
                    await self.blender.load_checkpoint(store.best_blend_path)
                last_visual_feedback = (
                    f"Previous visual repair ({action.action_type}, op={action.op_name}) WORSENED GeoQA "
                    f"({new_qa.score:.1f} < {prev_best:.1f}) and was rolled back."
                )
            elif improved or new_qa.score >= current_qa.score:
                current_qa = new_qa
                last_visual_feedback = (
                    f"Previous visual repair ({action.action_type}, op={action.op_name}) succeeded "
                    f"(GeoQA={new_qa.score:.1f})."
                )

        store.mark_stage_completed("visual_qa")
        return last_critique, current_qa

    # ------------------------------------------------------------------
    # Stage 6: Export & Manifest Finalization
    # ------------------------------------------------------------------

    async def _stage_export(
        self,
        *,
        store: RunStore,
        spec: AssetSpec,
        qa_report: QaReport | None,
        critique: VisualCritique | None,
        skip_vlm: bool,
        rig: bool,
    ) -> dict[str, str]:
        await self.blender.start()
        if store.best_blend_path is not None and store.best_blend_path.exists():
            await self.blender.load_checkpoint(store.best_blend_path)

        exports: dict[str, str] = {}
        stem = _safe_stem(spec.name)
        include_armature = bool(rig)

        for fmt in spec.export_formats:
            ext = fmt.strip().lower().lstrip(".") or "glb"
            out_path = store.exports_dir / f"{stem}.{ext}"
            res = await self.blender.call(
                "export_asset",
                {
                    "out_path": str(out_path),
                    "format": ext,
                    "target_engine": spec.target_engine,
                    "include_armature": include_armature,
                    "include_lods": spec.generate_lods,
                },
            )
            exports[ext] = str(
                (res or {}).get("export_path") or (res or {}).get("out_path") or out_path
            )

        geo_ok = qa_report.passed if qa_report is not None else False
        vlm_ok = True if skip_vlm else (critique.passed if critique is not None else False)
        final_status = "completed" if (geo_ok and vlm_ok) else "degraded"

        store.record_step(
            "export",
            status="completed",
            checkpoint_path=store.best_blend_path,
            qa_score=qa_report.score if qa_report is not None else None,
            notes=f"status={final_status}, formats={list(exports.keys())}",
            artifacts=exports,
        )
        store.append_turn(
            ConversationTurn(
                stage="export",
                role="tool",
                prompt_summary=f"Exported {list(exports.keys())} with status={final_status}",
                payload=exports,
                qa_score_after=qa_report.score if qa_report is not None else None,
            )
        )
        store.mark_stage_completed("export")
        store.finalize(status=final_status, exports=exports)
        return exports

    # ------------------------------------------------------------------
    # Action, LLM, Img23D, and persistence helpers
    # ------------------------------------------------------------------

    async def _start_llm_for_profile(
        self,
        profile: ModelProfile,
        *,
        role: Literal["coder", "vlm"],
    ) -> None:
        if hasattr(self.llm_client, "start_profile"):
            await self.llm_client.start_profile(profile, role=role)
            return
        model_path = (profile.vlm_model or profile.model) if role == "vlm" else profile.model
        mmproj = (
            Path(profile.vlm_mmproj)
            if role == "vlm" and profile.vlm_mmproj and str(profile.vlm_mmproj).strip()
            else None
        )
        await self.llm_client.start_model(
            model_path,
            mmproj_path=mmproj,
            ctx_size=profile.ctx_size,
            ngl=profile.ngl,
        )

    async def _invoke_img23d(
        self,
        *,
        image_path: Path,
        out_dir: Path,
        backend: str,
        delight: bool,
        bare_first: bool,
        octree_res: int = 256,
        stylize_input: str = "none",
    ) -> Any:
        kwargs: dict[str, Any] = {
            "image_path": image_path,
            "out_dir": out_dir,
            "backend": backend,
            "delight": delight,
            "bare_first": bare_first,
            "octree_res": octree_res,
            "stylize_input": stylize_input,
        }
        try:
            sig = inspect.signature(self.img23d.generate)
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if not accepts_var_kw:
                kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
        except (TypeError, ValueError):
            pass
        return await self.img23d.generate(**kwargs)

    def _log_llm_turn(
        self,
        *,
        store: RunStore,
        stage: str,
        role: Literal["assistant", "vlm"],
        profile: ModelProfile,
        prompt_summary: str,
        payload: dict[str, Any],
        qa_before: float | None = None,
        qa_after: float | None = None,
        vram_peak_mb: int | None = None,
        model_override: str | None = None,
    ) -> None:
        meta = getattr(self.llm_client, "last_call_meta", None) or {}
        merged_payload = dict(payload)
        if meta:
            merged_payload["_llm_meta"] = meta
        store.append_turn(
            ConversationTurn(
                stage=stage,
                role=role,
                model_tier=profile.name,
                model_id=model_override or meta.get("model") or profile.model,
                prompt_summary=prompt_summary,
                payload=merged_payload,
                qa_score_before=qa_before,
                qa_score_after=qa_after,
                vram_peak_mb=vram_peak_mb,
                elapsed_s=meta.get("elapsed_s"),
            )
        )

    async def _request_repair_action(
        self,
        messages: list[dict[str, Any]],
        *,
        profile: ModelProfile,
        owner: str,
    ) -> tuple[AgentAction, int]:
        async with self.gpu_lease.acquire(
            owner=owner,
            min_free_vram_mb=profile.min_free_vram_mb,
        ) as lease:
            await self._start_llm_for_profile(profile, role="coder")
            try:
                action = await self.llm_client.chat_json(messages, AgentAction)
                return action, lease.vram_used_mb
            finally:
                await self.llm_client.stop_model()

    async def _apply_agent_action(
        self,
        action: AgentAction,
        *,
        store: RunStore | None = None,
        allow_exec_bpy: bool = True,
    ) -> tuple[bool, str | None]:
        if action.action_type == "tier1_op":
            if not action.op_name:
                return False, "tier1_op missing op_name"
            try:
                await self.blender.call(action.op_name, action.op_params or {})
                return True, None
            except Exception as exc:
                return False, str(exc)

        if action.action_type == "exec_bpy":
            if not allow_exec_bpy:
                return (
                    False,
                    "exec_bpy is disabled on this model tier (allow_exec_bpy=False). "
                    "Use action_type='tier1_op' or action_type='finish' instead.",
                )
            if not action.bpy_code:
                return False, "exec_bpy missing bpy_code"
            if store is not None:
                script_idx = len(list(store.tmp_scripts_dir.glob("*.py"))) + 1
                (store.tmp_scripts_dir / f"exec_{script_idx:03d}.py").write_text(
                    action.bpy_code,
                    encoding="utf-8",
                )
            try:
                res = await self.blender.call("exec_bpy", {"code": action.bpy_code})
            except Exception as exc:
                return False, str(exc)
            if isinstance(res, dict) and res.get("ok") is False:
                err_msg = str(
                    res.get("message")
                    or res.get("traceback")
                    or res.get("error_type")
                    or "exec_bpy failed"
                )
                return False, err_msg
            return True, None

        return True, None

    async def _cleanup_resources(self) -> None:
        try:
            await self.llm_client.stop_model()
        finally:
            await self.blender.stop()

    @staticmethod
    def _save_run_options(store: RunStore, options: dict[str, Any]) -> None:
        (store.run_dir / "run_options.json").write_text(
            json.dumps(options, indent=2),
            encoding="utf-8",
        )

    @staticmethod
    def _load_run_options(store: RunStore) -> dict[str, Any]:
        path = store.run_dir / "run_options.json"
        if not path.is_file():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _apply_cli_overrides(
        spec: AssetSpec,
        *,
        prompt: str,
        image_path: Path | None,
        engine: str | None,
        poly_budget: int | None,
        bare_first: bool,
        rig: bool,
        export_formats: list[str] | None,
    ) -> AssetSpec:
        updates: dict[str, Any] = {"prompt": prompt, "bare_first": bare_first}
        if image_path is not None and spec.pipeline_route == "procedural_bpy":
            updates["pipeline_route"] = "img23d"
        if engine is not None:
            updates["target_engine"] = engine
        if poly_budget is not None:
            updates["poly_budget_tris"] = poly_budget
        if rig:
            updates["asset_type"] = "character_rigged"
        if export_formats:
            updates["export_formats"] = list(export_formats)
        updated = spec.model_copy(update=updates)
        norm_dims = _normalize_dimensions_m(
            updated.dimensions_m,
            is_character=_is_character_spec(updated),
        )
        if norm_dims != updated.dimensions_m:
            updated = updated.model_copy(update={"dimensions_m": norm_dims})
        return updated

    @staticmethod
    def _build_plan_messages(
        *,
        prompt: str,
        image_path: Path | None,
        target_engine: str,
        poly_budget: int,
        bare_first: bool,
        rig: bool,
        export_formats: list[str],
    ) -> list[dict[str, Any]]:
        route_hint = (
            "img23d (input reference image provided)"
            if image_path is not None
            else "procedural_bpy (text-only generation)"
        )
        user_text = (
            f"Prompt: {prompt}\n"
            f"Preferred route: {route_hint}\n"
            f"Target engine: {target_engine}\n"
            f"Poly budget tris: {poly_budget}\n"
            f"Bare-first base pass: {bare_first}\n"
            f"Rig humanoid: {rig}\n"
            f"Export formats: {export_formats}\n"
            "Use Blender Z-up dimensions_m = [width_x_m, depth_y_m, height_z_m] "
            "(height is ALWAYS index 2, e.g. [0.60, 0.45, 1.75] for a standing character).\n"
            "Emit a valid AssetSpec JSON."
        )
        return [
            {"role": "system", "content": _PLAN_SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ]

    @staticmethod
    def _build_modeling_messages(
        *,
        spec: AssetSpec,
        scene_summary: dict[str, Any],
        step: int,
        max_steps: int,
        last_error: str | None,
        allow_exec_bpy: bool = True,
    ) -> list[dict[str, Any]]:
        err_note = f"\nPrevious action error (fix this): {last_error}" if last_error else ""
        sys_prompt = (
            _MODELER_SYSTEM_PROMPT_FULL if allow_exec_bpy else _MODELER_SYSTEM_PROMPT_TIER1_ONLY
        )
        user_text = (
            f"AssetSpec: {_compact_json(spec.model_dump())}\n"
            f"Step {step + 1}/{max_steps}\n"
            f"SceneSummary: {_compact_json(scene_summary)}{err_note}\n"
            "Emit next AgentAction JSON."
        )
        return [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_text},
        ]

    @staticmethod
    def _build_geo_repair_messages(
        spec: AssetSpec,
        qa: QaReport,
        scene_summary: dict[str, Any],
        attempt: int,
        *,
        allow_exec_bpy: bool = True,
        last_feedback: str | None = None,
    ) -> list[dict[str, Any]]:
        sys_prompt = (
            _MODELER_SYSTEM_PROMPT_FULL if allow_exec_bpy else _MODELER_SYSTEM_PROMPT_TIER1_ONLY
        )
        feedback_note = f"\nPrevious repair feedback: {last_feedback}" if last_feedback else ""
        routing_table = (
            "Violation -> Tier-1 Op routing:\n"
            f"- triangle_count > budget -> tier1_op \"retopo_mesh\" {{\"mode\": \"decimate\", \"target_tris\": {spec.poly_budget_tris}}}\n"
            f"- unapplied_transforms / dimensions / pivot -> tier1_op \"normalize_transform_pivot\" {{\"pivot_mode\": \"{spec.pivot_mode}\"}}\n"
            "- flipped_normals / degenerate / duplicate_verts / non_manifold -> tier1_op \"cleanup_mesh\" {}\n"
            "- missing_uv / uv_overlap / out_of_bounds_uv -> tier1_op \"unwrap_pack_uvs\" {}"
        )
        user_text = (
            f"Asset: {spec.name} | Poly budget: {spec.poly_budget_tris} | Watertight: {spec.require_watertight}\n"
            f"GeoQA Repair Attempt {attempt} | Score: {qa.score:.1f}/100\n"
            f"Violations: {_compact_json(qa.violations)}\n"
            f"SceneSummary: {_compact_json(scene_summary)}{feedback_note}\n"
            f"{routing_table}\n"
            "Prefer Tier-1 typed ops over raw bpy.ops.mesh.* calls.\n"
            "Emit ONE AgentAction JSON to fix the geometric QA violations without breaking topology."
        )
        return [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_text},
        ]

    @staticmethod
    def _build_visual_repair_messages(
        spec: AssetSpec,
        critique: VisualCritique,
        qa: QaReport,
        scene_summary: dict[str, Any],
        attempt: int,
        *,
        allow_exec_bpy: bool = True,
        last_feedback: str | None = None,
    ) -> list[dict[str, Any]]:
        sys_prompt = (
            _MODELER_SYSTEM_PROMPT_FULL if allow_exec_bpy else _MODELER_SYSTEM_PROMPT_TIER1_ONLY
        )
        defects_data = [d.model_dump() for d in critique.defects[:6]]
        feedback_note = f"\nPrevious repair feedback: {last_feedback}" if last_feedback else ""
        user_text = (
            f"Asset: {spec.name} | Visual Repair Attempt {attempt} | VLM Score: {critique.overall_score}/100\n"
            f"Summary: {critique.summary}\n"
            f"Defects: {_compact_json(defects_data)}\n"
            f"Current GeoQA Score: {qa.score:.1f}/100\n"
            f"SceneSummary: {_compact_json(scene_summary)}{feedback_note}\n"
            "Prefer Tier-1 typed ops (retopo_mesh, cleanup_mesh, unwrap_pack_uvs, normalize_transform_pivot) "
            "over raw bpy.ops.mesh.* calls.\n"
            "Emit ONE AgentAction JSON to fix the visual defects while preserving GeoQA compliance."
        )
        return [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_text},
        ]
