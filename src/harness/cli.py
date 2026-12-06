"""Typer CLI entrypoints for the 3D asset production harness."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
import typer

from harness.benchmark import BenchmarkRunner
from harness.config import HarnessConfig, ModelProfile, load_config
from harness.gpu_lease import query_system_ram_mb, query_vram_mb
from harness.pipeline import ProductionPipeline

app = typer.Typer(
    name="harness",
    help="Deterministic 6 GB VRAM 3D asset production harness (Blender + llama.cpp + Img23D).",
    no_args_is_help=True,
)
console = Console()


def _parse_formats(formats: list[str]) -> list[str]:
    parsed: list[str] = []
    for item in formats:
        for part in item.split(","):
            cleaned = part.strip().lower().lstrip(".")
            if cleaned and cleaned not in parsed:
                parsed.append(cleaned)
    return parsed or ["glb"]


def _probe_exe_version(exe_path: Path, args: list[str]) -> str | None:
    if not exe_path.is_file():
        return None
    try:
        proc = subprocess.run(
            [str(exe_path), *args],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        out = (proc.stdout or proc.stderr or "").strip()
        return out.splitlines()[0] if out else f"exit={proc.returncode}"
    except Exception as exc:
        return f"error: {exc}"


def _format_gb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 ** 3):.2f} GB"


def _add_path_row(table: Table, label: str, path: Path, detail: str = "") -> bool:
    exists = path.exists()
    status = "[green]OK[/green]" if exists else "[red]MISSING[/red]"
    extra = detail
    if exists and path.is_file() and not extra:
        extra = f"{path.stat().st_size / (1024 ** 2):.1f} MB"
    table.add_row(label, status, str(path), extra)
    return exists


def _add_dir_row(table: Table, label: str, path: Path) -> None:
    if path.exists():
        status = "[green]OK[/green]"
        detail = "directory"
    else:
        status = "[yellow]WILL_CREATE[/yellow]"
        detail = "created on run"
    table.add_row(label, status, str(path), detail)


def _format_profile_status(profile: ModelProfile) -> tuple[str, str, str]:
    if profile.backend == "ollama":
        status = "[green]OLLAMA[/green]"
        location = profile.model
    else:
        model_path = Path(profile.model)
        vlm_ok = True
        if profile.supports_vision and profile.vlm_model:
            vlm_ok = Path(profile.vlm_model).is_file()
        mmproj_ok = True
        if profile.supports_vision and profile.vlm_mmproj and str(profile.vlm_mmproj).strip():
            mmproj_ok = Path(profile.vlm_mmproj).is_file()
        ok = model_path.is_file() and vlm_ok and mmproj_ok
        status = "[green]OK[/green]" if ok else "[red]MISSING[/red]"
        location = profile.model

    details = (
        f"backend={profile.backend}, ctx={profile.ctx_size}, ngl={profile.ngl}, "
        f"vision={profile.supports_vision}, exec_bpy={profile.allow_exec_bpy}"
    )
    return status, location, details


def _render_run_summary(
    result: Any,
    artifacts_dir: Path | None = None,
    conversations_dir: Path | None = None,
) -> None:
    table = Table(title="Production Run Summary", show_header=True)
    table.add_column("Field", style="bold cyan")
    table.add_column("Value")

    if isinstance(result, dict):
        run_id = result.get("run_id", "")
        status = result.get("status", "")
        stage = result.get("current_stage", result.get("last_completed_stage", ""))
        geo_score = result.get("best_qa_score")
        vlm_score = result.get("vlm_score")
        exports = result.get("exported_files") or result.get("exports") or []
        run_dir = result.get("run_dir", "")
        conv_root = result.get("conversations_dir", "")
    else:
        run_id = getattr(result, "run_id", "")
        status = getattr(result, "status", "")
        stage = getattr(result, "current_stage", getattr(result, "last_completed_stage", ""))
        geo_score = getattr(result, "best_qa_score", None)
        vlm_score = getattr(result, "vlm_score", None)
        exports = getattr(result, "exported_files", None) or getattr(result, "exports", [])
        run_dir = getattr(result, "run_dir", "") or (
            str(artifacts_dir / str(run_id)) if artifacts_dir and run_id else ""
        )
        conv_root = getattr(result, "conversations_dir", None) or (
            str(conversations_dir) if conversations_dir else ""
        )

    if isinstance(exports, dict):
        exports_display = "\n".join(f"{k}: {v}" for k, v in exports.items()) if exports else "none"
    elif exports:
        exports_display = "\n".join(str(p) for p in exports)
    else:
        exports_display = "none"

    status_style = "green" if status == "completed" else "yellow"
    table.add_row("Run ID", str(run_id))
    table.add_row("Status", f"[{status_style}]{status}[/{status_style}]")
    table.add_row("Last Stage", str(stage))
    if geo_score is not None:
        table.add_row("Best GeoQA Score", f"{float(geo_score):.1f} / 100")
    if vlm_score is not None:
        table.add_row("VLM Critique Score", f"{vlm_score} / 100")
    table.add_row("Exports", exports_display)
    if run_dir:
        table.add_row("Artifacts Dir", str(run_dir))
    if conv_root and run_id:
        table.add_row("Conversations Dir", str(Path(str(conv_root)) / str(run_id)))

    console.print(table)


def _render_benchmark_report(report: Any, results_dir: Path) -> None:
    table = Table(
        title=f"Benchmark Report: {report.bench_id} (tier={report.model_tier})",
        show_header=True,
    )
    table.add_column("Case ID", style="bold cyan")
    table.add_column("Split")
    table.add_column("Status")
    table.add_column("QA (Delta)", justify="right")
    table.add_column("VLM", justify="right")
    table.add_column("Repairs", justify="right")
    table.add_column("Rollbacks", justify="right")
    table.add_column("Retries/Fail", justify="right")
    table.add_column("Active (s)", justify="right")
    table.add_column("VRAM / Temp", justify="right")

    for case in report.cases:
        manifest_tag = f" ({case.manifest_status})" if case.manifest_status else ""
        status_str = (
            f"[green]PASS[/green]{manifest_tag}"
            if case.passed
            else f"[red]FAIL[/red]{manifest_tag}"
        )
        if case.qa_delta is not None:
            sign = "+" if case.qa_delta >= 0 else ""
            qa_str = f"{case.qa_score:.1f} ({sign}{case.qa_delta:.1f})"
        else:
            qa_str = f"{case.qa_score:.1f}"
        if case.vlm_score is not None or case.vlm_passed is not None:
            score_part = str(case.vlm_score) if case.vlm_score is not None else "-"
            if case.vlm_passed is True:
                vlm_str = f"{score_part} (PASS)"
            elif case.vlm_passed is False:
                vlm_str = f"{score_part} (FAIL)"
            else:
                vlm_str = score_part
        else:
            vlm_str = "-"
        temp_str = f"{case.peak_gpu_temp_c}C" if case.peak_gpu_temp_c is not None else "-"
        table.add_row(
            case.case_id,
            case.split,
            status_str,
            qa_str,
            vlm_str,
            str(case.repair_attempts),
            str(case.rollbacks),
            f"{case.llm_retries} / {case.tool_failures}",
            f"{case.active_elapsed_s:.2f}",
            f"{case.peak_vram_mb} MB / {temp_str}",
        )

    console.print(table)
    avg_vlm = f"{report.avg_vlm_score:.2f}" if report.avg_vlm_score is not None else "-"
    console.print(
        f"Pass rate: {report.pass_rate * 100:.1f}% | Avg QA: {report.avg_qa_score:.2f} | "
        f"Avg VLM: {avg_vlm} | Retries: {report.total_llm_retries} | "
        f"Tool failures: {report.total_tool_failures} | "
        f"Results: {results_dir / f'{report.bench_id}.json'}"
    )


@app.command()
def doctor(
    config_path: Path | None = typer.Option(None, "--config", help="Path to harness.toml"),
    probe_versions: bool = typer.Option(
        False,
        "--probe-versions",
        help="Invoke --version on Blender and llama-server executables.",
    ),
) -> None:
    """Inspect local Blender, llama-server, GGUF/model tiers, Img23D venv, VRAM, RAM, and disks."""
    cfg: HarnessConfig = load_config(config_path)
    table = Table(title="Harness Environment Doctor", show_header=True)
    table.add_column("Component", style="bold cyan", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Location / Value")
    table.add_column("Details")

    all_ok = True

    blender_detail = ""
    if probe_versions and cfg.blender_exe.is_file():
        blender_detail = _probe_exe_version(cfg.blender_exe, ["--version"]) or ""
    all_ok &= _add_path_row(table, "Blender 4.3.2", cfg.blender_exe, blender_detail)

    llama_detail = ""
    if probe_versions and cfg.llama_server_exe.is_file():
        llama_detail = _probe_exe_version(cfg.llama_server_exe, ["--version"]) or ""
    all_ok &= _add_path_row(table, "llama-server.exe", cfg.llama_server_exe, llama_detail)

    all_ok &= _add_path_row(table, "Coder GGUF", cfg.coder_model)
    all_ok &= _add_path_row(table, "VLM GGUF", cfg.vlm_model)
    all_ok &= _add_path_row(table, "VLM mmproj", cfg.vlm_mmproj)
    all_ok &= _add_path_row(table, "Img23D Python (.venv)", cfg.img23d_python)
    all_ok &= _add_path_row(table, "Img23D Repo", cfg.img23d_repo_root)

    if cfg.models:
        for tier_name, profile in sorted(cfg.models.items()):
            p_status, p_loc, p_details = _format_profile_status(profile)
            default_tag = " (default)" if tier_name == cfg.default_model_tier else ""
            table.add_row(f"Model Tier: {tier_name}{default_tag}", p_status, p_loc, p_details)
    else:
        fallback = cfg.resolve_model_profile(None)
        p_status, p_loc, p_details = _format_profile_status(fallback)
        table.add_row("Model Tier: fallback", p_status, p_loc, p_details)

    _add_dir_row(table, "Conversations Dir", cfg.conversations_dir)
    _add_dir_row(table, "Scratch Dir", cfg.scratch_dir)
    _add_dir_row(table, "Benchmarks Dir", cfg.benchmarks_dir)

    stylizer_cfg = cfg.stylizer
    has_external = bool(stylizer_cfg.external_cmd and stylizer_cfg.external_cmd.strip())
    has_local = bool(stylizer_cfg.local_model_dir and Path(stylizer_cfg.local_model_dir).exists())
    if stylizer_cfg.pixar_backend == "external_cmd" and has_external:
        stylizer_status = "[green]OK[/green]"
        stylizer_loc = str(stylizer_cfg.external_cmd)
    elif stylizer_cfg.pixar_backend == "local_diffusers" and has_local:
        stylizer_status = "[green]OK[/green]"
        stylizer_loc = str(stylizer_cfg.local_model_dir)
    elif stylizer_cfg.fallback_to_clean_studio:
        stylizer_status = "[yellow]FALLBACK[/yellow]"
        stylizer_loc = f"pixar_backend={stylizer_cfg.pixar_backend} (unconfigured -> clean_studio)"
    else:
        stylizer_status = "[red]UNCONFIGURED[/red]"
        stylizer_loc = f"pixar_backend={stylizer_cfg.pixar_backend}"
    table.add_row(
        "Stylizer",
        stylizer_status,
        stylizer_loc,
        f"fallback_to_clean_studio={stylizer_cfg.fallback_to_clean_studio}, min_vram={stylizer_cfg.min_free_vram_mb} MB",
    )

    try:
        total_vram, used_vram, free_vram = query_vram_mb()
        vram_ok = total_vram > 0
        table.add_row(
            "GPU VRAM (nvidia-smi)",
            "[green]OK[/green]" if vram_ok else "[red]UNAVAILABLE[/red]",
            f"{free_vram} MB free / {total_vram} MB total",
            f"used={used_vram} MB, budget={cfg.vram_budget_mb} MB",
        )
    except Exception as exc:
        all_ok = False
        table.add_row("GPU VRAM (nvidia-smi)", "[red]ERROR[/red]", str(exc), "")

    try:
        total_ram, free_ram = query_system_ram_mb()
        table.add_row(
            "System RAM",
            "[green]OK[/green]" if total_ram > 0 else "[yellow]UNKNOWN[/yellow]",
            f"{free_ram} MB free / {total_ram} MB total",
            "",
        )
    except Exception as exc:
        table.add_row("System RAM", "[yellow]WARN[/yellow]", str(exc), "")

    for drive in ("C:\\", "F:\\"):
        try:
            usage = shutil.disk_usage(drive)
            free_gb = usage.free / (1024 ** 3)
            status = "[green]OK[/green]" if free_gb >= 5.0 else "[yellow]LOW[/yellow]"
            table.add_row(
                f"Disk {drive}",
                status,
                f"{_format_gb(usage.free)} free",
                f"total={_format_gb(usage.total)}",
            )
        except OSError as exc:
            table.add_row(f"Disk {drive}", "[yellow]MISSING[/yellow]", str(exc), "")

    console.print(table)
    if not all_ok:
        raise typer.Exit(code=1)


@app.command()
def generate(
    prompt: str = typer.Argument(..., help="Natural language description of the 3D asset."),
    engine: str | None = typer.Option(
        None,
        "--engine",
        help="Target engine convention: gltf_opengl | unreal_dx | unity | godot",
    ),
    poly_budget: int = typer.Option(15000, "--poly-budget", min=100, help="Target triangle budget."),
    model_tier: str | None = typer.Option(
        None,
        "--model-tier",
        help="Model tier from harness.toml: low | high",
    ),
    skip_vlm: bool = typer.Option(False, "--skip-vlm", help="Skip multi-view VLM visual critique."),
    rig: bool = typer.Option(False, "--rig", help="Run automatic humanoid rigging pass."),
    export_format: list[str] = typer.Option(
        ["glb"],
        "--format",
        "-f",
        help="Export format(s): glb, fbx, usd.",
    ),
    config_path: Path | None = typer.Option(None, "--config", help="Path to harness.toml"),
) -> None:
    """Generate a production-ready 3D asset from a text prompt."""
    cfg = load_config(config_path)
    pipeline = ProductionPipeline(cfg)
    formats = _parse_formats(export_format)
    result = asyncio.run(
        pipeline.run_generate(
            prompt=prompt,
            engine=engine,
            poly_budget=poly_budget,
            skip_vlm=skip_vlm,
            rig=rig,
            export_formats=formats,
            model_tier=model_tier,
        )
    )
    _render_run_summary(
        result,
        artifacts_dir=cfg.artifacts_dir,
        conversations_dir=cfg.conversations_dir,
    )


@app.command()
def img23d(
    image_path: Path = typer.Argument(..., help="Input reference image path."),
    prompt: str = typer.Option("", "--prompt", help="Optional text prompt describing the asset."),
    backend: str | None = typer.Option(
        None,
        "--backend",
        help="Image-to-3D backend: hunyuan2mini_paint | hunyuan2mini | triposr",
    ),
    detail_backend: str | None = typer.Option(
        None,
        "--detail-backend",
        help="Optional secondary Img23D backend (e.g. triposr + hunyuan2mini_paint).",
    ),
    bare_first: bool = typer.Option(
        True,
        "--bare-first/--no-bare-first",
        help="Generate bare base mesh first with neutral base color if untextured.",
    ),
    delight: bool = typer.Option(False, "--delight", help="Enable albedo / input delighting pass."),
    octree_res: str = typer.Option(
        "auto",
        "--octree-res",
        help="Hunyuan3D octree resolution: auto | 256 | 384",
    ),
    stylize_input: str = typer.Option(
        "none",
        "--stylize-input",
        help="Input stylization mode: none | clean_studio | pixar",
    ),
    engine: str | None = typer.Option(
        None,
        "--engine",
        help="Target engine convention: gltf_opengl | unreal_dx | unity | godot",
    ),
    poly_budget: int = typer.Option(15000, "--poly-budget", min=100, help="Target triangle budget."),
    model_tier: str | None = typer.Option(
        None,
        "--model-tier",
        help="Model tier from harness.toml: low | high",
    ),
    skip_vlm: bool = typer.Option(False, "--skip-vlm", help="Skip multi-view VLM visual critique."),
    rig: bool = typer.Option(False, "--rig", help="Run automatic humanoid rigging pass."),
    export_format: list[str] = typer.Option(
        ["glb"],
        "--format",
        "-f",
        help="Export format(s): glb, fbx, usd.",
    ),
    config_path: Path | None = typer.Option(None, "--config", help="Path to harness.toml"),
) -> None:
    """Generate a production-ready 3D asset from a single image."""
    if not image_path.is_file():
        console.print(f"[red]Image not found:[/red] {image_path}")
        raise typer.Exit(code=2)
    if octree_res.strip().lower() not in {"auto", "256", "384"}:
        raise typer.BadParameter("Expected one of: auto, 256, 384", param_hint="--octree-res")
    if stylize_input not in {"none", "clean_studio", "pixar"}:
        raise typer.BadParameter(
            "Expected one of: none, clean_studio, pixar",
            param_hint="--stylize-input",
        )
    cfg = load_config(config_path)
    pipeline = ProductionPipeline(cfg)
    formats = _parse_formats(export_format)
    result = asyncio.run(
        pipeline.run_img23d(
            image_path=image_path,
            prompt=prompt,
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
            export_formats=formats,
            model_tier=model_tier,
        )
    )
    _render_run_summary(
        result,
        artifacts_dir=cfg.artifacts_dir,
        conversations_dir=cfg.conversations_dir,
    )


@app.command()
def qa(
    mesh_or_blend_path: Path = typer.Argument(..., help="Path to a .blend or mesh file (.glb/.fbx/.obj/.ply)."),
    poly_budget: int = typer.Option(15000, "--poly-budget", min=100, help="Triangle budget threshold."),
    watertight: bool = typer.Option(
        True,
        "--watertight/--no-watertight",
        help="Require watertight manifold geometry.",
    ),
    out_dir: Path | None = typer.Option(None, "--out-dir", help="Output directory for renders and sheet."),
    config_path: Path | None = typer.Option(None, "--config", help="Path to harness.toml"),
) -> None:
    """Run standalone Blender geometric QA and render a multi-view contact sheet."""
    if not mesh_or_blend_path.is_file():
        console.print(f"[red]Asset not found:[/red] {mesh_or_blend_path}")
        raise typer.Exit(code=2)

    cfg = load_config(config_path)
    pipeline = ProductionPipeline(cfg)
    result = asyncio.run(
        pipeline.run_qa_only(
            mesh_or_blend_path,
            poly_budget=poly_budget,
            require_watertight=watertight,
            out_dir=out_dir,
        )
    )
    report = result["qa_report"]
    sheet_path = result.get("contact_sheet_path")

    status_label = "[green]PASSED[/green]" if report.passed else "[red]FAILED[/red]"
    body = (
        f"Asset: {report.asset_name} | Objects: {report.object_count}\n"
        f"Score: {report.score:.1f}/100 | Tris: {report.topology.triangle_count} | "
        f"Non-manifold: {report.topology.non_manifold_edge_count}\n"
        f"Contact Sheet: {sheet_path or 'none'}"
    )
    if report.violations:
        body += "\nViolations:\n- " + "\n- ".join(report.violations)
    console.print(Panel(body, title=f"Geometric QA ({status_label})"))
    if not report.passed:
        raise typer.Exit(code=1)


@app.command()
def resume(
    run_id: str = typer.Argument(..., help="Run ID inside artifacts/ to resume."),
    model_tier: str | None = typer.Option(
        None,
        "--model-tier",
        help="Model tier override when resuming: low | high",
    ),
    skip_vlm: bool | None = typer.Option(
        None,
        "--skip-vlm/--no-skip-vlm",
        help="Optionally override VLM stage setting when resuming.",
    ),
    config_path: Path | None = typer.Option(None, "--config", help="Path to harness.toml"),
) -> None:
    """Resume an interrupted or incomplete production run."""
    cfg = load_config(config_path)
    pipeline = ProductionPipeline(cfg)
    result = asyncio.run(pipeline.resume_run(run_id, skip_vlm=skip_vlm, model_tier=model_tier))
    _render_run_summary(
        result,
        artifacts_dir=cfg.artifacts_dir,
        conversations_dir=cfg.conversations_dir,
    )


@app.command()
def bench(
    model_tier: str | None = typer.Option(
        None,
        "--model-tier",
        help="Model tier from harness.toml: low | high",
    ),
    case: list[str] | None = typer.Option(
        None,
        "--case",
        help="Optional specific benchmark case ID(s) to run.",
    ),
    split: list[str] | None = typer.Option(
        None,
        "--split",
        help="Optional benchmark split(s) to run: eval | holdout",
    ),
    img23d_backend: str | None = typer.Option(
        None,
        "--img23d-backend",
        help="Override Img23D backend for img23d benchmark cases.",
    ),
    skip_vlm: bool | None = typer.Option(
        None,
        "--skip-vlm/--no-skip-vlm",
        help="Override per-case skip_vlm setting.",
    ),
    cases_path: Path | None = typer.Option(
        None,
        "--cases-path",
        help="Optional custom benchmark cases.toml path.",
    ),
    config_path: Path | None = typer.Option(None, "--config", help="Path to harness.toml"),
) -> None:
    """Run the sequential evaluation benchmark suite and print a comparison scoreboard."""
    cfg = load_config(config_path)
    runner = BenchmarkRunner(cfg)
    try:
        report = asyncio.run(
            runner.run(
                model_tier=model_tier,
                case_ids=list(case) if case else None,
                splits=list(split) if split else None,
                img23d_backend_override=img23d_backend,
                skip_vlm=skip_vlm,
                cases_path=cases_path,
            )
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--split / --case") from exc
    _render_benchmark_report(report, cfg.benchmarks_dir / "results")


if __name__ == "__main__":
    app()
