"""Run artifact persistence, checkpoint tracking, and monotone QA gate."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import re
from typing import Literal
import uuid

from pydantic import BaseModel, Field

from harness.schemas import AssetSpec, ConversationTurn


RunStatus = Literal["running", "completed", "degraded", "failed"]
StepStatus = Literal["started", "completed", "failed", "skipped"]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_stage_name(stage: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", stage.strip()).strip("_")
    return cleaned or "stage"


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


class StepRecord(BaseModel):
    """Metadata for a single logged pipeline step."""

    step_index: int
    stage: str
    status: StepStatus = "completed"
    timestamp: str = Field(default_factory=_utc_now_iso)
    checkpoint_path: str | None = None
    qa_score: float | None = None
    notes: str | None = None
    artifacts: dict[str, str] = Field(default_factory=dict)


class RunManifest(BaseModel):
    """Persistent state and checkpoint index for a single production run."""

    run_id: str
    created_at: str = Field(default_factory=_utc_now_iso)
    updated_at: str = Field(default_factory=_utc_now_iso)
    status: RunStatus = "running"
    current_stage: str = "init"
    completed_stages: list[str] = Field(default_factory=list)
    step_counter: int = 0
    best_qa_score: float | None = None
    best_blend_path: str | None = None
    best_visual_blend_path: str | None = None
    best_visual_score: float | None = None
    failed_gates: list[str] = Field(default_factory=list)
    latest_blend_path: str | None = None
    exports: dict[str, str] = Field(default_factory=dict)
    steps: list[StepRecord] = Field(default_factory=list)
    error: str | None = None
    conversations_dir: str | None = None
    scratch_dir: str | None = None


class RunStore:
    """Manages ``artifacts/<run_id>/``, ``conversations/<run_id>/``, and ``scratch/<run_id>/``."""

    def __init__(
        self,
        artifacts_dir: Path | str,
        run_id: str | None = None,
        manifest: RunManifest | None = None,
        spec: AssetSpec | None = None,
        conversations_dir: Path | str | None = None,
        scratch_dir: Path | str | None = None,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.run_id = run_id or self._generate_run_id()
        self.run_dir = self.artifacts_dir / self.run_id
        self.steps_dir = self.run_dir / "steps"
        self.checkpoints_dir = self.run_dir / "checkpoints"
        self.textures_dir = self.run_dir / "textures"
        self.exports_dir = self.run_dir / "exports"

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.steps_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.textures_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)

        if manifest is not None:
            self.manifest = manifest
        elif self.manifest_path.is_file():
            self.manifest = RunManifest.model_validate_json(
                self.manifest_path.read_text(encoding="utf-8")
            )
        else:
            self.manifest = RunManifest(run_id=self.run_id)

        conv_root = (
            Path(conversations_dir)
            if conversations_dir is not None
            else (
                Path(self.manifest.conversations_dir)
                if self.manifest.conversations_dir
                else None
            )
        )
        scratch_root = (
            Path(scratch_dir)
            if scratch_dir is not None
            else (
                Path(self.manifest.scratch_dir)
                if self.manifest.scratch_dir
                else None
            )
        )

        self.conversations_dir = (
            conv_root / self.run_id
            if conv_root is not None
            else self.run_dir / "conversations"
        )
        self.scratch_dir = (
            scratch_root / self.run_id
            if scratch_root is not None
            else self.run_dir / "scratch"
        )
        self.renders_dir = self.scratch_dir / "renders"
        self.img23d_raw_dir = self.scratch_dir / "img23d_raw"
        self.tmp_scripts_dir = self.scratch_dir / "tmp_scripts"

        self.conversations_dir.mkdir(parents=True, exist_ok=True)
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self.renders_dir.mkdir(parents=True, exist_ok=True)
        self.img23d_raw_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_scripts_dir.mkdir(parents=True, exist_ok=True)

        if conv_root is not None:
            self.manifest.conversations_dir = str(conv_root)
        if scratch_root is not None:
            self.manifest.scratch_dir = str(scratch_root)

        if not self.manifest_path.is_file():
            self.save_manifest()
        elif conv_root is not None or scratch_root is not None:
            self.save_manifest()

        self.spec: AssetSpec | None = spec
        if spec is not None:
            self.save_spec(spec)
        elif self.spec_path.is_file():
            self.spec = self.load_spec()

        if not self.history_path.exists():
            self.history_path.touch()
        self._turn_counter = len(self.load_turns())

    @staticmethod
    def _generate_run_id() -> str:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        return f"{stamp}_{uuid.uuid4().hex[:6]}"

    @property
    def manifest_path(self) -> Path:
        return self.run_dir / "manifest.json"

    @property
    def spec_path(self) -> Path:
        return self.run_dir / "spec.json"

    @property
    def history_path(self) -> Path:
        return self.conversations_dir / "history.jsonl"

    @property
    def summary_path(self) -> Path:
        return self.conversations_dir / "summary.md"

    @property
    def best_blend_path(self) -> Path | None:
        if self.manifest.best_blend_path is None:
            return None
        return Path(self.manifest.best_blend_path)

    @property
    def best_visual_blend_path(self) -> Path | None:
        if self.manifest.best_visual_blend_path is None:
            return None
        return Path(self.manifest.best_visual_blend_path)

    @property
    def latest_blend_path(self) -> Path | None:
        if self.manifest.latest_blend_path is None:
            return None
        return Path(self.manifest.latest_blend_path)

    @classmethod
    def create(
        cls,
        artifacts_dir: Path | str,
        run_id: str | None = None,
        spec: AssetSpec | None = None,
        conversations_dir: Path | str | None = None,
        scratch_dir: Path | str | None = None,
    ) -> RunStore:
        """Create a new run directory and persist its initial manifest."""
        store = cls(
            artifacts_dir=artifacts_dir,
            run_id=run_id,
            spec=spec,
            conversations_dir=conversations_dir,
            scratch_dir=scratch_dir,
        )
        store.save_manifest()
        return store

    @classmethod
    def resume(
        cls,
        artifacts_dir: Path | str,
        run_id: str,
        conversations_dir: Path | str | None = None,
        scratch_dir: Path | str | None = None,
    ) -> RunStore:
        """Load an existing run from ``<artifacts_dir>/<run_id>/manifest.json``."""
        run_dir = Path(artifacts_dir) / run_id
        manifest_file = run_dir / "manifest.json"
        if not manifest_file.is_file():
            raise FileNotFoundError(f"Run manifest not found: {manifest_file}")

        manifest = RunManifest.model_validate_json(
            manifest_file.read_text(encoding="utf-8")
        )
        store = cls(
            artifacts_dir=artifacts_dir,
            run_id=run_id,
            manifest=manifest,
            conversations_dir=conversations_dir,
            scratch_dir=scratch_dir,
        )
        return store

    def save_manifest(self) -> Path:
        """Persist ``manifest.json`` atomically."""
        self.manifest.updated_at = _utc_now_iso()
        _atomic_write_text(self.manifest_path, self.manifest.model_dump_json(indent=2))
        return self.manifest_path

    def save_spec(self, spec: AssetSpec) -> Path:
        """Persist ``spec.json`` atomically and cache it on the store."""
        self.spec = spec
        _atomic_write_text(self.spec_path, spec.model_dump_json(indent=2))
        return self.spec_path

    def load_spec(self) -> AssetSpec | None:
        """Load ``spec.json`` if present."""
        if not self.spec_path.is_file():
            return None
        self.spec = AssetSpec.model_validate_json(
            self.spec_path.read_text(encoding="utf-8")
        )
        return self.spec

    def next_step_dir(self, stage: str) -> tuple[int, Path]:
        """Allocate and create ``steps/step_NNN_<stage>/`` and update manifest."""
        self.manifest.step_counter += 1
        idx = self.manifest.step_counter
        self.manifest.current_stage = stage
        step_dir = self.steps_dir / f"step_{idx:03d}_{_sanitize_stage_name(stage)}"
        step_dir.mkdir(parents=True, exist_ok=True)
        self.save_manifest()
        return idx, step_dir

    def checkpoint_path(self, name: str) -> Path:
        """Return a ``.blend`` path inside ``checkpoints/``."""
        stem = _sanitize_stage_name(name.removesuffix(".blend"))
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        return self.checkpoints_dir / f"{stem}.blend"

    def record_step(
        self,
        stage: str,
        status: StepStatus = "completed",
        checkpoint_path: Path | str | None = None,
        qa_score: float | None = None,
        notes: str | None = None,
        artifacts: dict[str, str] | None = None,
        step_index: int | None = None,
    ) -> StepRecord:
        """Append a step record to ``manifest.json`` and update latest checkpoint."""
        if step_index is None:
            self.manifest.step_counter += 1
            step_index = self.manifest.step_counter

        ckpt_str = str(checkpoint_path) if checkpoint_path is not None else None
        if ckpt_str is not None:
            self.manifest.latest_blend_path = ckpt_str

        self.manifest.current_stage = stage
        record = StepRecord(
            step_index=step_index,
            stage=stage,
            status=status,
            checkpoint_path=ckpt_str,
            qa_score=qa_score,
            notes=notes,
            artifacts=dict(artifacts or {}),
        )
        self.manifest.steps.append(record)
        self.save_manifest()
        return record

    def mark_stage_completed(self, stage: str) -> None:
        """Mark a top-level pipeline stage complete for resume recovery."""
        if stage not in self.manifest.completed_stages:
            self.manifest.completed_stages.append(stage)
        self.manifest.current_stage = stage
        self.save_manifest()

    def record_qa(self, score: float, blend_path: Path | str) -> bool:
        """Apply the monotone quality gate.

        Returns ``True`` and updates ``best_blend_path`` / ``best_qa_score`` only
        when ``score`` strictly improves on the previous best (or is the first score).
        """
        path_str = str(Path(blend_path))
        self.manifest.latest_blend_path = path_str
        improved = (
            self.manifest.best_qa_score is None or score > self.manifest.best_qa_score
        )
        if improved:
            self.manifest.best_qa_score = float(score)
            self.manifest.best_blend_path = path_str
        self.save_manifest()
        return improved

    def record_visual_checkpoint(
        self,
        blend_path: Path | str,
        score: float,
        passed: bool,
        failed_gates: list[str] | None = None,
    ) -> bool:
        """Record a Stage-5 visual QA checkpoint and track ``best_visual_blend_path``.

        Returns ``True`` and updates ``best_visual_blend_path`` / ``best_visual_score``
        when ``score`` improves on the previous visual best (or is the first visual
        checkpoint, or achieves a strict pass at >= previous best score).
        """
        path_str = str(Path(blend_path))
        self.manifest.latest_blend_path = path_str
        clean_gates = list(
            dict.fromkeys(str(g).strip() for g in (failed_gates or []) if str(g).strip())
        )
        self.manifest.failed_gates = [] if (passed and not clean_gates) else clean_gates

        prev_score = self.manifest.best_visual_score
        improved = (
            prev_score is None
            or float(score) > prev_score
            or (passed and float(score) >= prev_score)
        )
        if improved:
            self.manifest.best_visual_score = float(score)
            self.manifest.best_visual_blend_path = path_str
        self.save_manifest()
        return improved

    def append_turn(self, turn: ConversationTurn) -> ConversationTurn:
        """Append a ``ConversationTurn`` to ``conversations/<run_id>/history.jsonl``."""
        self.conversations_dir.mkdir(parents=True, exist_ok=True)
        if turn.turn_index <= 0:
            self._turn_counter += 1
            entry = turn.model_copy(update={"turn_index": self._turn_counter})
        else:
            self._turn_counter = max(self._turn_counter, turn.turn_index)
            entry = turn

        with self.history_path.open("a", encoding="utf-8") as fh:
            fh.write(entry.model_dump_json() + "\n")
        return entry

    def load_turns(self) -> list[ConversationTurn]:
        """Load all logged turns from ``conversations/<run_id>/history.jsonl``."""
        if not self.history_path.is_file():
            return []
        turns: list[ConversationTurn] = []
        for raw_line in self.history_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            turns.append(ConversationTurn.model_validate_json(line))
        return turns

    def write_summary_md(self) -> Path:
        """Render and write a human-readable ``summary.md`` transcript."""
        turns = self.load_turns()
        lines = [
            f"# Run Summary: `{self.run_id}`",
            "",
            f"- **Status:** `{self.manifest.status}`",
            f"- **Current Stage:** `{self.manifest.current_stage}`",
            f"- **Best QA Score:** `{self.manifest.best_qa_score}`",
        ]
        if self.manifest.best_visual_score is not None:
            lines.append(f"- **Best Visual Score:** `{self.manifest.best_visual_score}`")
        if self.manifest.failed_gates:
            lines.append(
                "- **Failed Gates:** "
                + ", ".join(f"`{g}`" for g in self.manifest.failed_gates)
            )
        if self.spec is not None:
            lines.append(
                f"- **Asset:** `{self.spec.name}` ({self.spec.pipeline_route}, `{self.spec.target_engine}`)"
            )
            lines.append(f"- **Prompt:** {self.spec.prompt}")
        if self.manifest.exports:
            lines.append(
                "- **Exports:** "
                + ", ".join(f"`{k}` -> `{v}`" for k, v in self.manifest.exports.items())
            )
        if self.manifest.error:
            lines.append(f"- **Error:** {self.manifest.error}")

        lines.extend(["", "## Conversation & Tool Turns", ""])
        if not turns:
            lines.append("_No turns recorded._")
        else:
            lines.extend(
                [
                    "| # | Stage | Role | Tier / Model | Summary | QA Delta | VRAM (MB) | Elapsed (s) |",
                    "|---:|---|---|---|---|---|---:|---:|",
                ]
            )
            for t in turns:
                model_label = " / ".join(
                    part for part in (t.model_tier, t.model_id) if part
                ) or "-"
                if t.qa_score_before is not None or t.qa_score_after is not None:
                    qa_delta = f"{t.qa_score_before} -> {t.qa_score_after}"
                else:
                    qa_delta = "-"
                vram = str(t.vram_peak_mb) if t.vram_peak_mb is not None else "-"
                elapsed = f"{t.elapsed_s:.2f}" if t.elapsed_s is not None else "-"
                summary = t.prompt_summary.replace("\n", " ").replace("|", "\\|")
                lines.append(
                    f"| {t.turn_index} | `{t.stage}` | `{t.role}` | {model_label} | "
                    f"{summary} | {qa_delta} | {vram} | {elapsed} |"
                )

        _atomic_write_text(self.summary_path, "\n".join(lines) + "\n")
        return self.summary_path

    def finalize(
        self,
        status: RunStatus = "completed",
        exports: dict[str, str] | None = None,
        error: str | None = None,
        failed_gates: list[str] | None = None,
    ) -> Path:
        """Finalize run status and exported asset paths."""
        self.manifest.status = status
        if exports:
            self.manifest.exports.update(exports)
        if error is not None:
            self.manifest.error = error
        if failed_gates is not None:
            self.manifest.failed_gates = list(
                dict.fromkeys(str(g).strip() for g in failed_gates if str(g).strip())
            )
        return self.save_manifest()
