from __future__ import annotations

import asyncio
import json
import ast
from pathlib import Path

from harness.studio import PRESETS, _run_async, prepare_input, setup_studio


def test_presets_cover_minimal_three_model_setup() -> None:
    assert len(PRESETS) == 3
    for name, cfg in PRESETS.items():
        assert "main_llm" in cfg and "adversarial_reviewer" in cfg and "generator_3d" in cfg, name


def test_run_async_works_inside_running_event_loop() -> None:
    async def _sample() -> str:
        await asyncio.sleep(0)
        return "ok-from-loop"

    async def _outer() -> str:
        # Simulates Jupyter / Google Colab where an event loop is already active.
        return _run_async(_sample())

    assert asyncio.run(_outer()) == "ok-from-loop"
    assert _run_async(_sample()) == "ok-from-loop"


def test_setup_studio_and_prepare_input_sample_dry_run(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("STUDIO_DRY_RUN", "1")
    ctx = setup_studio(
        preset="Fast Smoke (TripoSR + Somi Jev)",
        max_adversarial_loops=2,
        dry_run=True,
    )
    assert ctx.cfg["generator_3d"] == "triposr_fast"
    assert ctx.cfg["max_adversarial_loops"] == 2
    ctx.studio_root = tmp_path / "studio_runs"
    ctx.studio_root.mkdir(parents=True, exist_ok=True)

    inp = prepare_input(ctx, input_mode="sample")
    assert inp.raw_photo_path.is_file()
    assert inp.clean_ref_path.is_file()
    assert "wooden shipping crate" in inp.prompt


def test_local_studio_notebook_is_minimal_and_valid_python() -> None:
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "3d_harness_studio.ipynb"
    if not nb_path.is_file():
        return
    raw = nb_path.read_text(encoding="utf-8")
    assert len(raw) < 8000, f"Studio notebook should stay minimal (<8KB), got {len(raw)} bytes"
    nb = json.loads(raw)
    assert nb["nbformat"] == 4 and nb["nbformat_minor"] >= 5
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 3
    for cell in code_cells:
        assert cell.get("id")
        ast.parse("".join(cell["source"]))
