from __future__ import annotations

import asyncio
import json
import ast
from pathlib import Path

from harness.studio import (
    PRESETS,
    _has_module,
    _patched_hunyuan_paint_loaders,
    _remap_dinov2_state_dict,
    _remap_triposr_vit_state_dict,
    _run_async,
    dry_run_preflight,
    prepare_input,
    setup_studio,
)


def test_patched_hunyuan_paint_loaders_injects_trust_remote_code_and_restores() -> None:
    calls: list[dict] = []

    class _FakeDiffusers:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            calls.append(dict(kwargs))
            return "ok"

    class _FakeTorch:
        @staticmethod
        def load(f, *args, **kwargs):
            return ("orig", f)

    with _patched_hunyuan_paint_loaders(_FakeDiffusers, _FakeTorch):
        assert _FakeDiffusers.from_pretrained("m", custom_pipeline="p") == "ok"
        assert _FakeDiffusers.from_pretrained("m") == "ok"

    assert calls[0].get("trust_remote_code") is True
    assert "trust_remote_code" not in calls[1]
    # Verify restoration after exiting context manager
    _FakeDiffusers.from_pretrained("m", custom_pipeline="p")
    assert "trust_remote_code" not in calls[2]


def test_studio_colab_invariants_static_audit() -> None:
    studio_src = (Path(__file__).resolve().parents[1] / "src" / "harness" / "studio.py").read_text(encoding="utf-8")
    # Every importlib.util.find_spec must live only inside _has_module
    assert studio_src.count("importlib.util.find_spec(") == 1
    # Both Hunyuan3D-2.0 and Hunyuan3D-2.1 paint paths must use _patched_hunyuan_paint_loaders
    assert studio_src.count("with _patched_hunyuan_paint_loaders(") == 2
    # No bare asyncio.run calls inside studio functions except inside _run_async / ThreadPoolExecutor
    assert studio_src.count("asyncio.run(") <= 2


def test_dry_run_preflight_catches_shim_reentry_and_preset_bugs() -> None:
    report = dry_run_preflight()
    assert report["presets_ok"] == 4
    assert report["shim_idempotency_ok"] is True
    assert report["async_in_loop_ok"] is True
    assert _has_module("json") is True
    assert _has_module("__nonexistent_studio_pkg__") is False


def test_remap_dinov2_state_dict_for_transformers_v5() -> None:
    import numpy as np

    w_in = np.arange(24, dtype=np.float32).reshape(8, 3)
    b_in = np.arange(8, dtype=np.float32)
    v4_ckpt = {
        "main_image_encoder.model.encoder.layer.0.attention.attention.query.weight": np.ones((2, 2)),
        "main_image_encoder.model.encoder.layer.0.attention.attention.key.bias": np.ones(2),
        "main_image_encoder.model.encoder.layer.0.attention.attention.value.weight": np.ones((2, 2)),
        "main_image_encoder.model.encoder.layer.0.attention.output.dense.weight": np.ones((2, 2)),
        "main_image_encoder.model.encoder.layer.0.mlp.weights_in.weight": w_in,
        "main_image_encoder.model.encoder.layer.0.mlp.weights_in.bias": b_in,
        "main_image_encoder.model.encoder.layer.0.mlp.weights_out.weight": np.ones((3, 4)),
    }
    v5_expected = {
        "main_image_encoder.model.encoder.layer.0.attention.q_proj.weight",
        "main_image_encoder.model.encoder.layer.0.attention.k_proj.bias",
        "main_image_encoder.model.encoder.layer.0.attention.v_proj.weight",
        "main_image_encoder.model.encoder.layer.0.attention.o_proj.weight",
        "main_image_encoder.model.encoder.layer.0.mlp.gate_proj.weight",
        "main_image_encoder.model.encoder.layer.0.mlp.up_proj.weight",
        "main_image_encoder.model.encoder.layer.0.mlp.gate_proj.bias",
        "main_image_encoder.model.encoder.layer.0.mlp.up_proj.bias",
        "main_image_encoder.model.encoder.layer.0.mlp.down_proj.weight",
    }
    out = _remap_dinov2_state_dict(v4_ckpt, v5_expected)
    assert set(out.keys()) == v5_expected
    assert np.array_equal(out["main_image_encoder.model.encoder.layer.0.mlp.gate_proj.weight"], w_in[:4])
    assert np.array_equal(out["main_image_encoder.model.encoder.layer.0.mlp.up_proj.weight"], w_in[4:])
    assert np.array_equal(out["main_image_encoder.model.encoder.layer.0.mlp.gate_proj.bias"], b_in[:4])
    assert np.array_equal(out["main_image_encoder.model.encoder.layer.0.mlp.up_proj.bias"], b_in[4:])


def test_remap_triposr_vit_state_dict_for_transformers_v5() -> None:
    v4_ckpt = {
        "image_tokenizer.model.encoder.layer.0.attention.attention.query.weight": 1,
        "image_tokenizer.model.encoder.layer.0.attention.attention.key.bias": 2,
        "image_tokenizer.model.encoder.layer.0.attention.attention.value.weight": 3,
        "image_tokenizer.model.encoder.layer.0.attention.output.dense.weight": 4,
        "image_tokenizer.model.encoder.layer.0.intermediate.dense.weight": 5,
        "image_tokenizer.model.encoder.layer.0.output.dense.bias": 6,
        "image_tokenizer.model.encoder.layer.0.layernorm_before.weight": 7,
        "image_tokenizer.model.encoder.layer.0.layernorm_after.bias": 8,
        "other.weight": 9,
    }
    v5_expected = {
        "image_tokenizer.model.layers.0.attention.q_proj.weight",
        "image_tokenizer.model.layers.0.attention.k_proj.bias",
        "image_tokenizer.model.layers.0.attention.v_proj.weight",
        "image_tokenizer.model.layers.0.attention.o_proj.weight",
        "image_tokenizer.model.layers.0.mlp.fc1.weight",
        "image_tokenizer.model.layers.0.mlp.fc2.bias",
        "image_tokenizer.model.layers.0.layernorm_before.weight",
        "image_tokenizer.model.layers.0.layernorm_after.bias",
        "other.weight",
    }
    out = _remap_triposr_vit_state_dict(v4_ckpt, v5_expected)
    assert set(out.keys()) == v5_expected
    # Leave transformers-4.x untouched when layers.* is absent
    assert _remap_triposr_vit_state_dict(v4_ckpt, set(v4_ckpt.keys())) == v4_ckpt


def test_presets_cover_minimal_three_model_setup() -> None:
    assert len(PRESETS) == 4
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
        paint_resolution=768,
        dry_run=True,
    )
    assert ctx.cfg["generator_3d"] == "triposr_fast"
    assert ctx.cfg["max_adversarial_loops"] == 2
    assert ctx.cfg["paint_resolution"] == 768
    ctx.studio_root = tmp_path / "studio_runs"
    ctx.studio_root.mkdir(parents=True, exist_ok=True)

    inp = prepare_input(ctx, input_mode="sample", input_size=1536)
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
    assert len(code_cells) == 4
    for cell in code_cells:
        assert cell.get("id")
        ast.parse("".join(cell["source"]))
