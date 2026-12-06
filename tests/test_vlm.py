"""Unit tests for VLM contact sheet stitching, image encoding, and critique."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from harness.config import HarnessConfig
from harness.llm.client import LocalLlmClient
from harness.llm.vlm import (
    MAX_CONTACT_SHEET_HEIGHT,
    MAX_CONTACT_SHEET_WIDTH,
    VlmReviewer,
    _order_views,
    encode_image_data_url,
    stitch_contact_sheet,
)
from harness.schemas import (
    AssetSpec,
    MaterialStats,
    NormalStats,
    QaReport,
    TopologyStats,
    TransformStats,
    UvStats,
    VisualCritique,
)


def _make_png(
    path: Path,
    size: tuple[int, int] = (128, 128),
    color: tuple[int, int, int] | tuple[int, int, int, int] = (90, 140, 200),
    mode: str = "RGB",
) -> Path:
    img = Image.new(mode, size, color)
    img.save(path, format="PNG")
    return path


def _sample_spec() -> AssetSpec:
    return AssetSpec(
        name="sci_fi_crate",
        prompt="Weathered yellow sci-fi cargo crate with reinforced corner brackets",
        asset_type="prop_hard_surface",
        pipeline_route="procedural_bpy",
        target_engine="gltf_opengl",
        dimensions_m=[1.2, 0.8, 0.9],
        poly_budget_tris=12000,
        material_hints=["painted metal", "scratched edges"],
        parts=["main_body", "lid", "corner_brackets", "latches"],
    )


def _sample_qa_report() -> QaReport:
    return QaReport(
        passed=True,
        asset_name="sci_fi_crate",
        object_count=1,
        topology=TopologyStats(
            vertex_count=2400,
            edge_count=4800,
            face_count=2400,
            triangle_count=4800,
            quad_count=2400,
            ngon_count=0,
            non_manifold_edge_count=0,
        ),
        normals=NormalStats(flipped_or_inconsistent_faces=0, winding_volume_sign=1.0),
        transform_and_scale=TransformStats(
            unapplied_transforms=False,
            dimensions_meters=[1.2, 0.8, 0.9],
            min_z_meters=0.0,
            pivot_at_bottom_center=True,
        ),
        uvs=UvStats(
            has_uv_map=True,
            uv_layer_count=1,
            uv_coverage_ratio=0.74,
            has_uv_overlap=False,
        ),
        materials=MaterialStats(
            material_slot_count=1,
            uses_principled_bsdf=True,
        ),
        violations=["Minor texel density variance on bottom face"],
        score=94.5,
    )


def test_stitch_contact_sheet_2x2_and_corner_labels(tmp_path: Path) -> None:
    views = {
        "front": _make_png(tmp_path / "front.png", (64, 64), (180, 60, 60)),
        "back": _make_png(tmp_path / "back.png", (64, 64), (60, 180, 60)),
        "left": _make_png(tmp_path / "left.png", (64, 64), (60, 60, 180)),
        "right": _make_png(tmp_path / "right.png", (64, 64), (180, 180, 60)),
    }
    out_path = tmp_path / "sheet_2x2.png"
    result = stitch_contact_sheet(views, out_path, tile_size=448, max_cols=3)

    assert result == out_path
    assert out_path.is_file()
    with Image.open(out_path) as sheet:
        assert sheet.size == (896, 896)
        assert sheet.width <= MAX_CONTACT_SHEET_WIDTH
        assert sheet.height <= MAX_CONTACT_SHEET_HEIGHT
        # Top-left corner badge should draw near (6, 6) with dark background / bright border
        badge_pixel = sheet.getpixel((6, 6))
        assert badge_pixel != (180, 60, 60)


def test_stitch_contact_sheet_3x2_six_views_and_oversized_clamp(tmp_path: Path) -> None:
    views = {
        "hero_3q": _make_png(tmp_path / "hero.png", (96, 64), (100, 120, 140)),
        "front": _make_png(tmp_path / "front.png", (64, 64), (140, 100, 120)),
        "back": _make_png(tmp_path / "back.png", (64, 64), (120, 140, 100)),
        "left": _make_png(tmp_path / "left.png", (64, 64), (90, 90, 160)),
        "right": _make_png(tmp_path / "right.png", (64, 64), (160, 90, 90)),
        "wireframe": _make_png(tmp_path / "wire.png", (64, 64), (40, 40, 40)),
    }
    out_path = tmp_path / "sheet_3x2.png"
    stitch_contact_sheet(views, out_path, tile_size=448, max_cols=3)

    with Image.open(out_path) as sheet:
        assert sheet.size == (1344, 896)

    # Even with oversized tile_size or >6 views (including RGBA), dimensions stay <= 1344x896
    views_plus_uv = {
        **views,
        "uv_layout": _make_png(
            tmp_path / "uv.png", (64, 64), (200, 200, 200, 128), mode="RGBA"
        ),
    }
    clamped_path = tmp_path / "sheet_clamped.png"
    stitch_contact_sheet(views_plus_uv, clamped_path, tile_size=700, max_cols=3)
    with Image.open(clamped_path) as clamped:
        assert clamped.width <= MAX_CONTACT_SHEET_WIDTH
        assert clamped.height <= MAX_CONTACT_SHEET_HEIGHT


def test_stitch_contact_sheet_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        stitch_contact_sheet({}, tmp_path / "empty.png")

    with pytest.raises(FileNotFoundError):
        stitch_contact_sheet({"front": tmp_path / "missing.png"}, tmp_path / "missing_out.png")


def test_canonical_order_includes_macro_and_posed_views(tmp_path: Path) -> None:
    unordered = {
        "custom_extra": _make_png(tmp_path / "extra.png", (64, 64), (10, 10, 10)),
        "wireframe": _make_png(tmp_path / "wire.png", (64, 64), (20, 20, 20)),
        "pose_yaw_neg": _make_png(tmp_path / "yaw_neg.png", (64, 64), (30, 30, 30)),
        "macro_detail": _make_png(tmp_path / "macro.png", (64, 64), (40, 40, 40)),
        "front": _make_png(tmp_path / "front.png", (64, 64), (50, 50, 50)),
        "pose_yaw_pos": _make_png(tmp_path / "yaw_pos.png", (64, 64), (60, 60, 60)),
    }
    ordered_keys = [k for k, _ in _order_views(unordered)]
    assert ordered_keys == [
        "front",
        "macro_detail",
        "pose_yaw_pos",
        "pose_yaw_neg",
        "wireframe",
        "custom_extra",
    ]
    sheet_path = stitch_contact_sheet(unordered, tmp_path / "posed_sheet.png")
    with Image.open(sheet_path) as sheet:
        assert sheet.size == (1344, 896)


def test_encode_image_data_url_resizes_oversized(tmp_path: Path) -> None:
    small_png = _make_png(tmp_path / "small.png", (120, 80), (50, 100, 150))
    small_url = encode_image_data_url(small_png, max_dim=1280)
    assert small_url.startswith("data:image/png;base64,")
    small_bytes = base64.b64decode(small_url.split(",", 1)[1])
    with Image.open(io.BytesIO(small_bytes)) as decoded_small:
        assert decoded_small.size == (120, 80)

    big_png = _make_png(tmp_path / "big.png", (2560, 1440), (200, 100, 50))
    big_url = encode_image_data_url(big_png, max_dim=1280)
    assert big_url.startswith("data:image/png;base64,")
    big_bytes = base64.b64decode(big_url.split(",", 1)[1])
    with Image.open(io.BytesIO(big_bytes)) as decoded_big:
        assert decoded_big.size == (1280, 720)


@pytest.mark.asyncio
async def test_vlm_reviewer_critique_renders_mocked_llm(tmp_path: Path) -> None:
    views = {
        "hero_3q": _make_png(tmp_path / "hero.png", (128, 128), (180, 160, 40)),
        "front": _make_png(tmp_path / "front.png", (128, 128), (170, 150, 40)),
        "back": _make_png(tmp_path / "back.png", (128, 128), (160, 140, 40)),
        "wireframe": _make_png(tmp_path / "wire.png", (128, 128), (30, 30, 30)),
    }
    sheet_path = stitch_contact_sheet(views, tmp_path / "sheet.png")
    uv_path = _make_png(tmp_path / "uv_layout.png", (256, 256), (220, 220, 220))

    captured_chat_requests: list[dict[str, Any]] = []
    critique_payload = {
        "passed": False,
        "overall_score": 76,
        "summary": "Overall crate silhouette matches spec, but latches are missing on FRONT view.",
        "defects": [
            {
                "view": "FRONT",
                "severity": "major",
                "category": "geometry",
                "description": "Front latches specified in parts list are missing.",
                "suggested_fix": "Add two latch clasps on the upper front seam.",
            }
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if request.url.path == "/v1/chat/completions":
            captured_chat_requests.append(body)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-vlm-test",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(critique_payload),
                        },
                    }
                ],
            },
        )

    cfg = HarnessConfig(
        workspace_dir=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        ollama_url="http://127.0.0.1:11434",
    )
    client = LocalLlmClient(
        cfg,
        backend="ollama",
        transport=httpx.MockTransport(handler),
    )

    reviewer = VlmReviewer()
    spec = _sample_spec()
    qa_report = _sample_qa_report()

    await client.start_model("qwen2.5-vl:3b")
    try:
        critique = await reviewer.critique_renders(
            llm_client=client,
            spec=spec,
            sheet_path=sheet_path,
            qa_report=qa_report,
            uv_layout_path=uv_path,
        )
        critique_no_uv = await reviewer.critique_renders(
            llm_client=client,
            spec=spec,
            sheet_path=sheet_path,
            qa_report=qa_report,
            uv_layout_path=None,
        )
    finally:
        await client.stop_model()

    assert isinstance(critique, VisualCritique)
    assert isinstance(critique_no_uv, VisualCritique)
    assert critique.passed is False
    assert critique.overall_score == 76
    assert len(critique.defects) == 1
    assert critique.defects[0].view == "FRONT"
    assert critique.defects[0].severity == "major"

    assert len(captured_chat_requests) == 2
    req = captured_chat_requests[0]
    schema = req["response_format"]["json_schema"]["schema"]
    assert "$defs" not in schema
    assert "$ref" not in json.dumps(schema)

    user_msg = req["messages"][1]
    assert user_msg["role"] == "user"
    parts = user_msg["content"]
    assert isinstance(parts, list)
    text_parts = [p["text"] for p in parts if p["type"] == "text"]
    image_parts = [p["image_url"]["url"] for p in parts if p["type"] == "image_url"]

    assert len(text_parts) == 1
    system_text = req["messages"][0]["content"]
    assert "UV border bleed/flashes" in system_text
    assert "seam splits" in system_text
    assert "accessory/clipping" in system_text
    assert "MACRO_DETAIL" in system_text

    prompt_text = text_parts[0]
    assert "sci_fi_crate" in prompt_text
    assert "1.20 x 0.80 x 0.90 m" in prompt_text
    assert "gltf_opengl" in prompt_text
    assert "corner_brackets" in prompt_text
    assert "4800" in prompt_text
    assert "74.00%" in prompt_text
    assert "Minor texel density variance" in prompt_text
    assert "UV border bleed/flashes" in prompt_text
    assert "seam splits" in prompt_text
    assert "accessory/clipping" in prompt_text

    assert len(image_parts) == 2
    assert all(url.startswith("data:image/png;base64,") for url in image_parts)

    req_no_uv = captured_chat_requests[1]
    image_parts_no_uv = [
        p for p in req_no_uv["messages"][1]["content"] if p["type"] == "image_url"
    ]
    assert len(image_parts_no_uv) == 1
