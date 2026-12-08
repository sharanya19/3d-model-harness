"""CPU-only unit tests for ``scripts/siglip2_decision``."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
PIL_Image = pytest.importorskip("PIL.Image")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.siglip2_decision.losses_and_calib import (  # noqa: E402
    AsymmetricLoss,
    IndependentBinaryKLLoss,
    LedoitWolfMahalanobisOOD,
    PlattPromptCalibrator,
    augment_views_3d_safe,
    compute_effective_pos_weights,
    compute_mean_energy,
    fit_conformal_bands,
    fit_per_head_temperature,
)
from scripts.siglip2_decision.model import (  # noqa: E402
    CANONICAL_VIEWS,
    VISUAL_DEFECT_CLASSES,
    ModularDefectHead,
    Siglip2DecisionHead,
    ViewGemPooler,
    VisualDecisionCompiler,
)


def test_view_gem_pooler_shape_view_ids_and_spatial_sensitivity() -> None:
    torch.manual_seed(0)
    pooler = ViewGemPooler(in_dim=1024, out_dim=256, num_views=8)
    pooler.eval()

    # [B=2, V=8, N_patches=16 (4x4), D=1024]
    bsz, num_views, side, dim = 2, 8, 4, 1024
    grid = torch.zeros((bsz, num_views, side, side, dim), dtype=torch.float32)
    # Asymmetric top-left signal so top/bottom flip and horizontal squash change features.
    grid[:, :, :2, :2, :] = torch.randn((bsz, num_views, 2, 2, dim)) + 1.5
    grid[:, :, 2:, 2:, :] = -0.5

    patch_tokens = grid.view(bsz, num_views, side * side, dim)
    out = pooler(patch_tokens)
    assert out.shape == (bsz, 8, 256)

    # Sensitivity to view_ids
    reversed_ids = torch.arange(7, -1, -1, dtype=torch.long)
    out_rev_ids = pooler(patch_tokens, view_ids=reversed_ids)
    assert out_rev_ids.shape == (bsz, 8, 256)
    assert not torch.allclose(out, out_rev_ids, atol=1e-5)

    # Sensitivity to top/bottom flip
    flipped_tb = grid.flip(dims=[2]).reshape(bsz, num_views, side * side, dim)
    out_flipped_tb = pooler(flipped_tb)
    assert not torch.allclose(out, out_flipped_tb, atol=1e-5)

    # Sensitivity to horizontal squash (compressing width into center columns)
    squashed = torch.zeros_like(grid)
    squashed[:, :, :, 1:3, :] = grid[:, :, :, :2, :]
    out_squashed = pooler(squashed.reshape(bsz, num_views, side * side, dim))
    assert not torch.allclose(out, out_squashed, atol=1e-5)


def test_modular_defect_head_attention_and_bias_init() -> None:
    torch.manual_seed(42)
    head = ModularDefectHead(in_dim=256, hidden_dim=128, cosine_scale=16.0, init_bias=-2.5)
    head.eval()

    assert head.bias.item() == pytest.approx(-2.5)

    view_embs = torch.randn((4, 8, 256))
    logits, attn = head(view_embs)
    assert logits.shape == (4,)
    assert attn.shape == (4, 8)
    assert torch.all(attn >= 0.0)
    assert torch.allclose(attn.sum(dim=-1), torch.ones(4), atol=1e-5)

    # With random untrained prototype and init_bias=-2.5, mean initial FP prob is low.
    many_embs = torch.randn((64, 8, 256))
    many_logits, _ = head(many_embs)
    probs = torch.sigmoid(many_logits)
    assert probs.mean().item() < 0.25


def test_siglip2_decision_head_add_defect_head_bit_identical() -> None:
    torch.manual_seed(7)
    model = Siglip2DecisionHead(
        defect_names=VISUAL_DEFECT_CLASSES,
        in_dim=64,
        view_dim=32,
        hidden_dim=16,
        num_views=8,
    )
    model.eval()

    before_pooler = {k: v.detach().clone() for k, v in model.view_pooler.state_dict().items()}
    before_heads = {
        name: {k: v.detach().clone() for k, v in head.state_dict().items()}
        for name, head in model.heads.items()
    }

    new_head = model.add_defect_head("cloth_clipping")
    assert isinstance(new_head, ModularDefectHead)
    assert "cloth_clipping" in model.defect_names
    assert len(model.defect_names) == len(VISUAL_DEFECT_CLASSES) + 1

    # Existing pooler and head weights must remain bit-identical.
    for k, v in model.view_pooler.state_dict().items():
        assert torch.equal(before_pooler[k], v)
    for name, head_state in before_heads.items():
        for k, v in model.heads[name].state_dict().items():
            assert torch.equal(head_state[k], v)

    # Duplicate head name raises ValueError.
    with pytest.raises(ValueError, match="already exists"):
        model.add_defect_head("cloth_clipping")

    patch_tokens = torch.randn((2, 8, 4, 64))
    pooler_outputs = torch.randn((2, 8, 64))
    out = model(patch_tokens, pooler_outputs)
    assert out["h_asset"].shape == (2, 64)
    assert set(out["logits"].keys()) == set(model.defect_names)
    assert set(out["view_attns"].keys()) == set(model.defect_names)
    assert out["logits"]["cloth_clipping"].shape == (2,)
    assert out["view_attns"]["cloth_clipping"].shape == (2, 8)


def test_visual_decision_compiler_schema_clean_pass_and_escalations() -> None:
    compiler = VisualDecisionCompiler(
        mahalanobis_threshold=3.0,
        energy_threshold=0.0,
        prompt_mismatch_threshold=0.5,
        prompt_mismatch_ambiguous_band=(0.35, 0.65),
    )

    clean_logits = {name: -6.0 for name in VISUAL_DEFECT_CLASSES}
    uniform_attn = [1.0 / 8.0] * 8
    clean_attns = {name: uniform_attn for name in VISUAL_DEFECT_CLASSES}

    # 1. Clean pass
    clean_res = compiler.compile(
        clean_logits,
        clean_attns,
        mahalanobis_distance=1.0,
        prompt_mismatch_prob=0.05,
    )
    assert clean_res["schema_version"] == "1.0"
    assert clean_res["passed"] is True
    assert clean_res["defects"] == []
    assert clean_res["escalate_to_vlm"] is False
    assert clean_res["ood_flagged"] is False
    assert clean_res["overall_score"] == 100
    assert isinstance(clean_res["summary"], str)

    # Evidence-First key order: summary & defects appear before overall_score & passed
    keys = list(clean_res.keys())
    assert keys.index("summary") < keys.index("overall_score")
    assert keys.index("defects") < keys.index("passed")

    # Validate against VisualCritique Pydantic schema if harness.schemas is importable
    try:
        from harness.schemas import VisualCritique

        VisualCritique.model_validate(clean_res)
    except ImportError:
        pass

    # 2. Ambiguous defect head -> escalate_to_vlm=True
    ambig_logits = dict(clean_logits)
    ambig_logits["seam_tear"] = 0.0  # sigmoid(0) = 0.5, inside default (0.35, 0.65)
    ambig_res = compiler.compile(
        ambig_logits,
        clean_attns,
        mahalanobis_distance=1.0,
        prompt_mismatch_prob=0.05,
    )
    assert ambig_res["passed"] is True
    assert ambig_res["escalate_to_vlm"] is True
    assert "seam_tear" in ambig_res["ambiguous_heads"]

    # 3. OOD via Mahalanobis distance -> escalate_to_vlm=True
    ood_res = compiler.compile(
        clean_logits,
        clean_attns,
        mahalanobis_distance=5.0,
        prompt_mismatch_prob=0.05,
    )
    assert ood_res["ood_flagged"] is True
    assert ood_res["escalate_to_vlm"] is True

    # 4. Borderline prompt_mismatch -> escalate_to_vlm=True
    pm_res = compiler.compile(
        clean_logits,
        clean_attns,
        mahalanobis_distance=1.0,
        prompt_mismatch_prob=0.42,
    )
    assert pm_res["escalate_to_vlm"] is True
    assert "prompt_mismatch" in pm_res["ambiguous_heads"]

    # 5. Confident defect -> passed=False, defect populated with primary view
    defect_logits = dict(clean_logits)
    defect_logits["wrong_orientation"] = 4.0
    defect_attns = dict(clean_attns)
    front_heavy = [0.0] * 8
    front_heavy[CANONICAL_VIEWS.index("FRONT")] = 1.0
    defect_attns["wrong_orientation"] = front_heavy

    defect_res = compiler.compile(defect_logits, defect_attns, mahalanobis_distance=1.0)
    assert defect_res["passed"] is False
    assert len(defect_res["defects"]) == 1
    d0 = defect_res["defects"][0]
    assert d0["view"] == "FRONT"
    assert d0["category"] == "wrong_orientation"
    assert d0["severity"] == "critical"
    assert isinstance(d0["description"], str) and len(d0["description"]) > 0
    assert isinstance(d0["suggested_fix"], str) and len(d0["suggested_fix"]) > 0
    assert 0 <= defect_res["overall_score"] < 100


def test_asymmetric_loss_and_effective_pos_weights() -> None:
    weights = compute_effective_pos_weights([5, 50, 500, 0], beta=0.99, normalize=True)
    assert weights.shape == (4,)
    assert weights.dtype == torch.float32
    assert torch.isfinite(weights).all()
    assert weights.mean().item() == pytest.approx(1.0, abs=1e-5)
    # Rarer positive class (count=5) receives higher weight than frequent class (count=500)
    assert weights[0] > weights[1] > weights[2]

    asl = AsymmetricLoss(gamma_neg=4.0, gamma_pos=0.0, clip=0.05, pos_weights=weights)
    logits = torch.tensor([[2.0, -3.0, 0.5, -1.0], [-2.0, 1.5, -0.5, 0.2]], requires_grad=True)
    targets = torch.tensor([[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]])
    loss = asl(logits, targets)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() > 0.0
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()

    # Asymmetric focusing + margin clip down-weights easy negatives compared to unclipped BCE
    unfocused = AsymmetricLoss(gamma_neg=0.0, gamma_pos=0.0, clip=0.0)
    focused = AsymmetricLoss(gamma_neg=4.0, gamma_pos=0.0, clip=0.05)
    easy_neg_logits = torch.full((4, 3), -4.0)
    zero_targets = torch.zeros((4, 3))
    assert focused(easy_neg_logits, zero_targets) < unfocused(easy_neg_logits, zero_targets)


def test_independent_binary_kl_loss_extreme_stability() -> None:
    kl_loss = IndependentBinaryKLLoss(temperature=2.0, eps=1e-6)

    # Extreme teacher probs {0.0, 1.0} and extreme student logits {-50, +50}
    student_logits = torch.tensor([[-50.0, 50.0, 0.0], [50.0, -50.0, 10.0]], requires_grad=True)
    teacher_probs = torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
    loss = kl_loss(student_logits, teacher_probs)
    assert torch.isfinite(loss)
    assert loss.item() >= 0.0
    loss.backward()
    assert student_logits.grad is not None
    assert torch.isfinite(student_logits.grad).all()

    # Matching distribution gives near-zero KL
    p_t = torch.tensor([[0.2, 0.8], [0.9, 0.1]])
    matched_logits = torch.logit(p_t) * kl_loss.temperature
    zero_kl = kl_loss(matched_logits, p_t)
    assert zero_kl.item() == pytest.approx(0.0, abs=1e-5)


def test_temperature_scaling_and_conformal_bands() -> None:
    rng = np.random.default_rng(123)
    n_samples, n_heads = 400, 3
    true_probs = rng.uniform(0.05, 0.95, size=(n_samples, n_heads))
    targets = (rng.uniform(0.0, 1.0, size=(n_samples, n_heads)) < true_probs).astype(np.float64)
    # Overconfident logits (too large by factor ~3.0)
    raw_logits = 3.0 * np.log(true_probs / (1.0 - true_probs))

    temps = fit_per_head_temperature(raw_logits, targets, bounds=(0.25, 10.0))
    assert temps.shape == (n_heads,)
    assert np.all(temps > 1.5)

    def _nll(z: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    assert _nll(raw_logits / temps[None, :], targets) < _nll(raw_logits, targets)

    # Conformal bands guarantee clean FP <= 0.05 on calibration negatives
    cal_probs = 1.0 / (1.0 + np.exp(-raw_logits / temps[None, :]))
    tau_low, tau_high = fit_conformal_bands(cal_probs, targets, max_clean_fp=0.05)
    assert tau_low.shape == (n_heads,)
    assert tau_high.shape == (n_heads,)
    assert np.all(tau_low <= tau_high)
    for c in range(n_heads):
        neg_probs = cal_probs[targets[:, c] == 0, c]
        clean_fp = float(np.mean(neg_probs > tau_high[c]))
        assert clean_fp <= 0.05


def test_ledoit_wolf_mahalanobis_ood_fit_score_and_roundtrip() -> None:
    rng = np.random.default_rng(9)
    clean_embs = rng.normal(loc=0.0, scale=1.0, size=(120, 16))
    ood_embs = rng.normal(loc=6.0, scale=1.0, size=(20, 16))

    detector = LedoitWolfMahalanobisOOD(percentile=98.0).fit(clean_embs)
    clean_scores = detector.score(clean_embs)
    ood_scores = detector.score(ood_embs)

    assert clean_scores.shape == (120,)
    assert ood_scores.shape == (20,)
    assert ood_scores.mean() > clean_scores.mean() * 2.0
    assert detector.is_ood(ood_embs).all()

    payload = json.loads(json.dumps(detector.to_dict()))
    restored = LedoitWolfMahalanobisOOD.from_dict(payload)
    assert restored.threshold == pytest.approx(detector.threshold)
    assert np.allclose(restored.score(clean_embs), clean_scores)
    assert np.allclose(restored.score(ood_embs), ood_scores)
    assert np.array_equal(restored.is_ood(ood_embs), detector.is_ood(ood_embs))


def test_compute_mean_energy_k_invariance() -> None:
    rng = np.random.default_rng(5)
    logits = rng.normal(size=(10, 9))
    temps = rng.uniform(0.5, 2.5, size=(9,))

    e_k = compute_mean_energy(logits, temps)
    logits_2k = np.concatenate([logits, logits], axis=-1)
    temps_2k = np.concatenate([temps, temps], axis=-1)
    e_2k = compute_mean_energy(logits_2k, temps_2k)

    assert e_k.shape == (10,)
    assert np.allclose(e_k, e_2k, atol=1e-12)


def test_platt_prompt_calibrator() -> None:
    cos_sims = np.array([0.9, 0.85, 0.8, 0.75, 0.2, 0.15, 0.1, 0.05])
    is_mismatch = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    cal = PlattPromptCalibrator().fit(cos_sims, is_mismatch)
    assert cal.coef < 0.0  # higher cosine similarity -> lower mismatch probability

    p_match = cal.predict_proba(0.9)
    p_mismatch = cal.predict_proba(0.1)
    assert 0.0 <= p_match < 0.2
    assert 0.8 < p_mismatch <= 1.0

    restored = PlattPromptCalibrator.from_dict(cal.to_dict())
    assert np.allclose(restored.predict_proba(cos_sims), cal.predict_proba(cos_sims))


def test_augment_views_3d_safe_preserves_size_and_swaps_left_right() -> None:
    # Create distinct LEFT (red on left half, blue on right half) and RIGHT (green) images
    w, h = 64, 48
    left_img = PIL_Image.new("RGB", (w, h), (0, 0, 255))
    for x in range(w // 2):
        for y in range(h):
            left_img.putpixel((x, y), (255, 0, 0))
    right_img = PIL_Image.new("RGB", (w, h), (0, 255, 0))
    front_img = PIL_Image.new("RGB", (w, h), (128, 128, 128))
    views = {"FRONT": front_img, "LEFT": left_img, "RIGHT": right_img}

    # Find a seed that triggers horizontal flip (do_flip=True) and one that does not.
    flip_seed = None
    no_flip_seed = None
    for seed in range(50):
        rng = np.random.default_rng(seed)
        _ = rng.uniform(0.90, 1.10)
        _ = rng.uniform(0.90, 1.10)
        _ = rng.uniform(0.0, 0.04)
        if rng.random() < 0.5:
            if flip_seed is None:
                flip_seed = seed
        else:
            if no_flip_seed is None:
                no_flip_seed = seed
        if flip_seed is not None and no_flip_seed is not None:
            break

    assert flip_seed is not None and no_flip_seed is not None

    # When flipped, LEFT and RIGHT must swap and sizes must be preserved.
    aug_flip = augment_views_3d_safe(views, rng=np.random.default_rng(flip_seed))
    assert set(aug_flip.keys()) == set(views.keys())
    for img in aug_flip.values():
        assert img.size == (w, h)

    # Original RIGHT was pure green -> swapped into LEFT; original LEFT had red/blue -> swapped into RIGHT
    left_px = aug_flip["LEFT"].getpixel((w // 4, h // 2))
    right_left_px = aug_flip["RIGHT"].getpixel((w // 8, h // 2))
    right_right_px = aug_flip["RIGHT"].getpixel((7 * w // 8, h // 2))
    assert left_px[1] > left_px[0] and left_px[1] > left_px[2]  # green
    assert right_left_px[2] > right_left_px[0]  # flipped: blue moved to left side
    assert right_right_px[0] > right_right_px[2]  # flipped: red moved to right side

    # When not flipped, LEFT stays red/blue and RIGHT stays green.
    aug_no_flip = augment_views_3d_safe(views, rng=np.random.default_rng(no_flip_seed))
    assert aug_no_flip["RIGHT"].getpixel((w // 4, h // 2))[1] > 150
    assert aug_no_flip["LEFT"].getpixel((w // 8, h // 2))[0] > 150
