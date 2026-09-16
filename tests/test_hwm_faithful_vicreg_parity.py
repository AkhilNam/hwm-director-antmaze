"""VICReg execution table and representation-scale classification (no training)."""

from __future__ import annotations

from hwm_faithful.eval.vicreg_parity import (
    CHECKPOINTS,
    VICREG_EXECUTION,
    classify_root_cause,
    first_failing_subterm,
    visual_flat_dim,
)
from hwm_faithful.losses.coefficients import (
    VICREG_ADJUST_COV,
    VICREG_COV_COEFF,
    VICREG_PROJECTOR,
    VICREG_SIM_COEFF,
    VICREG_STD_COEFF,
    VICREG_STD_COEFF_T,
    VICREG_VAR_EPS,
)
from hwm_faithful.shapes import FEATURE_SIZE, VISUAL_CHANNELS


def _row(field: str) -> dict:
    for r in VICREG_EXECUTION:
        if r["field"] == field:
            return r
    raise KeyError(field)


def test_vicreg_execution_table_covers_required_fields() -> None:
    fields = {r["field"] for r in VICREG_EXECUTION}
    for needed in (
        "pred_attr",
        "tensors",
        "sim timesteps",
        "sim reduction",
        "std tensors",
        "std var",
        "std hinge",
        "cov tensors",
        "cov formula",
        "std_t tensors",
        "sim_t / cov_t",
        "projector",
        "flatten",
        "coeff application order",
    ):
        assert needed in fields
    assert all(r["match"] for r in VICREG_EXECUTION)


def test_vicreg_coeffs_and_eps_match_yaml() -> None:
    assert _row("sim_coeff")["original"] == VICREG_SIM_COEFF == 1.0
    assert _row("std_coeff")["original"] == VICREG_STD_COEFF
    assert _row("cov_coeff")["original"] == VICREG_COV_COEFF
    assert _row("std_coeff_t")["original"] == VICREG_STD_COEFF_T
    assert _row("std var")["eps"] == VICREG_VAR_EPS == 0.0001
    assert _row("std var")["unbiased"] is True
    assert _row("cov formula")["adjust_cov"] is VICREG_ADJUST_COV is True
    assert _row("projector")["projector"] == VICREG_PROJECTOR == "id"
    assert _row("projector")["detach"] is False
    assert visual_flat_dim() == VISUAL_CHANNELS * FEATURE_SIZE * FEATURE_SIZE


def test_first_failing_subterm_order() -> None:
    orig = {"sim": 1.0, "std": 2.0, "cov": 3.0, "std_t": 4.0, "total": 10.0}
    ours = dict(orig)
    ours["std"] = 2.5
    ours["total"] = 10.5
    assert first_failing_subterm(orig, ours) == "std"
    assert first_failing_subterm(orig, orig) is None


def test_classify_synthetic_mismatch_is_a_and_stops() -> None:
    out = classify_root_cause(
        synthetic_vicreg_match=False,
        synthetic_first_fail="cov",
        copied_forward_match=False,
        copied_vicreg_match=False,
        copied_grad_match=False,
        encoder_init_match=True,
        predictor_init_match=True,
        predictor_init_match_after_randn=True,
        copied_short_run_match=None,
        independent_short_run_orig_grows=None,
        independent_short_run_ours_grows=None,
        seed246_vs_248_init_similar=None,
    )
    assert out["letter"] == "A"
    assert out["stop_reason"]
    assert "cov" in out["text"]


def test_classify_encoder_init_mismatch_is_b() -> None:
    out = classify_root_cause(
        synthetic_vicreg_match=True,
        synthetic_first_fail=None,
        copied_forward_match=True,
        copied_vicreg_match=True,
        copied_grad_match=True,
        encoder_init_match=False,
        predictor_init_match=False,
        predictor_init_match_after_randn=False,
        copied_short_run_match=None,
        independent_short_run_orig_grows=None,
        independent_short_run_ours_grows=None,
        seed246_vs_248_init_similar=True,
    )
    assert out["letter"] == "B"
    assert "encoder" in out["text"].lower()


def test_classify_predictor_randn_is_b() -> None:
    out = classify_root_cause(
        synthetic_vicreg_match=True,
        synthetic_first_fail=None,
        copied_forward_match=True,
        copied_vicreg_match=True,
        copied_grad_match=True,
        encoder_init_match=True,
        predictor_init_match=False,
        predictor_init_match_after_randn=True,
        copied_short_run_match=None,
        independent_short_run_orig_grows=None,
        independent_short_run_ours_grows=None,
        seed246_vs_248_init_similar=True,
    )
    assert out["letter"] == "B"
    assert "randn" in out["text"]


def test_checkpoints_requested() -> None:
    assert CHECKPOINTS == (0, 1, 10, 100, 500, 1000)
