"""Tests for the calibration checks: leave-one-out, coverage, assisted marking, model and camera comparison."""
from __future__ import annotations

import json
import math
import random

import pytest

from apps.point_marking import calibration_analysis as ca
from apps.point_marking.calibration_core import (
    default_poly_spec,
    evaluate_poly,
    fit_calibration,
    render_fit_params_json,
)


def _grid_pairs(noise: float = 0.05, seed: int = 3):
    """A line-scan-like setup: ~0.11 mm/px, mirrored y, slight cubic on the sensor axis."""

    rng = random.Random(seed)
    pixels, physical = [], []
    for row in range(8):
        for column in range(10):
            x, y = 2600 + column * 520 + rng.uniform(-30, 30), 2700 + row * 400 + rng.uniform(-30, 30)
            c = y - 4096
            mm = (0.1124 * x + 0.0012 * y - 197.6, -0.1106 * y + 2.8e-7 * c * c + 2.1e-10 * c**3 + 686.7)
            pixels.append((round(x), round(y)))
            physical.append((mm[0] + rng.gauss(0, noise), mm[1] + rng.gauss(0, noise)))
    return pixels, physical


def _brute_force_loo(pixels, physical, spec=None):
    errors = []
    for index in range(len(pixels)):
        keep = [i for i in range(len(pixels)) if i != index]
        result = fit_calibration([pixels[i] for i in keep], [physical[i] for i in keep], spec)
        coefs_x, coefs_y = dict(result.x_coefs), dict(result.y_coefs)
        spec_used = result.spec
        predicted = (
            evaluate_poly(spec_used.x_def, coefs_x, *pixels[index]),
            evaluate_poly(spec_used.y_def, coefs_y, *pixels[index]),
        )
        errors.append(math.dist(predicted, physical[index]))
    return errors


def test_closed_form_leave_one_out_matches_refitting_without_each_point():
    pixels, physical = _grid_pairs()
    report = ca.leave_one_out(pixels, physical)
    assert report.errors_mm == pytest.approx(_brute_force_loo(pixels, physical), abs=1e-6)
    fit = fit_calibration(pixels, physical)
    assert report.fit_rmse_mm == pytest.approx(fit.rmse_mm, abs=1e-9)
    assert report.rmse_mm > report.fit_rmse_mm
    assert report.suspects == ()


def test_a_point_that_is_off_is_flagged_and_listed_worst_first():
    pixels, physical = _grid_pairs()
    physical[17] = (physical[17][0], physical[17][1] + 1.5)
    physical[60] = (physical[60][0] + 0.9, physical[60][1])
    report = ca.leave_one_out(pixels, physical)
    assert report.suspects == (17, 60)
    assert report.errors_mm[17] > 1.3
    assert ca.suspect_points([0.3] * 10) == ()
    assert ca.suspect_limit([0.1, 0.2]) == math.inf


def test_leave_one_out_needs_more_points_than_terms():
    pixels, physical = _grid_pairs()
    with pytest.raises(ValueError, match="至少需要 6 个"):
        ca.leave_one_out(pixels[:5], physical[:5])
    with pytest.raises(ValueError, match="数量必须相同"):
        ca.leave_one_out(pixels[:9], physical[:8])


def test_hull_inside_distance_and_edge_statistics():
    square = [(0, 0), (100, 0), (100, 50), (0, 50), (50, 25), (100, 25)]
    hull = ca.convex_hull(square)
    assert set(hull) == {(0.0, 0.0), (100.0, 0.0), (100.0, 50.0), (0.0, 50.0)}
    assert ca.inside_hull((50, 25), hull) and not ca.inside_hull((101, 25), hull)
    assert ca.distance_to_hull_edge((50, 25), hull) == pytest.approx(25)
    assert ca.distance_to_hull_edge((110, 25), hull) == pytest.approx(10)
    stats = ca.region_stats(square, [1.0, 1.0, 1.0, 1.0, 0.5, 1.0], band_mm=15)
    assert (stats.edge_count, stats.inner_count) == (5, 1)
    assert stats.edge_rmse_mm == pytest.approx(1.0) and stats.inner_rmse_mm == pytest.approx(0.5)


def test_affine_fit_recovers_mapping_and_rejects_collinear_points():
    source = [(0, 0), (10, 0), (0, 10), (10, 10), (5, 3)]
    target = [(2 * u - 0.5 * v + 3, 0.3 * u + 1.5 * v - 7) for u, v in source]
    mapping = ca.fit_affine(source, target)
    assert mapping.apply((4, 4)) == pytest.approx((2 * 4 - 2 + 3, 1.2 + 6 - 7))
    assert ca.fit_affine([(0, 0), (1, 1), (2, 2)], [(0, 0), (1, 1), (2, 2)]) is None
    assert ca.fit_affine(source[:2], target[:2]) is None


def test_next_point_prediction_and_order_check_catch_a_wrong_hole():
    pixels, physical = _grid_pairs()
    assert ca.predict_next_point(pixels[:2], physical) is None  # one row only: not enough spread yet
    hint = ca.predict_next_point(pixels[:30], physical)
    assert hint.index == 30 and hint.target_mm == physical[30]
    assert math.dist(hint.predicted_px, pixels[30]) < 15  # within ~1.5 mm
    assert ca.predict_next_point(pixels, physical) is None  # every physical point is marked

    clean = [ca.check_point_order(pixels, physical, i) for i in range(len(pixels))]
    assert not any(check and check.suspicious for check in clean)
    swapped = list(pixels)
    swapped[40], swapped[41] = swapped[41], swapped[40]
    check = ca.check_point_order(swapped, physical, 40)
    assert check.suspicious and check.distance_mm > 40
    assert ca.check_point_order(pixels, physical, 1) is None
    assert ca.check_point_order(pixels, physical, 999) is None


def test_model_comparison_keeps_the_current_model_unless_another_is_clearly_better():
    pixels, physical = _grid_pairs()
    specs = ca.candidate_specs(pixels)
    assert [spec.label for spec in specs] == ["内置默认 (Yanfeng)", "线性（仿射）", "全二次", "全三次"]
    assert [len(spec.x_def.terms) for spec in specs] == [3, 3, 6, 10]
    scores = ca.compare_models(pixels, physical, specs)
    assert all(not score.error for score in scores)
    assert "保持当前多项式" in ca.recommend_model(scores, "内置默认 (Yanfeng)")
    # Data the default model cannot follow (strong x² term): the quadratic is suggested.
    bent = [(mm[0] + 4e-7 * (px[0] - 5000) ** 2, mm[1]) for px, mm in zip(pixels, physical)]
    advice = ca.recommend_model(ca.compare_models(pixels, bent, specs), "内置默认 (Yanfeng)")
    assert "可以考虑换用" in advice
    few = ca.compare_models(pixels[:8], physical[:8], specs)
    assert few[-1].error and "至少需要" in few[-1].error
    assert "无法比较" in ca.recommend_model(few[-1:], "全三次")


def test_comparing_calibrations_separates_translation_from_scale_and_rotation():
    spec = default_poly_spec()
    pixels, physical = _grid_pairs(noise=0.0)
    base = fit_calibration(pixels, physical)
    text = render_fit_params_json(base, reference_point=(2136.87, 5235.29), hull_mm=ca.convex_hull(physical))
    old = ca.parse_fit_params_text(text, spec)
    assert old.reference == (2136.87, 5235.29)
    region = (2600.0, 2700.0, 7300.0, 5500.0)

    moved = ca.FitParams({**old.x_coefs, "f": old.x_coefs["f"] + 5.0}, dict(old.y_coefs), None)
    shift = ca.compare_mappings(spec, old, spec, moved, region)
    assert shift.mean_shift_mm == pytest.approx((5.0, 0.0), abs=1e-9)
    assert abs(shift.scale_x_percent) < 1e-6 and abs(shift.rotation_deg) < 1e-6
    assert "只有平移" in ca.describe_shift(shift)

    scaled = ca.FitParams({k: v * 1.01 for k, v in old.x_coefs.items()}, dict(old.y_coefs), None)
    shift = ca.compare_mappings(spec, old, spec, scaled, region)
    assert shift.scale_x_percent == pytest.approx(1.0, abs=0.02)
    assert abs(shift.scale_y_percent) < 1e-6
    assert "相机很可能动过" in ca.describe_shift(shift)

    with pytest.raises(ValueError, match="和当前多项式不一致"):
        ca.parse_fit_params_text(json.dumps({"x_new": {"a": 1}}), spec)
    with pytest.raises(ValueError, match="非空矩形"):
        ca.compare_mappings(spec, old, spec, old, (0, 0, 0, 10))


def test_fit_params_carry_the_coverage_hull_for_the_main_program():
    pixels, physical = _grid_pairs()
    hull = ca.convex_hull(physical)
    data = json.loads(render_fit_params_json(fit_calibration(pixels, physical), hull_mm=hull))
    assert set(data) == {"x_new", "y_new", "_calibration_hull_mm"}
    assert len(data["_calibration_hull_mm"]) == len(hull)
    assert "_calibration_hull_mm" not in json.loads(render_fit_params_json(fit_calibration(pixels, physical)))


def test_report_lists_accuracy_suspects_models_and_coverage():
    pixels, physical = _grid_pairs()
    physical[17] = (physical[17][0], physical[17][1] + 1.5)
    loo = ca.leave_one_out(pixels, physical)
    scores = ca.compare_models(pixels, physical, ca.candidate_specs(pixels))
    text = ca.render_report(
        title="标定检验报告", created="2026-12-06 10:00", image_name="calib.bmp", spec_label="内置默认 (Yanfeng)",
        expressions=("x_new = ...", "y_new = ..."), loo=loo, regions=ca.region_stats(physical, loo.errors_mm),
        hull=ca.convex_hull(physical), points_mm=physical, points_px=pixels, models=scores,
        model_advice=ca.recommend_model(scores, "内置默认 (Yanfeng)"), shift_text="结论：只有平移",
        warnings=("示例提示",),
    )
    for fragment in ("# 标定检验报告", "留一检验", "| 18 |", "多项式对比", "全三次", "和上一次标定对比",
                     "标定覆盖范围", "示例提示", "x_new = ..."):
        assert fragment in text
