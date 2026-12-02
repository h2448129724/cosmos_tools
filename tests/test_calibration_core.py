import json
import math
from statistics import median

import numpy as np
import pytest

from apps.point_marking.calibration_core import (
    CalibrationDataBundle,
    CalibrationPolySpec,
    PolyDefinition,
    PolyFactor,
    PolyTerm,
    default_poly_spec,
    evaluate_jacobian,
    evaluate_poly,
    fit_calibration,
    format_expression,
    newton_inverse,
    parse_calibration_data_py,
    parse_calibration_input_text,
    parse_physical_points_json,
    parse_poly_spec_text,
    parse_reference_point_text,
    render_calibration_data_py,
    render_fit_params_json,
)


def test_default_and_parsed_polynomial_spec():
    text = """
    {"polynomials": [
      {"name": "y_new", "terms": [
        {"coef": "g", "factors": [{"var": "x", "pow": 1}]},
        {"coef": "h", "factors": [{"var": "y", "pow": 1}]},
        {"coef": "i", "factors": [{"var": "y", "pow": 2, "shift": 4096}]},
        {"coef": "j", "factors": [{"var": "y", "pow": 3, "shift": 4096}]},
        {"coef": "p"}]},
      {"name": "x_new", "terms": [
        {"coef": "a", "factors": [{"var": "x", "pow": 1}]},
        {"coef": "b", "factors": [{"var": "y", "pow": 1}]},
        {"coef": "f", "factors": []}]}
    ]}
    """
    default = default_poly_spec()
    assert default.label == "内置默认 (Yanfeng)"
    assert parse_poly_spec_text(text, label=default.label) == default
    assert parse_poly_spec_text(text).label == ""
    assert default.y_def.terms[3] == PolyTerm("j", (PolyFactor("y", 3, 4096.0),))
    assert format_expression(default.x_def, {"a": 0.1, "b": -0.02, "f": 3.0}) == (
        "x_new = +1.000000e-01*x -2.000000e-02*y +3.000000e+00"
    )
    assert "*(y-4096)^3" in format_expression(default.y_def, dict.fromkeys("ghijp", 1.0))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("{", "JSON 无效"),
        ('{"polynomials": []}', "两个多项式"),
        ('{"polynomials": [{"name": "x_new", "terms": [{"coef": "a"}]}, {}]}', "名称"),
        ('{"polynomials": [{"name": "x_new", "terms": []}, {}]}', "非空列表"),
        ('{"polynomials": [{"name": "x_new", "terms": [{}]}, {}]}', "非空字符串"),
        ('{"polynomials": [{"name": "x_new", "terms": [{"coef": "a", "factors": {}}]}, {}]}', "列表"),
    ],
)
def test_invalid_polynomial_config(text, message):
    with pytest.raises(ValueError, match=message):
        parse_poly_spec_text(text)


@pytest.mark.parametrize(
    ("factor", "message"),
    [
        ({"var": "z", "pow": 1}, "var"),
        ({"var": "x", "pow": True}, "pow"),
        ({"var": "x"}, "pow"),
        ({"var": "y", "pow": 2, "shift": float("inf")}, "有限数值"),
    ],
)
def test_invalid_polynomial_factor(factor, message):
    text = json.dumps({"polynomials": [
        {"name": "x_new", "terms": [{"coef": "a", "factors": [factor]}]},
        {"name": "y_new", "terms": [{"coef": "p"}]},
    ]})
    with pytest.raises(ValueError, match=message):
        parse_poly_spec_text(text)


def test_json_points_and_detection():
    text = "  [[-1.5, 2e1], [0, 3.125]]"
    expected = ((-1.5, 20.0), (0.0, 3.125))
    assert parse_physical_points_json(text) == expected
    assert parse_calibration_input_text(text, filename_hint="points.json") == CalibrationDataBundle(
        expected, None, "json"
    )


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[", "JSON 无效"),
        ("{}", "二维列表"),
        ("[]", "不能为空"),
        ("[[1], [2, 3]]", "两个坐标"),
        ('[[1, "2"]]', "有限数值"),
        ("[[true, 1]]", "有限数值"),
        ("[[NaN, 2]]", "有限数值"),
        ("[[1e999, 2]]", "有限数值"),
    ],
)
def test_invalid_json_points(text, message):
    with pytest.raises(ValueError, match=message):
        parse_physical_points_json(text)


def test_python_points_are_extracted_from_top_level_assignments():
    text = (
        "raise RuntimeError('must never execute')\n"
        "listB: list = [[-4, 8.5]]\n"
        "listA = ((-1.25, +2),)\n"
        "if True:\n"
        "    listA = [[100, 200]]\n"
    )
    expected = CalibrationDataBundle(((-1.25, 2.0),), ((-4.0, 8.5),), "calibration_data_py")
    assert parse_calibration_data_py(text) == expected
    assert parse_calibration_input_text(text, filename_hint="points.PY") == expected
    assert parse_calibration_input_text(text) == expected
    assert parse_calibration_input_text("[]\n" + text) == expected
    assert parse_calibration_data_py("listA = [[1, 2]]").points_px is None


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("listA =", "Python 语法无效"),
        ("if True:\n    listA = [[1, 2]]", "缺少顶层 listA"),
        ("listA = make_points()", "字面量"),
        ("listA = [[True, 2]]", "有限数值"),
        ("listA = [[1, 2]]\nlistB = [3, 4]", "listB"),
    ],
)
def test_invalid_python_points(text, message):
    with pytest.raises(ValueError, match=message):
        parse_calibration_input_text(text, filename_hint="points.py")


@pytest.mark.parametrize("text", ["-1.5, 2e1", "[-1.5, 2e1]", "(-1.5, 2e1)", "-1.5  2e1"])
def test_reference_point_formats(text):
    assert parse_reference_point_text(text) == (-1.5, 20.0)
    assert parse_reference_point_text("  \t") is None


@pytest.mark.parametrize("text", ["1", "1 2 3", "1,", "[True, 1]", "NaN 2", "[1, 1e999]", "[1, 2)"])
def test_invalid_reference_point(text):
    with pytest.raises(ValueError, match="基准点"):
        parse_reference_point_text(text)


def nonlinear_points():
    pixels = [(x, y) for y in range(0, 7001, 500) for x in (110.0, 1730.0, 4850.0)]
    targets = [
        (
            0.081 * x - 0.012 * y + 14.5,
            -0.007 * x + 0.1 * y + 2.3e-6 * (y - 4096)**2 + 7e-10 * (y - 4096)**3 - 8.25,
        )
        for x, y in pixels
    ]
    return pixels, targets


def test_noiseless_fit_recovers_coefficients_across_full_pixel_range():
    pixels, targets = nonlinear_points()
    result = fit_calibration(pixels, targets)
    assert tuple(dict(result.x_coefs)) == ("a", "b", "f")
    assert tuple(dict(result.y_coefs)) == ("g", "h", "i", "j", "p")
    assert tuple(dict(result.x_coefs).values()) == pytest.approx((0.081, -0.012, 14.5), rel=1e-12)
    assert tuple(dict(result.y_coefs).values()) == pytest.approx(
        (-0.007, 0.1, 2.3e-6, 7e-10, -8.25), rel=1e-12
    )
    assert result.rmse_mm < 1e-12
    assert result.expansion_warning == ""


@pytest.mark.parametrize("count", [44, 45])
def test_noisy_fit_matches_numpy_and_back_projects_outlier(count):
    original, targets = nonlinear_points()
    original, targets = original[:count], targets[:count]
    pixels = original.copy()
    outlier = 22
    x, y = pixels[outlier]
    pixels[outlier] = (x + 320.0, y + 230.0)
    result = fit_calibration(pixels, targets)
    x, y = np.array(pixels).T
    x_design = np.column_stack((x, y, np.ones_like(x)))
    y_design = np.column_stack((x, y, (y - 4096)**2, (y - 4096)**3, np.ones_like(x)))
    for axis, (coefs, design) in enumerate(((result.x_coefs, x_design), (result.y_coefs, y_design))):
        expected = np.linalg.lstsq(design, np.array(targets)[:, axis], rcond=None)[0]
        np.testing.assert_allclose([value for _, value in coefs], expected, rtol=0, atol=1e-9)

    assert result.worst_index == outlier
    residual = result.residuals[outlier]
    assert residual.pixel == pixels[outlier]
    assert residual.target_mm == targets[outlier]
    assert residual.back_projected_px is not None
    assert math.dist(residual.back_projected_px, original[outlier]) < 0.1 * math.dist(
        pixels[outlier], original[outlier]
    )
    assert result.max_error_mm == residual.error_mm
    assert tuple(point.index for point in result.residuals) == tuple(range(count))
    errors = [point.error_mm for point in result.residuals]
    assert result.median_error_mm == pytest.approx(median(errors))
    assert result.rmse_mm == pytest.approx(math.sqrt(sum(error**2 for error in errors) / count))
    for axis, mse in enumerate((result.mse_x, result.mse_y)):
        expected = sum((point.predicted_mm[axis] - point.target_mm[axis])**2 for point in result.residuals)
        assert mse == pytest.approx(expected / count)
    assert result.ranked_indices == tuple(sorted(range(count), key=lambda index: (-errors[index], index)))
    assert fit_calibration(original, targets).rmse_mm < result.rmse_mm


def test_tied_residuals_are_ranked_by_original_index():
    pixels, _ = nonlinear_points()
    result = fit_calibration(pixels, [(0.0, 0.0)] * len(pixels))
    assert result.ranked_indices == tuple(range(len(pixels)))
    assert result.worst_index == 0
    assert result.rmse_mm == 0.0


def test_expansion_warning_far_from_shift():
    pixels, targets = nonlinear_points()
    result = fit_calibration(pixels[:12], targets[:12])
    assert result.expansion_warning == (
        "多项式把 y 展开在 4096 附近，标定像素 y 实际在 0–1500，二次、三次项挤在一起，局部容易被拉偏"
    )


def test_jacobian_product_rule_at_zero_factor():
    x_def = PolyDefinition("x_new", (PolyTerm("a", (PolyFactor("x", 1, 2), PolyFactor("x", 1))),))
    y_def = PolyDefinition("y_new", (PolyTerm("b", (PolyFactor("y", 2), PolyFactor("x", 0))),))
    spec = CalibrationPolySpec(x_def, y_def)
    assert evaluate_poly(x_def, {"a": 2.0}, 2.0, 3.0) == 0.0
    assert evaluate_jacobian(spec, {"a": 2.0}, {"b": 3.0}, 2.0, 3.0) == (
        (4.0, 0.0), (0.0, 18.0)
    )


def test_newton_inverse_backtracks_and_handles_failure():
    spec = CalibrationPolySpec(
        PolyDefinition("x_new", (PolyTerm("a", (PolyFactor("x", 1),)),)),
        PolyDefinition("y_new", (PolyTerm("b", (PolyFactor("y", 3),)),)),
    )
    coefs = {"a": 1.0}, {"b": 1.0}
    assert newton_inverse(spec, *coefs, 5.0, 8.0, (5.0, 1.0)) == pytest.approx((5.0, 2.0))
    first_step = newton_inverse(spec, *coefs, 5.0, 8.0, (5.0, 1.0), tol=2.5, max_iter=1)
    assert first_step == pytest.approx((5.0, 13 / 6))
    assert newton_inverse(spec, *coefs, 5.0, 8.0, (5.0, 0.0)) is None
    assert newton_inverse(spec, *coefs, 5.0, 8.0, (5.0, math.inf)) is None
    assert newton_inverse(spec, *coefs, 5.0, 8.0, (5.0, 1.0), max_iter=1) is None


def test_fit_rejects_back_projections_beyond_jump_limit():
    spec = CalibrationPolySpec(
        PolyDefinition("x_new", (PolyTerm("a", (PolyFactor("x", 1),)), PolyTerm("f"))),
        PolyDefinition("y_new", (PolyTerm("b", (PolyFactor("y", 1),)),)),
    )
    pixels = ((0.0, 1.0), (1.0, 2.0), (2.0, 3.0))
    targets = ((0.0, 1.0), (1000.0, 2.0), (2.0, 3.0))
    result = fit_calibration(pixels, targets, spec)
    assert all(residual.back_projected_px is None for residual in result.residuals)


def test_render_fit_params_with_optional_reference():
    result = fit_calibration(*nonlinear_points())
    payload = result.params_dict()
    assert render_fit_params_json(result) == json.dumps(payload, indent=2, ensure_ascii=False)
    output = render_fit_params_json(result, reference_point=(1.25, -7.5))
    assert json.loads(output) == {**payload, "_calibration_reference": [1.25, -7.5]}


def test_render_calibration_data_round_trip():
    pixels = ((-0.5, 17.0), (2.0, 930.75))
    targets = ((-7.2, 3.125), (0.03125, -4.0))
    output = render_calibration_data_py(targets, pixels)
    assert output.index("listB = [") < output.index("listA = [")
    assert output.count("# 1") == 2
    assert output.count("# 2") == 2
    assert parse_calibration_data_py(output) == CalibrationDataBundle(
        targets, pixels, "calibration_data_py"
    )


@pytest.mark.parametrize(
    ("pixels", "targets", "message"),
    [
        ([], [], "不能为空"),
        ([(1, 2)], [], "数量必须相同"),
        ([(1, 2)], [(3, 4)], "数量不足"),
        ([(math.inf, 2)], [(3, 4)], "有限数值"),
        ([(index, 2 * index) for index in range(8)], [(0, 0)] * 8, "秩不足"),
    ],
)
def test_invalid_fit_inputs(pixels, targets, message):
    with pytest.raises(ValueError, match=message):
        fit_calibration(pixels, targets)
