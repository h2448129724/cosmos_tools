"""Checks around a pixel-to-millimeter calibration, computed from in-memory data.

Everything here answers "how far can this calibration be trusted?" without
changing the field procedure (punch points, scan, mark them by hand):

* leave-one-out errors: refit without each point and predict it.  Closer to
  real accuracy than the fit residual, and it exposes points that were marked
  wrongly, copied wrongly, or punched off.  Computed in closed form from the
  hat matrix, so it is exact and costs one fit.
* edge / inner statistics against the convex hull of the physical points.
* assisted marking: an affine map from the pairs marked so far predicts where
  the next physical point should be in the image, and flags a new point that
  lands far from that prediction (wrong hole or wrong order).
* model comparison by leave-one-out error, so a richer polynomial is only
  suggested when it really predicts unseen points better.
* comparison of two calibrations on the same pixel grid, split into
  translation, per-axis scale, rotation and a non-affine remainder, to tell
  whether the camera moved.

Pure functions only; reading files, Qt and the clock stay in the shell.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Sequence

from apps.point_marking.calibration_core import (
    CalibrationPolySpec,
    PolyDefinition,
    PolyFactor,
    PolyTerm,
    default_poly_spec,
    evaluate_poly,
    term_values,
)


Point2D = tuple[float, float]

EDGE_BAND_MM = 15.0
SUSPECT_SPREAD = 4.0
SUSPECT_FLOOR_MM = 0.5
ORDER_LIMIT_MM = 3.0
MIN_AFFINE_SPREAD_MM = 2.0
MODEL_GAIN = 0.9  # a candidate must cut the leave-one-out RMSE by 10% before it is suggested


# --------------------------------------------------------------- statistics
def _rms(values: Sequence[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return math.sqrt(math.fsum(value * value for value in finite) / len(finite)) if finite else math.nan


def _median(values: Sequence[float]) -> float:
    finite = sorted(value for value in values if math.isfinite(value))
    if not finite:
        return math.nan
    middle = len(finite) // 2
    return finite[middle] if len(finite) % 2 else (finite[middle - 1] + finite[middle]) / 2.0


def _max(values: Sequence[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return max(finite) if finite else math.nan


# ----------------------------------------------------------- least squares
def _orthonormal_basis(columns: list[list[float]], name: str) -> list[list[float]]:
    """Orthonormal basis of the design columns (modified Gram-Schmidt, applied twice)."""

    basis: list[list[float]] = []
    for column in columns:
        scale = math.hypot(*column)
        if not math.isfinite(scale) or scale == 0.0:
            raise ValueError(f"多项式 {name} 的设计矩阵秩不足或存在无效数值")
        vector = [value / scale for value in column]
        for _ in range(2):
            for q in basis:
                projection = math.fsum(a * b for a, b in zip(q, vector))
                vector = [a - projection * b for a, b in zip(vector, q)]
        norm = math.hypot(*vector)
        if norm < 1e-10:
            raise ValueError(f"多项式 {name} 的设计矩阵秩不足，无法求出唯一系数")
        basis.append([value / norm for value in vector])
    return basis


def _axis_fit(defn: PolyDefinition, pixels: Sequence[Point2D], values: Sequence[float]):
    """Fit residuals and leverages (hat-matrix diagonal) of one polynomial."""

    rows = [term_values(defn, x, y) for x, y in pixels]
    columns = [list(column) for column in zip(*rows)]
    basis = _orthonormal_basis(columns, defn.name)
    fitted = [0.0] * len(values)
    for q in basis:
        projection = math.fsum(a * b for a, b in zip(q, values))
        fitted = [f + projection * b for f, b in zip(fitted, q)]
    residuals = [value - f for value, f in zip(values, fitted)]
    leverage = [math.fsum(q[index] ** 2 for q in basis) for index in range(len(values))]
    return residuals, leverage


@dataclass(frozen=True, slots=True)
class LeaveOneOutReport:
    """Per-point leave-one-out errors (mm) and the points that stand out."""

    errors_mm: tuple[float, ...]
    fit_errors_mm: tuple[float, ...]
    rmse_mm: float
    median_mm: float
    max_mm: float
    fit_rmse_mm: float
    suspect_limit_mm: float
    suspects: tuple[int, ...]


def suspect_limit(errors: Sequence[float], *, spread: float = SUSPECT_SPREAD, floor_mm: float = SUSPECT_FLOOR_MM) -> float:
    """Median + ``spread`` robust standard deviations, never below ``floor_mm``."""

    finite = [value for value in errors if math.isfinite(value)]
    if len(finite) < 4:
        return math.inf
    middle = _median(finite)
    sigma = 1.4826 * _median([abs(value - middle) for value in finite])
    return max(middle + spread * sigma, floor_mm)


def suspect_points(errors: Sequence[float], **kwargs) -> tuple[int, ...]:
    """Indices whose error is clearly larger than the rest, worst first."""

    limit = suspect_limit(errors, **kwargs)
    flagged = [index for index, value in enumerate(errors) if math.isfinite(value) and value > limit]
    return tuple(sorted(flagged, key=lambda index: (-errors[index], index)))


def leave_one_out(
    points_px: Sequence[Point2D], points_mm: Sequence[Point2D], spec: CalibrationPolySpec | None = None,
) -> LeaveOneOutReport:
    """Exact leave-one-out errors: residual / (1 - leverage) per axis, combined per point."""

    if len(points_px) != len(points_mm):
        raise ValueError("像素点和物理点的数量必须相同")
    spec = default_poly_spec() if spec is None else spec
    required = max(len(spec.x_def.terms), len(spec.y_def.terms))
    if len(points_px) <= required:
        raise ValueError(f"留一检验至少需要 {required + 1} 个配对点")
    pixels = [(float(x), float(y)) for x, y in points_px]
    rx, hx = _axis_fit(spec.x_def, pixels, [float(p[0]) for p in points_mm])
    ry, hy = _axis_fit(spec.y_def, pixels, [float(p[1]) for p in points_mm])
    errors = []
    for ex, lx, ey, ly in zip(rx, hx, ry, hy):
        if 1.0 - lx < 1e-9 or 1.0 - ly < 1e-9:
            errors.append(math.nan)  # the point alone pins a coefficient; it cannot be predicted
        else:
            errors.append(math.hypot(ex / (1.0 - lx), ey / (1.0 - ly)))
    fit_errors = tuple(math.hypot(ex, ey) for ex, ey in zip(rx, ry))
    return LeaveOneOutReport(
        errors_mm=tuple(errors),
        fit_errors_mm=fit_errors,
        rmse_mm=_rms(errors),
        median_mm=_median(errors),
        max_mm=_max(errors),
        fit_rmse_mm=_rms(fit_errors),
        suspect_limit_mm=suspect_limit(errors),
        suspects=suspect_points(errors),
    )


# ------------------------------------------------------------ coverage hull
def convex_hull(points: Sequence[Point2D]) -> tuple[Point2D, ...]:
    """Counter-clockwise convex hull (monotone chain); collinear points are dropped."""

    unique = sorted({(float(x), float(y)) for x, y in points})
    if len(unique) < 3:
        return tuple(unique)

    def cross(o: Point2D, a: Point2D, b: Point2D) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[Point2D] = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper: list[Point2D] = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return tuple(lower[:-1] + upper[:-1])


def _segment_distance(point: Point2D, start: Point2D, end: Point2D) -> float:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = dx * dx + dy * dy
    t = 0.0 if length == 0 else max(0.0, min(1.0, ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length))
    return math.hypot(point[0] - (start[0] + t * dx), point[1] - (start[1] + t * dy))


def inside_hull(point: Point2D, hull: Sequence[Point2D]) -> bool:
    """True when ``point`` lies inside or on a counter-clockwise hull."""

    if len(hull) < 3:
        return False
    for start, end in zip(hull, (*hull[1:], hull[0])):
        if (end[0] - start[0]) * (point[1] - start[1]) - (end[1] - start[1]) * (point[0] - start[0]) < -1e-9:
            return False
    return True


def distance_to_hull_edge(point: Point2D, hull: Sequence[Point2D]) -> float:
    """Distance from ``point`` to the hull outline (inside or outside)."""

    if not hull:
        return math.inf
    if len(hull) == 1:
        return math.dist(point, hull[0])
    return min(_segment_distance(point, start, end) for start, end in zip(hull, (*hull[1:], hull[0])))


@dataclass(frozen=True, slots=True)
class RegionStats:
    """Leave-one-out error near the outline of the calibrated area and inside it."""

    band_mm: float
    edge_count: int
    edge_rmse_mm: float
    inner_count: int
    inner_rmse_mm: float


def region_stats(points_mm: Sequence[Point2D], errors: Sequence[float], *, band_mm: float = EDGE_BAND_MM) -> RegionStats:
    hull = convex_hull(points_mm)
    edge, inner = [], []
    for point, error in zip(points_mm, errors):
        (edge if distance_to_hull_edge(point, hull) < band_mm else inner).append(error)
    return RegionStats(band_mm, len(edge), _rms(edge), len(inner), _rms(inner))


# -------------------------------------------------------- assisted marking
@dataclass(frozen=True, slots=True)
class AffineMap:
    """``out = (a·u + b·v + c, d·u + e·v + f)``."""

    a: float
    b: float
    c: float
    d: float
    e: float
    f: float

    def apply(self, point: Point2D) -> Point2D:
        u, v = point
        return self.a * u + self.b * v + self.c, self.d * u + self.e * v + self.f

    @property
    def scale(self) -> float:
        """Average output units per input unit (square root of the area ratio)."""

        return math.sqrt(abs(self.a * self.e - self.b * self.d))


def _solve3(m: list[list[float]], rhs: list[float]) -> list[float] | None:
    det = (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )
    if not math.isfinite(det) or abs(det) < 1e-12:
        return None
    solution = []
    for column in range(3):
        swapped = [row[:] for row in m]
        for row in range(3):
            swapped[row][column] = rhs[row]
        solution.append(
            (
                swapped[0][0] * (swapped[1][1] * swapped[2][2] - swapped[1][2] * swapped[2][1])
                - swapped[0][1] * (swapped[1][0] * swapped[2][2] - swapped[1][2] * swapped[2][0])
                + swapped[0][2] * (swapped[1][0] * swapped[2][1] - swapped[1][1] * swapped[2][0])
            )
            / det
        )
    return solution


def _min_spread(points: Sequence[Point2D]) -> float:
    """Standard deviation along the thinnest direction of a point cloud."""

    count = len(points)
    mx = math.fsum(p[0] for p in points) / count
    my = math.fsum(p[1] for p in points) / count
    sxx = math.fsum((p[0] - mx) ** 2 for p in points) / count
    syy = math.fsum((p[1] - my) ** 2 for p in points) / count
    sxy = math.fsum((p[0] - mx) * (p[1] - my) for p in points) / count
    smallest = (sxx + syy) / 2.0 - math.sqrt(((sxx - syy) / 2.0) ** 2 + sxy * sxy)
    return math.sqrt(max(smallest, 0.0))


def fit_affine(source: Sequence[Point2D], target: Sequence[Point2D], *, min_spread: float = 0.0) -> AffineMap | None:
    """Least-squares affine map ``source → target``; None when it is not well determined."""

    if len(source) != len(target) or len(source) < 3 or _min_spread(source) <= max(min_spread, 1e-9):
        return None
    cu = math.fsum(p[0] for p in source) / len(source)
    cv = math.fsum(p[1] for p in source) / len(source)
    rows = [(p[0] - cu, p[1] - cv, 1.0) for p in source]
    normal = [[math.fsum(r[i] * r[j] for r in rows) for j in range(3)] for i in range(3)]
    solutions = []
    for axis in range(2):
        rhs = [math.fsum(r[i] * t[axis] for r, t in zip(rows, target)) for i in range(3)]
        solved = _solve3(normal, rhs)
        if solved is None:
            return None
        solutions.append(solved)
    (a, b, c), (d, e, f) = solutions
    return AffineMap(a, b, c - a * cu - b * cv, d, e, f - d * cu - e * cv)


@dataclass(frozen=True, slots=True)
class NextPointHint:
    """Where the next physical point is expected in the image."""

    index: int
    target_mm: Point2D
    predicted_px: Point2D


def predict_next_point(points_px: Sequence[Point2D], points_mm: Sequence[Point2D]) -> NextPointHint | None:
    """Predict the pixel of physical point ``len(points_px)`` from the pairs marked so far."""

    index = len(points_px)
    if index >= len(points_mm):
        return None
    mapping = fit_affine(points_mm[:index], points_px, min_spread=MIN_AFFINE_SPREAD_MM)
    if mapping is None:
        return None
    target = (float(points_mm[index][0]), float(points_mm[index][1]))
    return NextPointHint(index, target, mapping.apply(target))


@dataclass(frozen=True, slots=True)
class OrderCheck:
    """How far a marked point is from where the earlier points say it should be."""

    index: int
    target_mm: Point2D
    predicted_px: Point2D
    distance_mm: float
    suspicious: bool


def check_point_order(
    points_px: Sequence[Point2D], points_mm: Sequence[Point2D], index: int, *, limit_mm: float = ORDER_LIMIT_MM,
) -> OrderCheck | None:
    """Compare point ``index`` against an affine map fitted on the points before it."""

    if not 0 <= index < min(len(points_px), len(points_mm)):
        return None
    mapping = fit_affine(points_mm[:index], points_px[:index], min_spread=MIN_AFFINE_SPREAD_MM)
    if mapping is None or mapping.scale <= 0:
        return None
    target = (float(points_mm[index][0]), float(points_mm[index][1]))
    predicted = mapping.apply(target)
    distance = math.dist(predicted, points_px[index]) / mapping.scale
    return OrderCheck(index, target, predicted, distance, distance > limit_mm)


# --------------------------------------------------------- model comparison
def _centered(var: str, power: int, center: float) -> PolyFactor:
    return PolyFactor(var, power, center)


def candidate_specs(points_px: Sequence[Point2D]) -> tuple[CalibrationPolySpec, ...]:
    """Built-in candidates; the full polynomials are centered on the marked points for conditioning."""

    xs = [p[0] for p in points_px]
    ys = [p[1] for p in points_px]
    cx = float(round((min(xs) + max(xs)) / 2.0))
    cy = float(round((min(ys) + max(ys)) / 2.0))

    def full(order: int, label: str) -> CalibrationPolySpec:
        terms_x, terms_y = [], []
        names = iter("abcdefghijklmnopqrstuvwxyz")
        for total in range(1, order + 1):
            for power_y in range(total + 1):
                power_x = total - power_y
                factors = tuple(
                    factor for factor in (
                        _centered("x", power_x, cx) if power_x else None,
                        _centered("y", power_y, cy) if power_y else None,
                    ) if factor is not None
                )
                name = next(names)
                terms_x.append(PolyTerm(f"x{name}", factors))
                terms_y.append(PolyTerm(f"y{name}", factors))
        terms_x.append(PolyTerm("x0"))
        terms_y.append(PolyTerm("y0"))
        return CalibrationPolySpec(PolyDefinition("x_new", tuple(terms_x)), PolyDefinition("y_new", tuple(terms_y)), label)

    default = default_poly_spec()
    return (
        CalibrationPolySpec(default.x_def, default.y_def, "内置默认 (Yanfeng)"),
        full(1, "线性（仿射）"),
        full(2, "全二次"),
        full(3, "全三次"),
    )


@dataclass(frozen=True, slots=True)
class ModelScore:
    label: str
    terms: int
    fit_rmse_mm: float
    loo_rmse_mm: float
    loo_max_mm: float
    error: str = ""


def compare_models(
    points_px: Sequence[Point2D], points_mm: Sequence[Point2D], specs: Sequence[CalibrationPolySpec],
) -> tuple[ModelScore, ...]:
    scores = []
    for spec in specs:
        terms = len(spec.x_def.terms) + len(spec.y_def.terms)
        try:
            report = leave_one_out(points_px, points_mm, spec)
        except ValueError as exc:
            scores.append(ModelScore(spec.label, terms, math.nan, math.nan, math.nan, str(exc)))
            continue
        scores.append(ModelScore(spec.label, terms, report.fit_rmse_mm, report.rmse_mm, report.max_mm))
    return tuple(scores)


def recommend_model(scores: Sequence[ModelScore], current_label: str) -> str:
    """One sentence: keep the current polynomial unless another clearly predicts better."""

    current = next((score for score in scores if score.label == current_label and not score.error), None)
    valid = [score for score in scores if not score.error and math.isfinite(score.loo_rmse_mm)]
    if current is None or not valid:
        return "无法比较：当前多项式没有可用的留一结果"
    best = min(valid, key=lambda score: (score.loo_rmse_mm, score.terms))
    if best.label != current.label and best.loo_rmse_mm < current.loo_rmse_mm * MODEL_GAIN:
        return (
            f"「{best.label}」的留一误差 {best.loo_rmse_mm:.3f} mm，比当前 {current.loo_rmse_mm:.3f} mm "
            "低 10% 以上，可以考虑换用（需同步修改主程序的多项式配置）"
        )
    return f"保持当前多项式：没有哪个候选的留一误差比它低 10% 以上（当前 {current.loo_rmse_mm:.3f} mm）"


# -------------------------------------------------- calibration comparison
@dataclass(frozen=True, slots=True)
class FitParams:
    x_coefs: dict[str, float]
    y_coefs: dict[str, float]
    reference: Point2D | None


def parse_fit_params_text(text: str, spec: CalibrationPolySpec) -> FitParams:
    """Read a fit_params JSON written for ``spec`` (extra keys such as the hull are ignored)."""

    try:
        raw = json.loads(text)
    except ValueError as exc:
        raise ValueError(f"标定参数 JSON 无效（{exc}）") from exc
    if not isinstance(raw, dict):
        raise ValueError("标定参数 JSON 顶层必须是对象")
    coefs = []
    for defn in (spec.x_def, spec.y_def):
        values = raw.get(defn.name)
        needed = [term.coef for term in defn.terms]
        if not isinstance(values, dict) or any(name not in values for name in needed):
            raise ValueError(f"标定参数缺少 {defn.name} 的系数 {needed}，和当前多项式不一致")
        parsed = {}
        for name in needed:
            value = values[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"标定参数 {defn.name}.{name} 必须是有限数值")
            parsed[name] = float(value)
        coefs.append(parsed)
    reference = raw.get("_calibration_reference")
    if reference is not None:
        if not isinstance(reference, (list, tuple)) or len(reference) != 2:
            raise ValueError("_calibration_reference 必须是 [x, y]")
        reference = (float(reference[0]), float(reference[1]))
    return FitParams(coefs[0], coefs[1], reference)


@dataclass(frozen=True, slots=True)
class MappingShift:
    """Difference new − old over a pixel grid, split into affine parts and a remainder."""

    samples: int
    mean_shift_mm: Point2D
    max_difference_mm: float
    scale_x_percent: float
    scale_y_percent: float
    rotation_deg: float
    shear: float
    nonaffine_max_mm: float


def compare_mappings(
    spec_old: CalibrationPolySpec, old: FitParams, spec_new: CalibrationPolySpec, new: FitParams,
    region_px: tuple[float, float, float, float], *, steps: int = 15,
) -> MappingShift:
    """Map the same pixels with both calibrations and describe how the new one differs."""

    x0, y0, x1, y1 = region_px
    if not (x1 > x0 and y1 > y0) or steps < 2:
        raise ValueError("比较区域必须是非空矩形")
    old_mm, new_mm = [], []
    for row in range(steps):
        for column in range(steps):
            x = x0 + (x1 - x0) * column / (steps - 1)
            y = y0 + (y1 - y0) * row / (steps - 1)
            old_mm.append((evaluate_poly(spec_old.x_def, old.x_coefs, x, y), evaluate_poly(spec_old.y_def, old.y_coefs, x, y)))
            new_mm.append((evaluate_poly(spec_new.x_def, new.x_coefs, x, y), evaluate_poly(spec_new.y_def, new.y_coefs, x, y)))
    differences = [(n[0] - o[0], n[1] - o[1]) for o, n in zip(old_mm, new_mm)]
    count = len(differences)
    mean = (math.fsum(d[0] for d in differences) / count, math.fsum(d[1] for d in differences) / count)
    mapping = fit_affine(old_mm, new_mm)
    if mapping is None:
        raise ValueError("旧标定在这个区域内退化，无法比较")
    rotation = math.atan2(mapping.d - mapping.b, mapping.a + mapping.e)
    cos, sin = math.cos(rotation), math.sin(rotation)
    # Undo the rotation; what is left is per-axis scale plus shear.
    sx = cos * mapping.a + sin * mapping.d
    shear = cos * mapping.b + sin * mapping.e
    sy = -sin * mapping.b + cos * mapping.e
    remainder = max(math.dist(mapping.apply(o), n) for o, n in zip(old_mm, new_mm))
    return MappingShift(
        samples=count,
        mean_shift_mm=mean,
        max_difference_mm=max(math.hypot(*d) for d in differences),
        scale_x_percent=(sx - 1.0) * 100.0,
        scale_y_percent=(sy - 1.0) * 100.0,
        rotation_deg=math.degrees(rotation),
        shear=shear,
        nonaffine_max_mm=remainder,
    )


def describe_shift(shift: MappingShift) -> str:
    """Plain-language verdict for the field: did the camera (or the calibration) change?"""

    lines = [
        f"同一像素换算出的毫米：平均平移 ({shift.mean_shift_mm[0]:+.2f}, {shift.mean_shift_mm[1]:+.2f}) mm，"
        f"最大差 {shift.max_difference_mm:.2f} mm",
        f"比例变化 X {shift.scale_x_percent:+.2f}%、Y {shift.scale_y_percent:+.2f}%，旋转 {shift.rotation_deg:+.3f}°，"
        f"剪切 {shift.shear:+.4f}，非线性部分最大 {shift.nonaffine_max_mm:.2f} mm",
    ]
    big = (
        abs(shift.scale_x_percent) > 0.3 or abs(shift.scale_y_percent) > 0.3
        or abs(shift.rotation_deg) > 0.1 or shift.nonaffine_max_mm > 0.5
    )
    if abs(abs(shift.rotation_deg) - 90.0) < 10.0 or abs(shift.scale_x_percent) > 50 or abs(shift.scale_y_percent) > 50:
        lines.append("结论：两份标定的出图方向不同，不能直接比较")
    elif big:
        lines.append("结论：比例、旋转或非线性有明显变化，相机很可能动过（或者标定数据有问题），必须用新标定")
    else:
        lines.append("结论：只有平移（运行时由基准孔补偿），相机几何基本没变")
    return "\n".join(lines)


# ------------------------------------------------------------------- report
def render_report(
    *,
    title: str,
    created: str,
    image_name: str,
    spec_label: str,
    expressions: Sequence[str],
    loo: LeaveOneOutReport,
    regions: RegionStats,
    hull: Sequence[Point2D],
    points_mm: Sequence[Point2D],
    points_px: Sequence[Point2D],
    models: Sequence[ModelScore] = (),
    model_advice: str = "",
    shift_text: str = "",
    warnings: Sequence[str] = (),
) -> str:
    """Markdown report for archiving one calibration."""

    lines = [f"# {title}", "", f"- 生成时间：{created}", f"- 标定图：{image_name or '（未记录）'}",
             f"- 配对点：{len(points_mm)} 个", f"- 多项式：{spec_label}", ""]
    lines += ["## 精度", "",
              "| 指标 | RMSE | 中位数 | 最大 |", "|---|---|---|---|",
              f"| 拟合残差 | {loo.fit_rmse_mm:.3f} mm | {_median(loo.fit_errors_mm):.3f} mm | {_max(loo.fit_errors_mm):.3f} mm |",
              f"| 留一检验（更接近真实精度） | {loo.rmse_mm:.3f} mm | {loo.median_mm:.3f} mm | {loo.max_mm:.3f} mm |",
              "",
              f"- 靠边 {regions.band_mm:g} mm 以内的点 {regions.edge_count} 个，留一 RMSE {regions.edge_rmse_mm:.3f} mm；"
              f"中间 {regions.inner_count} 个，留一 RMSE {regions.inner_rmse_mm:.3f} mm", ""]
    lines += ["## 需要核对的点", ""]
    if loo.suspects:
        lines.append(f"留一误差超过 {loo.suspect_limit_mm:.2f} mm（中位数 + 4 倍稳健标准差，至少 0.5 mm）：")
        lines.append("")
        lines += ["| 序号 | 像素 | 物理 (mm) | 留一误差 |", "|---|---|---|---|"]
        for index in loo.suspects:
            px, mm = points_px[index], points_mm[index]
            lines.append(f"| {index + 1} | {px[0]:g}, {px[1]:g} | {mm[0]:.2f}, {mm[1]:.2f} | {loo.errors_mm[index]:.2f} mm |")
        lines += ["", "常见原因：点错了针孔、物理坐标抄错、或者这一针扎偏了（例如靠边压脚倾斜）。"]
    else:
        lines.append("没有明显偏大的点。")
    lines += ["", "## 误差最大的 10 个点（按留一误差）", "", "| 序号 | 拟合误差 | 留一误差 |", "|---|---|---|"]
    ranked = sorted(range(len(loo.errors_mm)), key=lambda i: (-(loo.errors_mm[i] if math.isfinite(loo.errors_mm[i]) else -1), i))
    for index in ranked[:10]:
        lines.append(f"| {index + 1} | {loo.fit_errors_mm[index]:.2f} mm | {loo.errors_mm[index]:.2f} mm |")
    if models:
        lines += ["", "## 多项式对比（留一检验）", "", "| 多项式 | 系数个数 | 拟合 RMSE | 留一 RMSE | 留一最大 |", "|---|---|---|---|---|"]
        for score in models:
            if score.error:
                lines.append(f"| {score.label} | {score.terms} | — | — | {score.error} |")
            else:
                lines.append(f"| {score.label} | {score.terms} | {score.fit_rmse_mm:.3f} | {score.loo_rmse_mm:.3f} | {score.loo_max_mm:.3f} |")
        if model_advice:
            lines += ["", model_advice]
    if shift_text:
        lines += ["", "## 和上一次标定对比", ""] + [f"- {line}" for line in shift_text.splitlines()]
    if hull:
        xs = [p[0] for p in hull]
        ys = [p[1] for p in hull]
        lines += ["", "## 标定覆盖范围", "",
                  f"物理坐标凸包 {len(hull)} 个顶点，X {min(xs):.1f}–{max(xs):.1f} mm，Y {min(ys):.1f}–{max(ys):.1f} mm。"
                  "缝线落在这个范围外属于外推，误差会变大。"]
    if warnings:
        lines += ["", "## 提示", ""] + [f"- {warning}" for warning in warnings if warning]
    if expressions:
        lines += ["", "## 拟合式", "", "```"] + list(expressions) + ["```"]
    return "\n".join(lines) + "\n"


__all__ = [
    "AffineMap", "FitParams", "LeaveOneOutReport", "MappingShift", "ModelScore", "NextPointHint", "OrderCheck",
    "RegionStats", "candidate_specs", "check_point_order", "compare_mappings", "compare_models",
    "convex_hull", "describe_shift", "distance_to_hull_edge", "fit_affine", "inside_hull",
    "leave_one_out", "parse_fit_params_text", "predict_next_point", "recommend_model", "region_stats",
    "render_report", "suspect_limit", "suspect_points",
]

