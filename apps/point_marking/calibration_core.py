"""Fit and analyze polynomial pixel-to-millimeter calibration from in-memory data."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import math
from typing import Mapping, Sequence


Point2D = tuple[float, float]


@dataclass(frozen=True, slots=True)
class PolyFactor:
    var: str
    power: int
    shift: float = 0.0


@dataclass(frozen=True, slots=True)
class PolyTerm:
    coef: str
    factors: tuple[PolyFactor, ...] = ()


@dataclass(frozen=True, slots=True)
class PolyDefinition:
    name: str
    terms: tuple[PolyTerm, ...]


@dataclass(frozen=True, slots=True)
class CalibrationPolySpec:
    x_def: PolyDefinition
    y_def: PolyDefinition
    label: str = "内置默认 (Yanfeng)"


@dataclass(frozen=True, slots=True)
class CalibrationPointResidual:
    index: int
    pixel: Point2D
    target_mm: Point2D
    predicted_mm: Point2D
    error_mm: float
    back_projected_px: Point2D | None


@dataclass(frozen=True, slots=True)
class CalibrationFitResult:
    spec: CalibrationPolySpec
    x_coefs: tuple[tuple[str, float], ...]
    y_coefs: tuple[tuple[str, float], ...]
    x_expression: str
    y_expression: str
    rmse_mm: float
    median_error_mm: float
    max_error_mm: float
    worst_index: int
    mse_x: float
    mse_y: float
    expansion_warning: str
    residuals: tuple[CalibrationPointResidual, ...]
    ranked_indices: tuple[int, ...]

    def params_dict(self) -> dict[str, dict[str, float]]:
        return {"x_new": dict(self.x_coefs), "y_new": dict(self.y_coefs)}


@dataclass(frozen=True, slots=True)
class CalibrationDataBundle:
    points_mm: tuple[Point2D, ...]
    points_px: tuple[Point2D, ...] | None
    source_format: str


def default_poly_spec() -> CalibrationPolySpec:
    x = PolyFactor("x", 1)
    y = PolyFactor("y", 1)
    return CalibrationPolySpec(
        PolyDefinition("x_new", (PolyTerm("a", (x,)), PolyTerm("b", (y,)), PolyTerm("f"))),
        PolyDefinition(
            "y_new",
            (
                PolyTerm("g", (x,)),
                PolyTerm("h", (y,)),
                PolyTerm("i", (PolyFactor("y", 2, 4096.0),)),
                PolyTerm("j", (PolyFactor("y", 3, 4096.0),)),
                PolyTerm("p"),
            ),
        ),
    )


def _finite_float(value: object, context: str) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            number = float(value)
        except OverflowError:
            pass
        else:
            if math.isfinite(number):
                return number
    raise ValueError(f"{context}必须是有限数值")


def _parse_definition(raw: dict, name: str) -> PolyDefinition:
    raw_terms = raw.get("terms")
    if not isinstance(raw_terms, list) or not raw_terms:
        raise ValueError(f"多项式 {name} 的 terms 必须是非空列表")
    terms = []
    names = set()
    for index, raw_term in enumerate(raw_terms, 1):
        context = f"多项式 {name} 第 {index} 项"
        coef = raw_term.get("coef") if isinstance(raw_term, dict) else None
        if not isinstance(coef, str) or not coef.strip():
            raise ValueError(f"{context}的 coef 必须是非空字符串")
        if coef in names:
            raise ValueError(f"{context}的系数名称 {coef} 重复")
        names.add(coef)
        raw_factors = raw_term.get("factors", [])
        if not isinstance(raw_factors, list):
            raise ValueError(f"{context}的 factors 必须是列表")
        factors = []
        for factor_index, raw_factor in enumerate(raw_factors, 1):
            factor_context = f"{context}的第 {factor_index} 个因子"
            if not isinstance(raw_factor, dict) or raw_factor.get("var") not in ("x", "y"):
                raise ValueError(f"{factor_context}的 var 必须是 x 或 y")
            power = raw_factor.get("pow")
            if type(power) is not int:
                raise ValueError(f"{factor_context}的 pow 必须是整数")
            shift = _finite_float(raw_factor.get("shift", 0.0), f"{factor_context}的 shift ")
            factors.append(PolyFactor(raw_factor["var"], power, shift))
        terms.append(PolyTerm(coef, tuple(factors)))
    return PolyDefinition(name, tuple(terms))


def parse_poly_spec_text(text: str, *, label: str = "") -> CalibrationPolySpec:
    try:
        raw = json.loads(text)
    except ValueError as exc:
        raise ValueError(f"多项式配置 JSON 无效（{exc}）") from exc
    polynomials = raw.get("polynomials") if isinstance(raw, dict) else None
    if not isinstance(polynomials, list) or len(polynomials) != 2:
        raise ValueError("polynomials 必须包含 x_new 和 y_new 两个多项式")
    definitions = {}
    for polynomial in polynomials:
        name = polynomial.get("name") if isinstance(polynomial, dict) else None
        if name not in ("x_new", "y_new") or name in definitions:
            raise ValueError("多项式名称必须是 x_new 和 y_new，且各出现一次")
        definitions[name] = _parse_definition(polynomial, name)
    return CalibrationPolySpec(definitions["x_new"], definitions["y_new"], label)


def _point(value: object, context: str) -> Point2D:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{context}必须包含两个坐标")
    return _finite_float(value[0], f"{context}的 x "), _finite_float(value[1], f"{context}的 y ")


def _points(values: Sequence[Point2D], context: str) -> tuple[Point2D, ...]:
    if len(values) == 0:
        raise ValueError(f"{context}不能为空")
    return tuple(_point(value, f"{context}第 {index} 个点") for index, value in enumerate(values, 1))


def parse_physical_points_json(text: str) -> tuple[Point2D, ...]:
    try:
        values = json.loads(text)
    except ValueError as exc:
        raise ValueError(f"物理坐标 JSON 无效（{exc}）") from exc
    if not isinstance(values, list):
        raise ValueError("物理坐标 JSON 必须是二维列表")
    return _points(values, "物理坐标列表")


def _point_assignments(tree: ast.Module) -> dict[str, ast.expr]:
    assignments = {}
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            targets = statement.targets
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
            targets = (statement.target,)
        else:
            continue
        for target in targets:
            if isinstance(target, ast.Name) and target.id in ("listA", "listB"):
                assignments[target.id] = statement.value
    return assignments


def _data_from_assignments(assignments: Mapping[str, ast.expr]) -> CalibrationDataBundle:
    if "listA" not in assignments:
        raise ValueError("标定数据缺少顶层 listA（物理坐标）赋值")
    point_sets = {}
    for name, node in assignments.items():
        try:
            values = ast.literal_eval(node)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"{name} 必须是坐标列表或元组字面量") from exc
        if not isinstance(values, (list, tuple)):
            raise ValueError(f"{name} 必须是坐标列表或元组")
        point_sets[name] = _points(values, name)
    return CalibrationDataBundle(point_sets["listA"], point_sets.get("listB"), "calibration_data_py")


def parse_calibration_data_py(text: str) -> CalibrationDataBundle:
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        raise ValueError(f"标定数据 Python 语法无效（第 {exc.lineno} 行）") from exc
    return _data_from_assignments(_point_assignments(tree))


def parse_calibration_input_text(text: str, *, filename_hint: str = "") -> CalibrationDataBundle:
    if filename_hint.lower().endswith(".py"):
        return parse_calibration_data_py(text)
    try:
        points_mm = parse_physical_points_json(text)
    except ValueError as json_error:
        try:
            tree = ast.parse(text)
        except SyntaxError:
            raise json_error from None
        assignments = _point_assignments(tree)
        if "listA" not in assignments:
            raise
        return _data_from_assignments(assignments)
    return CalibrationDataBundle(points_mm, None, "json")


def parse_reference_point_text(text: str) -> Point2D | None:
    text = text.strip()
    if not text:
        return None
    try:
        if "," in text or text.startswith(("[", "(")):
            value = ast.literal_eval(text)
        else:
            value = tuple(float(part) for part in text.split())
    except (SyntaxError, ValueError) as exc:
        raise ValueError("基准点格式无效，请输入两个数值，例如 12.5, 34") from exc
    return _point(value, "基准点")


def _factor_base(factor: PolyFactor, x: float, y: float) -> float:
    return (x if factor.var == "x" else y) - factor.shift


def _term_value(term: PolyTerm, x: float, y: float) -> float:
    return math.prod(_factor_base(factor, x, y) ** factor.power for factor in term.factors)


def term_values(defn: PolyDefinition, x: float, y: float) -> tuple[float, ...]:
    """Values of every term of ``defn`` at one pixel, in term order (one design-matrix row)."""

    return tuple(_term_value(term, x, y) for term in defn.terms)


def evaluate_poly(defn: PolyDefinition, coefs: Mapping[str, float], x: float, y: float) -> float:
    return math.fsum(coefs[term.coef] * _term_value(term, x, y) for term in defn.terms)


def _derivative(
    defn: PolyDefinition, coefs: Mapping[str, float], x: float, y: float, var: str
) -> float:
    contributions = []
    for term in defn.terms:
        for index, factor in enumerate(term.factors):
            if factor.var != var or factor.power == 0:
                continue
            derivative = factor.power * _factor_base(factor, x, y) ** (factor.power - 1)
            other_factors = math.prod(
                _factor_base(other, x, y) ** other.power
                for other_index, other in enumerate(term.factors)
                if other_index != index
            )
            contributions.append(coefs[term.coef] * derivative * other_factors)
    return math.fsum(contributions)


def evaluate_jacobian(
    spec: CalibrationPolySpec, x_coefs: Mapping[str, float], y_coefs: Mapping[str, float],
    x: float, y: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    return (
        (_derivative(spec.x_def, x_coefs, x, y, "x"), _derivative(spec.x_def, x_coefs, x, y, "y")),
        (_derivative(spec.y_def, y_coefs, x, y, "x"), _derivative(spec.y_def, y_coefs, x, y, "y")),
    )


def newton_inverse(
    spec: CalibrationPolySpec, x_coefs: Mapping[str, float], y_coefs: Mapping[str, float],
    target_x: float, target_y: float, initial_guess: Point2D, *,
    tol: float = 1e-6, max_iter: int = 50,
) -> Point2D | None:
    def residual(x: float, y: float) -> Point2D:
        if not (math.isfinite(x) and math.isfinite(y)):
            return math.inf, math.inf
        try:
            return (
                evaluate_poly(spec.x_def, x_coefs, x, y) - target_x,
                evaluate_poly(spec.y_def, y_coefs, x, y) - target_y,
            )
        except (ArithmeticError, ValueError):
            return math.inf, math.inf

    x, y = initial_guess
    rx, ry = residual(x, y)
    error = math.hypot(rx, ry)
    if not math.isfinite(error):
        return None
    for _ in range(max_iter):
        if error < tol:
            return x, y
        try:
            (a, b), (c, d) = evaluate_jacobian(spec, x_coefs, y_coefs, x, y)
        except (ArithmeticError, ValueError):
            return None
        det = a * d - b * c
        if not math.isfinite(det) or abs(det) < 1e-18:
            return None
        dx = (d * rx - b * ry) / det
        dy = (a * ry - c * rx) / det
        if not (math.isfinite(dx) and math.isfinite(dy)):
            return None

        for halvings in range(7):
            alpha = 0.5**halvings
            next_x, next_y = x - alpha * dx, y - alpha * dy
            next_rx, next_ry = residual(next_x, next_y)
            next_error = math.hypot(next_rx, next_ry)
            if next_error < error:
                x, y = next_x, next_y
                rx, ry = next_rx, next_ry
                error = next_error
                break
        else:
            return None
    return (x, y) if error < tol else None


def _format_factor(factor: PolyFactor) -> str:
    base = factor.var
    if abs(factor.shift) >= 1e-12:
        base = f"({base}{-factor.shift:+.6g})"
    return base if factor.power == 1 else f"{base}^{factor.power}"


def format_expression(defn: PolyDefinition, coefs: Mapping[str, float]) -> str:
    terms = [
        "*".join((f"{coefs[term.coef]:+.6e}", *(_format_factor(factor) for factor in term.factors)))
        for term in defn.terms
    ]
    return f"{defn.name} = {' '.join(terms) or '0'}"


def _fit_poly(
    defn: PolyDefinition, pixels: Sequence[Point2D], targets: Sequence[Point2D], axis: int,
) -> dict[str, float]:
    """Solve least squares by Householder QR on unit-norm design columns."""
    singular_message = f"多项式 {defn.name} 的设计矩阵秩不足，无法求出唯一系数"
    try:
        columns = [[_term_value(term, *pixel) for pixel in pixels] for term in defn.terms]
        scales = [math.hypot(*column) for column in columns]
    except ArithmeticError as exc:
        raise ValueError(f"多项式 {defn.name} 的设计矩阵存在无效数值") from exc
    if not all(math.isfinite(scale) for scale in scales):
        raise ValueError(f"多项式 {defn.name} 的设计矩阵存在非有限数值")
    if 0.0 in scales:
        raise ValueError(singular_message)

    columns = [[value / scale for value in column] for column, scale in zip(columns, scales)]
    rhs = [point[axis] for point in targets]
    rank_tol = math.ulp(1.0) * len(pixels)
    for index, column in enumerate(columns):
        tail = column[index:]
        norm = math.hypot(*tail)
        if norm <= rank_tol:
            raise ValueError(singular_message)
        diagonal = -math.copysign(norm, tail[0])
        tail[0] -= diagonal
        reflector_norm = math.hypot(*tail)
        reflector = [value / reflector_norm for value in tail]

        # Only the trailing column entries are needed for the next reflection.
        # Keep each completed R row in the original column storage.
        for vector in (*columns[index + 1:], rhs):
            projection = math.fsum(
                weight * vector[row] for row, weight in enumerate(reflector, index)
            )
            for row, weight in enumerate(reflector, index):
                vector[row] -= 2.0 * weight * projection
        column[index] = diagonal

    solved = [0.0] * len(columns)
    for row in reversed(range(len(columns))):
        remainder = math.fsum(
            columns[column][row] * solved[column] for column in range(row + 1, len(columns))
        )
        solved[row] = (rhs[row] - remainder) / columns[row][row]
    coefs = {term.coef: value / scale for term, value, scale in zip(defn.terms, solved, scales)}
    if not all(math.isfinite(value) for value in coefs.values()):
        raise ValueError(f"多项式 {defn.name} 的拟合系数存在非有限数值")
    return coefs


def _expansion_warning(spec: CalibrationPolySpec, y_min: float, y_max: float) -> str:
    shift = next(
        (
            factor.shift
            for defn in (spec.x_def, spec.y_def)
            for term in defn.terms
            for factor in term.factors
            if factor.var == "y" and factor.shift != 0.0
        ),
        None,
    )
    margin = max((y_max - y_min) * 0.5, 200.0)
    if shift is None or y_min - margin <= shift <= y_max + margin:
        return ""
    return (
        f"多项式把 y 展开在 {shift:.0f} 附近，标定像素 y 实际在 {y_min:.0f}–{y_max:.0f}，"
        "二次、三次项挤在一起，局部容易被拉偏"
    )


def fit_calibration(
    points_px: Sequence[Point2D], points_mm: Sequence[Point2D], spec: CalibrationPolySpec | None = None,
) -> CalibrationFitResult:
    if len(points_px) != len(points_mm):
        raise ValueError("像素点和物理点的数量必须相同")
    pixels = _points(points_px, "像素坐标列表")
    targets = _points(points_mm, "物理坐标列表")
    spec = default_poly_spec() if spec is None else spec
    count = len(pixels)
    required = max(len(spec.x_def.terms), len(spec.y_def.terms))
    if count < required:
        raise ValueError(f"标定点数量不足，至少需要 {required} 个配对点")

    x_coefs = _fit_poly(spec.x_def, pixels, targets, 0)
    y_coefs = _fit_poly(spec.y_def, pixels, targets, 1)
    xs, ys = zip(*pixels)
    y_min, y_max = min(ys), max(ys)
    span = max(max(xs) - min(xs), y_max - y_min, 1.0)
    jump_limit = max(span * 1.5, 50.0)
    residuals = []
    x_errors = []
    y_errors = []
    for index, (pixel, target) in enumerate(zip(pixels, targets)):
        predicted = (
            evaluate_poly(spec.x_def, x_coefs, *pixel),
            evaluate_poly(spec.y_def, y_coefs, *pixel),
        )
        dx, dy = predicted[0] - target[0], predicted[1] - target[1]
        x_errors.append(dx)
        y_errors.append(dy)
        back = newton_inverse(spec, x_coefs, y_coefs, *target, initial_guess=pixel)
        if back is not None and not math.dist(back, pixel) < jump_limit:
            back = None
        residuals.append(
            CalibrationPointResidual(index, pixel, target, predicted, math.hypot(dx, dy), back)
        )

    mse_x = math.fsum(dx * dx for dx in x_errors) / count
    mse_y = math.fsum(dy * dy for dy in y_errors) / count
    ranked = tuple(sorted(range(count), key=lambda index: (-residuals[index].error_mm, index)))
    median_error = residuals[ranked[count // 2]].error_mm
    if count % 2 == 0:
        median_error = (median_error + residuals[ranked[count // 2 - 1]].error_mm) / 2.0
    return CalibrationFitResult(
        spec=spec,
        x_coefs=tuple(x_coefs.items()),
        y_coefs=tuple(y_coefs.items()),
        x_expression=format_expression(spec.x_def, x_coefs),
        y_expression=format_expression(spec.y_def, y_coefs),
        rmse_mm=math.sqrt(mse_x + mse_y),
        median_error_mm=median_error,
        max_error_mm=residuals[ranked[0]].error_mm,
        worst_index=ranked[0],
        mse_x=mse_x,
        mse_y=mse_y,
        expansion_warning=_expansion_warning(spec, y_min, y_max),
        residuals=tuple(residuals),
        ranked_indices=ranked,
    )


def render_fit_params_json(
    result: CalibrationFitResult, *, reference_point: Point2D | None = None,
    hull_mm: Sequence[Point2D] | None = None,
) -> str:
    """fit_params JSON for the main program.

    ``_calibration_hull_mm`` (optional) is the convex hull of the physical
    points; readers that only evaluate the polynomials ignore it.
    """

    params: dict[str, object] = {}
    params.update(result.params_dict())
    if reference_point is not None:
        params["_calibration_reference"] = _point(reference_point, "基准点")
    if hull_mm:
        params["_calibration_hull_mm"] = [
            [round(x, 3), round(y, 3)] for x, y in _points(hull_mm, "标定覆盖范围")
        ]
    return json.dumps(params, indent=2, ensure_ascii=False)


def _format_coord(value: float) -> str:
    if value.is_integer():
        return str(int(value))
    return repr(value)


def render_calibration_data_py(points_mm: Sequence[Point2D], points_px: Sequence[Point2D]) -> str:
    lines = []
    for name, points in (("listB", points_px), ("listA", points_mm)):
        lines.append(f"{name} = [")
        for index, (x, y) in enumerate(_points(points, name), 1):
            lines.append(f"    [{_format_coord(x)}, {_format_coord(y)}],  # {index}")
        lines.extend(("]", ""))
    return "\n".join(lines) + "\n"
