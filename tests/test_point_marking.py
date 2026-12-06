"""Tests for ordered point marking and the Qt calibration workflow."""
from __future__ import annotations

import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from apps.point_marking.calibration_core import default_poly_spec, parse_calibration_data_py
from apps.point_marking.point_core import (
    append_point,
    build_payload,
    build_snapshot,
    clamp_point,
    describe_points,
    insert_point,
    move_point,
    normalize_point,
    parse_export_text,
    point_label,
    remove_point,
    render_export_text,
)
from cosmos_toolbox.capability_catalog import (
    WorkspaceCapabilityFact,
    plan_default_capabilities,
)


# --------------------------------------------------------------------- core
def test_points_keep_click_order():
    points = append_point(append_point((), 10, 20), 30, 40)
    assert points == ((10, 20), (30, 40))
    assert build_payload(points) == ((10, 20), (30, 40))


def test_export_payload_is_a_two_level_list():
    text = render_export_text(build_payload(((1, 2), (3, 4))))
    assert text == "[\n  [1, 2],\n  [3, 4]\n]"
    assert text.startswith("[")


def test_snapshot_carries_points_payload_and_text():
    snapshot = build_snapshot(((5, 6),))
    assert snapshot.count == 1
    assert snapshot.payload == ((5, 6),)
    assert snapshot.text == "[\n  [5, 6]\n]"


def test_insert_remove_and_move_keep_order():
    points = insert_point(((1, 1), (3, 3)), 1, 2, 2)
    assert points == ((1, 1), (2, 2), (3, 3))
    assert remove_point(points, 1) == ((1, 1), (3, 3))
    assert move_point(points, 0, 9, 9) == ((9, 9), (2, 2), (3, 3))
    assert remove_point(points, 99) == points
    assert move_point(points, -1, 9, 9) == points


def test_normalize_and_clamp_use_source_pixels():
    assert normalize_point(10.4, 20.6) == (10, 21)
    assert clamp_point((900, 900), 100, 80) == (99, 79)
    assert clamp_point((-5, -5), 100, 80) == (0, 0)
    assert clamp_point((5, 5), 0, 0) == (5, 5)


def test_parse_export_text_round_trip():
    points, error = parse_export_text(render_export_text(((1, 2), (3, 4))))
    assert error == ""
    assert points == ((1, 2), (3, 4))


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("", "内容为空"),
        ("{", "JSON 解析失败"),
        ('{"a": 1}', "顶层必须是一个列表"),
        ("[[1, 2, 3]]", "第 1 项必须是 [x, y]"),
        ('[["a", 2]]', "第 1 项必须是数字"),
        ("[[true, 2]]", "第 1 项必须是数字"),
    ],
)
def test_parse_export_text_rejects_invalid_documents(text, fragment):
    points, error = parse_export_text(text)
    assert points == ()
    assert fragment in error


def test_labels_and_description():
    assert point_label(0) == "1"
    assert "尚未标注任何点" in describe_points(())
    assert "共 2 个点" in describe_points(((1, 2), (3, 4)))


# -------------------------------------------------------------- capability
def test_capability_catalog_exposes_the_point_mark_activity():
    planned = plan_default_capabilities(
        (WorkspaceCapabilityFact("image", "图像", "图像工作区"),),
        include_project_capabilities=True,
    )
    entry = next(item for item in planned if item.spec.key == "annotation.point_mark")
    assert entry.page_factory_key == "labeling_tool:point_mark"
    assert entry.spec.visible is True


# --------------------------------------------------------------------- page
@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def image_path(tmp_path):
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    image[:, :] = (40, 90, 160)
    path = tmp_path / "sample.png"
    assert cv2.imwrite(str(path), image)
    return path


def test_page_marks_points_in_click_order_and_exports_two_level_list(app, image_path):
    from apps.labeling_ui.app.tools.point_mark_page import PointMarkPage

    page = PointMarkPage(None)
    page.resize(1100, 700)
    page.show()
    app.processEvents()

    page._load_image(str(image_path))
    assert page._canvas.has_image
    assert page._canvas.source_size == (320, 240)

    page._add_point(10, 20)
    page._add_point(30, 40)
    assert page._points == ((10, 20), (30, 40))
    assert page._export_text() == "[\n  [10, 20],\n  [30, 40]\n]"
    assert page._table.rowCount() == 2
    assert page._table.item(0, 0).text() == "1"
    assert page._table.item(1, 1).text() == "30"

    page._delete_selected()
    assert page._points == ((10, 20),)

    page._undo()
    assert page._points == ((10, 20), (30, 40))

    page._clear_points()
    assert page._points == ()
    page.close()


@pytest.fixture
def canvas_page(app, image_path):
    from apps.labeling_ui.app.tools.point_mark_page import PointMarkPage

    page = PointMarkPage(None)
    page.resize(1100, 700)
    page.show()
    app.processEvents()
    page._load_image(str(image_path))
    page._canvas.resize(700, 500)
    page._canvas.fit_to_view()
    app.processEvents()
    yield page
    page.close()


def test_canvas_click_maps_to_source_pixel_and_zoom_works(canvas_page):
    page = canvas_page
    canvas = page._canvas
    before = canvas.zoom
    first, second = (30, 20), (100, 90)
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=canvas._source_to_screen(first).toPoint())
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=canvas._source_to_screen(second).toPoint())
    assert page._points == (first, second)
    assert page._selected_index == 1

    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=canvas._source_to_screen(first).toPoint())
    assert page._points == (first, second)
    assert page._selected_index == 0

    canvas.zoom_by(1.2)
    assert canvas.zoom > before
    canvas.reset_zoom()
    assert canvas.zoom == 1.0


def test_drag_updates_ordered_points_table_and_preview_and_undoes_in_one_step(canvas_page):
    page = canvas_page
    canvas = page._canvas
    original = ((20, 30), (80, 90), (200, 160))
    for point in original:
        page._add_point(*point)
    history_before = page._history.copy()
    start = canvas._source_to_screen(original[1]).toPoint()

    QTest.mouseMove(canvas, start)
    assert canvas.cursor().shape() == Qt.CursorShape.OpenHandCursor
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
    assert canvas.cursor().shape() == Qt.CursorShape.ClosedHandCursor

    for x, y in ((100, 110), (120, 130)):
        QTest.mouseMove(canvas, canvas._source_to_screen((x, y)).toPoint())
        assert page._points == (original[0], (x, y), original[2])
        assert [page._table.item(1, column).text() for column in range(3)] == ["2", str(x), str(y)]
        assert parse_export_text(page._preview.toPlainText()) == (page._points, "")
        assert page._selected_index == canvas._selected_index == 1
        assert [row.row() for row in page._table.selectionModel().selectedRows()] == [1]
        assert page._history == history_before

    final = (140, 150)
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=canvas._source_to_screen(final).toPoint())
    assert page._points == (original[0], final, original[2])
    assert page._table.currentRow() == 1
    assert canvas.cursor().shape() == Qt.CursorShape.OpenHandCursor
    assert page._history == [*history_before, original]
    assert page._status.text() == "已移动第 2 个点到 (140, 150)"

    page._undo_button.click()
    assert page._points == original
    assert page._history == history_before
    assert parse_export_text(page._preview.toPlainText()) == (original, "")


def test_drag_clamps_to_image_bounds(canvas_page):
    page = canvas_page
    canvas = page._canvas
    page._add_point(100, 100)

    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=canvas._source_to_screen((100, 100)).toPoint())
    QTest.mouseMove(canvas, canvas._source_to_screen((-5, -5)).toPoint())
    assert page._points == ((0, 0),)
    assert page._cursor_label.text() == "光标位置 (0, 0)"

    outside = canvas._source_to_screen((325, 245)).toPoint()
    QTest.mouseMove(canvas, outside)
    assert page._points == ((319, 239),)
    assert page._cursor_label.text() == "光标位置 (319, 239)"
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=outside)
    assert page._points == ((319, 239),)


@pytest.mark.parametrize("drag_away", [False, True])
def test_selecting_point_or_dragging_back_keeps_undo_history(canvas_page, drag_away):
    page = canvas_page
    canvas = page._canvas
    page._add_point(50, 60)
    page._add_point(180, 190)
    history_before = page._history.copy()
    start = canvas._source_to_screen((50, 60)).toPoint() + QPoint(4, 2)

    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
    if drag_away:
        QTest.mouseMove(canvas, canvas._source_to_screen((100, 110)).toPoint())
        assert page._points[0] == (100, 110)
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=start)

    assert page._selected_index == canvas._selected_index == 0
    assert [row.row() for row in page._table.selectionModel().selectedRows()] == [0]
    assert page._points == ((50, 60), (180, 190))
    assert page._history == history_before


def test_right_click_removes_the_point_under_the_cursor(app, image_path):
    from apps.labeling_ui.app.tools.point_mark_page import PointMarkPage

    page = PointMarkPage(None)
    page.resize(1100, 700)
    page.show()
    app.processEvents()
    page._load_image(str(image_path))
    page._canvas.resize(700, 500)
    page._canvas.fit_to_view()
    app.processEvents()

    page._add_point(120, 90)
    screen = page._canvas._source_to_screen((120, 90))
    QTest.mouseClick(
        page._canvas,
        Qt.MouseButton.RightButton,
        Qt.KeyboardModifier.NoModifier,
        QPoint(int(screen.x()), int(screen.y())),
    )
    assert page._points == ()
    page.close()


@pytest.fixture
def calibration_inputs(tmp_path):
    true_pixels = tuple((x, y) for y in (30, 80, 135, 195) for x in (35, 110, 185, 265))
    physical = tuple((0.6 * x + 0.1 * y + 12, -0.2 * x + 0.8 * y + 4) for x, y in true_pixels)
    outlier = 5
    marked_pixels = list(true_pixels)
    marked_pixels[outlier] = (152, 80)
    path = tmp_path / "calibration_data.py"
    path.write_text(f"listA = {physical!r}\nlistB = {marked_pixels!r}\n", encoding="utf-8")
    return path, tuple(marked_pixels), true_pixels, physical, outlier


def test_calibration_import_ranks_residuals_and_paints_overlay(canvas_page, calibration_inputs, app):
    page = canvas_page
    path, marked_pixels, _, physical, outlier = calibration_inputs
    assert page._side_tabs.currentIndex() == 0
    assert page._cal_data_label.text() == "物理点：0 个 · 多项式：内置默认 (Yanfeng)"
    assert page.load_calibration_data_file(str(path))
    app.processEvents()

    result = page._fit_result
    assert result is not None
    assert page._side_tabs.currentIndex() == 1
    assert page._points == marked_pixels
    assert page._physical_points == physical
    assert f"物理点：{len(physical)} 个" in page._cal_data_label.text()
    assert page._error_table.rowCount() == len(physical)
    indices = [page._error_table.item(row, 0).data(Qt.ItemDataRole.UserRole)
               for row in range(page._error_table.rowCount())]
    assert tuple(indices) == result.ranked_indices
    assert indices[0] == outlier
    errors = [float(page._error_table.item(row, 1).text()) for row in range(len(indices))]
    assert errors == sorted(errors, reverse=True)
    assert f"RMSE: {result.rmse_mm:.3f} mm" in page._cal_metrics_label.text()
    assert f"(#{outlier + 1})" in page._cal_metrics_label.text()
    assert page._cal_metrics_label.toolTip() == f"{result.x_expression}\n{result.y_expression}"
    assert page._cal_warning_banner.isVisible()
    banner = page._cal_warning_banner.label.text()
    assert banner.startswith(result.expansion_warning)
    assert f"#{outlier + 1}（" in banner and "请核对" in banner
    assert page._loo is not None and page._loo.suspects == (outlier,)
    loo_cell = page._error_table.item(0, 2).text()
    assert loo_cell.endswith("请核对") and float(loo_cell.split()[0]) == pytest.approx(
        page._loo.errors_mm[outlier], abs=1e-4)
    assert "留一检验: RMSE" in page._cal_metrics_label.text()

    canvas = page._canvas
    canvas.fit_to_view()
    assert canvas._calibration_result is result
    back_projection = result.residuals[outlier].back_projected_px
    assert back_projection is not None
    marker = canvas._source_to_screen(marked_pixels[outlier])
    target = canvas._source_to_screen(back_projection)
    arrow_midpoint = ((marker + target) / 2).toPoint()
    overlay = canvas.grab()
    page._show_overlay_checkbox.click()
    assert canvas._calibration_result is result
    plain = canvas.grab()
    assert overlay.toImage() != plain.toImage()
    for position in (target.toPoint(), arrow_midpoint):
        offset = (QPointF(position) * overlay.devicePixelRatio()).toPoint()
        assert overlay.toImage().pixelColor(offset) != plain.toImage().pixelColor(offset)
    page._show_overlay_checkbox.click()
    assert canvas.grab().toImage() == overlay.toImage()


def test_focus_drag_refit_and_undo_restore_calibration(canvas_page, calibration_inputs, app):
    page = canvas_page
    path, marked_pixels, true_pixels, _, outlier = calibration_inputs
    assert page.load_calibration_data_file(str(path))
    app.processEvents()
    initial_result = page._fit_result
    assert initial_result.worst_index == outlier

    error_table = page._error_table
    second_row = error_table.visualItemRect(error_table.item(1, 0)).center()
    QTest.mouseClick(error_table.viewport(), Qt.MouseButton.LeftButton, pos=second_row)
    assert page._selected_index == initial_result.ranked_indices[1]
    worst_row = error_table.visualItemRect(error_table.item(0, 0)).center()
    QTest.mouseClick(error_table.viewport(), Qt.MouseButton.LeftButton, pos=worst_row)
    QTest.mouseDClick(error_table.viewport(), Qt.MouseButton.LeftButton, pos=worst_row)
    assert page._selected_index == page._canvas._selected_index == outlier
    assert [row.row() for row in page._table.selectionModel().selectedRows()] == [outlier]
    assert [row.row() for row in error_table.selectionModel().selectedRows()] == [0]
    canvas = page._canvas
    assert canvas.zoom >= 1.5
    center = QPointF(canvas.width() / 2, canvas.height() / 2)
    assert canvas._source_to_screen(marked_pixels[outlier]) == center

    start = center.toPoint()
    destination = canvas._source_to_screen(true_pixels[outlier]).toPoint()
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(canvas, destination)
    assert page._points == true_pixels
    assert page._fit_result is canvas._calibration_result is initial_result
    assert not page._history
    assert not canvas.grab().isNull()
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=destination)
    assert page._fit_result is not initial_result
    assert page._fit_result.rmse_mm < initial_result.rmse_mm
    assert page._fit_result.max_error_mm < initial_result.max_error_mm
    assert page._fit_result.rmse_mm < 1e-6
    assert page._history == [marked_pixels]

    page._undo_button.click()
    assert page._points == marked_pixels
    assert page._fit_result.rmse_mm == pytest.approx(initial_result.rmse_mm)
    assert page._fit_result.max_error_mm == pytest.approx(initial_result.max_error_mm)
    page._focus_worst_button.click()
    assert page._selected_index == outlier
    assert canvas._source_to_screen(marked_pixels[outlier]) == center


def test_calibration_exports_reference_params_and_round_trip(canvas_page, calibration_inputs, tmp_path):
    page = canvas_page
    path, marked_pixels, _, physical, _ = calibration_inputs
    assert page.load_calibration_data_file(str(path))
    assert page._export_cal_data_button.isEnabled()
    assert page._export_fit_params_button.isEnabled()

    params = tmp_path / "fit_params.json"
    page._ref_point_edit.setText("3369.92, 491.03")
    assert page.export_fit_params_to(str(params))
    contents = params.read_text(encoding="utf-8")
    assert contents.endswith("\n")
    data = json.loads(contents)
    hull = data.pop("_calibration_hull_mm")
    assert data == {**page._fit_result.params_dict(), "_calibration_reference": [3369.92, 491.03]}
    assert len(hull) == 4  # the outer corners of the 4x4 grid of physical points
    page._ref_point_edit.setText("bad reference")
    assert not page.export_fit_params_to(str(params))
    assert "基准点" in page._status.text()
    assert params.read_text(encoding="utf-8") == contents
    page._ref_point_edit.clear()
    assert page.export_fit_params_to(str(params))
    without_reference = json.loads(params.read_text(encoding="utf-8"))
    without_reference.pop("_calibration_hull_mm")
    assert without_reference == page._fit_result.params_dict()

    exported = tmp_path / "round_trip.py"
    assert page.export_calibration_data_to(str(exported))
    bundle = parse_calibration_data_py(exported.read_text(encoding="utf-8"))
    assert bundle.points_px == marked_pixels
    assert bundle.points_mm == physical
    assert page.load_calibration_data_file(str(exported), replace_pixels=False)
    assert page._fit_result.params_dict() == without_reference


def test_calibration_mismatch_custom_polynomial_and_lifecycle(canvas_page, calibration_inputs, image_path, tmp_path):
    page = canvas_page
    path, marked_pixels, _, physical, outlier = calibration_inputs
    assert page.load_calibration_data_file(str(path))
    page._remove_point_at(outlier)
    assert page._fit_result is page._canvas._calibration_result is None
    assert page._error_table.rowCount() == 0
    assert "RMSE: —" in page._cal_metrics_label.text()
    assert not page._cal_metrics_label.toolTip()
    assert f"像素点 {len(physical) - 1} 个，物理点 {len(physical)} 个" in page._cal_warning_banner.label.text()
    assert not page._export_fit_params_button.isEnabled()
    assert not page._export_cal_data_button.isEnabled()
    assert not page._focus_worst_button.isEnabled()

    spec_path = tmp_path / "polynomials_fit.json"
    spec_path.write_text(json.dumps({"polynomials": [
        {"name": "x_new", "terms": [{"coef": "x_scale", "factors": [{"var": "x", "pow": 1}]},
                                    {"coef": "x_offset"}]},
        {"name": "y_new", "terms": [{"coef": "y_scale", "factors": [{"var": "y", "pow": 1}]},
                                    {"coef": "y_offset"}]},
    ]}), encoding="utf-8")
    assert page.load_poly_spec_file(str(spec_path))
    assert page._fit_result is None
    page._undo()
    assert page._fit_result.spec.label == spec_path.name
    assert page._cal_warning_banner.isHidden()
    assert spec_path.name in page._cal_data_label.text()
    assert set(dict(page._fit_result.x_coefs)) == {"x_scale", "x_offset"}

    page._auto_refit_checkbox.click()
    page._clear_points()
    assert page._cal_warning_banner.isHidden()
    page._undo()
    assert page._fit_result is None
    assert page._points == marked_pixels
    assert page._export_cal_data_button.isEnabled()
    page._fit_cal_button.click()
    assert page._fit_result.spec.label == spec_path.name
    previous_fit = page._fit_result
    assert page.load_poly_spec_file(str(spec_path))
    assert page._fit_result is not previous_fit

    page._load_image(str(image_path))
    assert page._physical_points == physical
    assert page._poly_spec.label == spec_path.name
    assert page._fit_result is page._canvas._calibration_result is None
    page.shutdown()
    assert page._physical_points == ()
    assert page._poly_spec == default_poly_spec()


def test_calibration_pixel_replacement_prompt_normalizes_clamps_and_keeps_undo(canvas_page, tmp_path, monkeypatch):
    page = canvas_page
    page._add_point(18, 22)
    original_history = page._history.copy()
    path = tmp_path / "calibration_data.py"
    path.write_text("listA = [[1, 2]]\nlistB = [[10.6, 300.1]]\n", encoding="utf-8")
    prompts = []

    def decline(_parent, _title, message):
        prompts.append(message)
        return QMessageBox.StandardButton.No

    monkeypatch.setattr(QMessageBox, "question", decline)
    assert page.load_calibration_data_file(str(path))
    assert "listB" in prompts[0]
    assert page._points == ((18, 22),)
    assert page._history == original_history
    assert "至少需要" in page._cal_warning_banner.label.text()
    assert page.load_calibration_data_file(str(path), replace_pixels=True)
    assert len(prompts) == 1
    assert page._points == ((11, 239),)
    assert page._selected_index == -1
    assert page._physical_points == ((1, 2),)
    page._undo()
    assert page._points == ((18, 22),)
    assert page._history == original_history


def test_physical_only_import_fits_when_missing_pixel_is_added(canvas_page, calibration_inputs, tmp_path, monkeypatch):
    page = canvas_page
    _, marked_pixels, _, physical, _ = calibration_inputs
    physical_path = tmp_path / "physical.json"
    physical_path.write_text(json.dumps(physical), encoding="utf-8")
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _parent, _title, message: warnings.append(message))
    page._side_tabs.setCurrentIndex(1)
    page._fit_cal_button.click()
    assert warnings == ["请先导入物理坐标或 calibration_data.py"]

    assert page.load_calibration_data_file(str(physical_path))
    assert page._physical_points == physical
    assert not page._points
    assert "像素点 0 个" in page._cal_warning_banner.label.text()
    pixel_path = tmp_path / "pixels.json"
    pixel_path.write_text(json.dumps(marked_pixels[:-1]), encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_args: (str(pixel_path), ""))
    page._import_button.click()
    assert page._points == marked_pixels[:-1]
    assert page._fit_result is None
    assert len(warnings) == 1
    page._add_point(*marked_pixels[-1])
    assert page._points == marked_pixels
    assert page._fit_result is not None


def test_calibration_tab_fits_populated_at_minimum_window(app, tmp_path, image_path, calibration_inputs):
    from test_ui_layout import _problems

    from cosmos_toolbox.app import ToolboxWindow
    from cosmos_toolbox.project_context import ProjectContext

    window = ToolboxWindow(context=ProjectContext(tmp_path / "state.json"))
    try:
        window.resize(960, 640)
        window.show()
        window.navigate("annotation.point_mark")
        app.processEvents()
        page = window.stack.currentWidget()
        page._load_image(str(image_path))
        assert page.load_calibration_data_file(str(calibration_inputs[0]))
        app.processEvents()
        assert window.width() == 960 and window.height() == 640
        assert page._side_tabs.currentIndex() == 1
        assert not _problems(window, page)
        tab = page._side_tabs.currentWidget()
        assert tab.horizontalScrollBar().maximum() == 0
        tab.ensureWidgetVisible(page._export_cal_data_button)
        button = page._export_cal_data_button
        assert tab.viewport().rect().contains(button.mapTo(tab.viewport(), button.rect().bottomRight()))
        assert not _problems(window, page)
    finally:
        window.close()


def _line_scan_pairs():
    """Physical points on a 7x8 grid and their pixels on a 320x240 test image."""

    physical = [(10.0 + 12.0 * column, 5.0 + 9.0 * row) for row in range(7) for column in range(8)]
    pixels = [(round(18 + 2.9 * x + 0.01 * y), round(225 - 3.1 * y + 0.02 * x)) for x, y in physical]
    return physical, pixels


def test_assisted_marking_predicts_the_next_point_and_flags_a_wrong_hole(canvas_page, tmp_path, app):
    page = canvas_page
    physical, pixels = _line_scan_pairs()
    data = tmp_path / "physical.json"
    data.write_text(json.dumps(physical), encoding="utf-8")
    assert page.load_calibration_data_file(str(data))
    assert page._next_hint is None
    assert "第 1 个物理点" in page._next_label.text()

    for x, y in pixels[:10]:
        page._add_point(x, y)
    hint = page._next_hint
    assert hint is not None and hint.index == 10
    assert abs(hint.predicted_px[0] - pixels[10][0]) < 2 and abs(hint.predicted_px[1] - pixels[10][1]) < 2
    assert page._canvas._next_hint is not None and page._focus_next_button.isEnabled()
    assert "下一个：第 11 个物理点" in page._next_label.text()
    assert page._order_warning == ""

    page._add_point(pixels[12][0], pixels[12][1])  # skipped one hole
    assert "第 11 个点离预测位置" in page._order_warning
    assert page._order_warning in page._cal_warning_banner.label.text()
    assert page._status.text() == page._order_warning
    page._undo()
    assert page._order_warning == "" and len(page._points) == 10

    for x, y in pixels[10:]:
        page._add_point(x, y)
    app.processEvents()
    assert page._next_hint is None and page._next_label.text() == "物理点已全部标完"
    assert page._fit_result is not None and page._loo is not None
    assert "离预测位置" not in page._cal_warning_banner.label.text()


def test_model_comparison_previous_calibration_and_report(canvas_page, calibration_inputs, tmp_path):
    page = canvas_page
    path = calibration_inputs[0]
    assert page.load_calibration_data_file(str(path))
    assert page.run_model_comparison()
    text = page._analysis_view.toPlainText()
    assert "多项式对比" in text and "全二次" in text and page._model_advice in text

    old = tmp_path / "old_fit_params.json"
    assert page.export_fit_params_to(str(old))
    assert page.compare_previous_calibration_file(str(old))
    assert "只有平移" in page._analysis_view.toPlainText()
    params = json.loads(old.read_text(encoding="utf-8"))
    params["x_new"] = {key: value * 1.02 for key, value in params["x_new"].items()}
    old.write_text(json.dumps(params), encoding="utf-8")
    assert page.compare_previous_calibration_file(str(old))
    assert "相机很可能动过" in page._analysis_view.toPlainText()
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"x_new": {"zz": 1}}), encoding="utf-8")
    assert not page.compare_previous_calibration_file(str(bad))
    assert "和当前多项式不一致" in page._status.text()

    report = tmp_path / "report.md"
    assert page.export_report_to(str(report))
    content = report.read_text(encoding="utf-8")
    for fragment in ("# 标定检验报告", "留一检验", "需要核对的点", "多项式对比", "和上一次标定对比", "标定覆盖范围"):
        assert fragment in content

    page._clear_points()
    assert not page._export_report_button.isEnabled()
    assert not page.export_report_to(str(tmp_path / "empty.md"))
