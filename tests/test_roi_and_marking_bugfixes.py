"""Regression tests for marking, ROI editing, and image loading."""

from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
import yaml
from PySide6.QtWidgets import QApplication, QMessageBox

from apps.labeling_ui.app.tools import inner_mask_page, point_mark_page, roi_editor_page, tile_crop_page
from apps.labeling_ui.app.tools.keyword_split_page import KeywordSplitPage
from apps.point_marking.point_core import clamp_point, parse_export_text
from cosmos_toolbox.cabf_activity import CabfConfigActivity
from cosmos_toolbox.project_context import ProjectContext, ProjectState


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def image_path(tmp_path):
    path = tmp_path / "sample.png"
    assert cv2.imwrite(str(path), np.zeros((64, 64, 3), dtype=np.uint8))
    return path


@pytest.fixture
def warnings(monkeypatch):
    messages = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _parent, _title, message: messages.append(message))
    return messages


def test_adding_a_point_updates_the_highlighted_delete_target(app, image_path):
    page = point_mark_page.PointMarkPage(None)
    page._load_image(str(image_path))
    page._add_point(10, 10)
    page._add_point(20, 20)
    page._table.selectRow(0)

    page._add_point(30, 30)

    assert [index.row() for index in page._table.selectionModel().selectedRows()] == [2]
    assert page._canvas._selected_index == page._selected_index == 2
    page._delete_button.click()
    assert page._points == ((10, 10), (20, 20))
    assert not page._table.selectionModel().selectedRows()


def test_fit_button_requests_a_repaint(app, image_path, monkeypatch):
    page = point_mark_page.PointMarkPage(None)
    page._load_image(str(image_path))
    updates = []
    monkeypatch.setattr(page._canvas, "update", lambda: updates.append(True))

    page._fit_button.click()

    assert updates


@pytest.mark.parametrize("coordinate", ["NaN", "1e309", "-Infinity"])
def test_non_finite_coordinates_raise_value_error(coordinate):
    with pytest.raises(ValueError, match="有限"):
        parse_export_text(f"[[{coordinate}, 1]]")
    with pytest.raises(ValueError, match="有限"):
        clamp_point((1, float(coordinate)), 64, 64)


def test_large_integer_coordinates_remain_finite():
    coordinate = 10**400
    assert parse_export_text(f"[[{coordinate}, 1]]") == (((coordinate, 1),), "")
    assert clamp_point((coordinate, 1), 64, 64) == (63, 1)


@pytest.mark.parametrize(
    ("contents", "message"),
    [(b"\xff", "UTF-8"), (b"[[1e309, 1]]", "有限")],
)
def test_import_warns_about_unreadable_coordinates(app, tmp_path, monkeypatch, warnings, contents, message):
    path = tmp_path / "points.json"
    path.write_bytes(contents)
    monkeypatch.setattr(point_mark_page.QFileDialog, "getOpenFileName", lambda *_: (str(path), ""))
    page = point_mark_page.PointMarkPage(None)

    page._import_points()

    assert page._points == ()
    assert len(warnings) == 1
    assert message in warnings[0]


@pytest.fixture
def cabf_page(app, tmp_path, image_path):
    path = tmp_path / "cabf.yaml"
    path.write_text(
        "inspection:\n"
        "  project: CAB-F\n"
        "  top:\n"
        "    glue:\n"
        "      roi: [1, 2, 10, 20]\n"
        "  bottom:\n"
        "    glue:\n"
        "      roi: [3, 4, 12, 22]\n",
        encoding="utf-8",
    )
    context = ProjectContext(tmp_path / "context.json")
    context.update(cabf_config_path=path, cabf_reference_top=image_path, cabf_reference_bottom=image_path)
    return CabfConfigActivity(SimpleNamespace(project_context=context)), path


@pytest.mark.parametrize("visit_bottom", [False, True])
def test_cabf_validates_hidden_reference_before_saving(cabf_page, visit_bottom):
    page, path = cabf_page
    if visit_bottom:
        page.side_combo.setCurrentIndex(page.side_combo.findData("bottom"))
    (field,) = page.document.roi_fields("bottom")
    page.document.set_rects(field, [(3, 4, 70, 22)])
    page.side_combo.setCurrentIndex(page.side_combo.findData("top"))
    original = path.read_text(encoding="utf-8")

    assert page.save_roi_button.isEnabled()
    page.save_roi_button.click()

    assert "BOTTOM" in page.status_label.text()
    assert path.read_text(encoding="utf-8") == original
    page.document.set_rects(field, [(3, 4, 60, 22)])
    page.save_roi_button.click()
    assert yaml.safe_load(path.read_text(encoding="utf-8"))["inspection"]["bottom"]["glue"]["roi"] == [3, 4, 60, 22]


@pytest.mark.parametrize("failure", ["missing", "malformed", "missing_in_project_context"])
def test_failed_cabf_load_clears_previous_save_target(cabf_page, tmp_path, monkeypatch, failure):
    page, path = cabf_page
    bad_path = tmp_path / "bad.yaml"
    if failure == "malformed":
        bad_path.write_text("inspection: [", encoding="utf-8")
    monkeypatch.setattr(QMessageBox, "critical", lambda *_: None)
    original = path.read_text(encoding="utf-8")
    page.document.set_rects(page.current_field, [(1, 2, 20, 30)])
    if failure == "missing_in_project_context":
        page.apply_project_context(ProjectState(cabf_config_path=str(bad_path)))
    else:
        page.config_edit.setText(str(bad_path))
        page._load_config()

    assert page.config_edit.text() == str(bad_path)
    assert page.document is None
    assert not page.save_roi_button.isEnabled()
    assert page.field_list.count() == page.roi_list.count() == 0
    page._save_rois()
    assert path.read_text(encoding="utf-8") == original


def test_roi_save_uses_only_rectangles_for_selected_field(app, tmp_path):
    path = tmp_path / "roi.yaml"
    path.write_text(
        "top:\n  first:\n    roi: [1, 2, 10, 20]\n  second:\n    rois: [[3, 4, 12, 22], [5, 6, 30, 40]]\n",
        encoding="utf-8",
    )
    page = roi_editor_page.RoiConfigEditorPage(None)
    page._config_entry.setText(str(path))
    page._load_config()
    page._field_list.setCurrentRow(1)
    assert len(page._preview.get_roi_rects()) == 3

    page._save_current_field()

    assert page._config_data["top"] == {
        "first": {"roi": [1, 2, 10, 20]},
        "second": {"rois": [[3, 4, 12, 22], [5, 6, 30, 40]]},
    }


@pytest.mark.parametrize("raises", [False, True])
def test_image_preview_warns_when_decode_fails(app, image_path, monkeypatch, warnings, raises):
    def fail_read(_path):
        if raises:
            raise OSError("decode error")
        return None

    monkeypatch.setattr(roi_editor_page, "read_image", fail_read)
    roi = roi_editor_page.RoiConfigEditorPage(None)
    roi._sample_image_paths["top"] = str(image_path)
    roi._load_current_image()

    monkeypatch.setattr(tile_crop_page, "read_image", fail_read)
    tile = tile_crop_page.AutoTileCropPage(None)
    tile._in_entry.setText(str(image_path.parent))
    tile._preview()

    assert len(warnings) == 2
    assert all(str(image_path) in message for message in warnings)
    if raises:
        assert all("decode error" in message for message in warnings)


def test_inner_mask_preserves_polygons_until_a_different_image_loads(app, image_path, monkeypatch, warnings):
    page = inner_mask_page.InnerMaskPage(None)
    page._image_entry.setText(str(image_path))
    page._load_image()
    polygon = [(1, 2), (3, 4), (10, 20)]
    page._preview._polygons_list.append(polygon)
    page._preview.polygon_mode = 1
    page._load_image()
    assert page._preview._polygons_list == [polygon]

    other_path = image_path.with_name("other.png")
    other_path.write_bytes(image_path.read_bytes())
    page._image_entry.setText(str(other_path))
    with monkeypatch.context() as patch:
        patch.setattr(inner_mask_page, "read_image", lambda _path: None)
        page._load_image()
    assert len(warnings) == 1
    assert page._preview._polygons_list == [polygon]
    assert page._image_path == image_path.resolve()

    page._load_image()
    assert page._image_path == other_path.resolve()
    assert not page._preview._polygons_list
    page._preview._polygons_list.append(polygon)
    page._preview.polygon_mode = False
    assert not page._preview._polygons_list


@pytest.mark.parametrize("page_type", [tile_crop_page.AutoTileCropPage, KeywordSplitPage])
def test_project_context_uses_existing_directories_and_preserves_input(app, tmp_path, page_type):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    missing = tmp_path / "missing"
    page = page_type(None)

    page.apply_project_context(ProjectState(image_dir=str(missing)))
    assert page._in_entry.text() == ""
    page.apply_project_context(ProjectState(image_dir=str(missing), dataset_root=str(tmp_path)))
    assert page._in_entry.text() == str(tmp_path)
    page.apply_project_context(ProjectState(image_dir=str(image_dir)))
    assert page._in_entry.text() == str(tmp_path)
    page._in_entry.clear()
    page.apply_project_context(ProjectState(image_dir=str(image_dir), dataset_root=str(tmp_path)))
    assert page._in_entry.text() == str(image_dir)
