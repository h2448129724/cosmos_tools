from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QDesktopServices  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget  # noqa: E402

from apps.cabf_flow.config_model import load_config  # noqa: E402
from apps.labeling_ui.app import dataset_export_panel  # noqa: E402
from apps.labeling_ui.app.data_review import DatasetReviewPage  # noqa: E402
from apps.labeling_ui.app.graph_annotation_dialog import StitchGraphEditorDialog  # noqa: E402
from apps.labeling_ui.app.tools.workflow_page import StitchWorkflowPage  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def workflow(app, tmp_path):
    host = QWidget()
    host.config_path = tmp_path / "flow.json"
    host.config_data = load_config(host.config_path)
    page = StitchWorkflowPage(host, parent=host)
    yield page
    page.shutdown()
    host.close()


@pytest.fixture
def editor(app):
    dialog = StitchGraphEditorDialog()
    yield dialog
    dialog.shutdown()
    app.processEvents()
    dialog.close()


def _write_image(path: Path) -> None:
    assert cv2.imwrite(str(path), np.zeros((8, 8, 3), np.uint8))


def _wait_for(app, condition) -> None:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        app.processEvents()
        if condition():
            return
        time.sleep(0.01)
    pytest.fail("Timed out waiting for the Qt operation")


def test_workflow_and_export_open_existing_local_paths(workflow, tmp_path, monkeypatch):
    report = tmp_path / "validation report.json"
    report.touch()
    opened = []
    warnings = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url))
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[-1]))

    workflow._open_path(str(tmp_path))
    workflow._export_panel._open_directory(str(tmp_path))
    workflow._export_panel._open_file(report)
    workflow._open_path(str(tmp_path / "missing"))
    workflow._export_panel._open_file(tmp_path / "missing.json")

    assert all(url.isLocalFile() for url in opened)
    assert [Path(url.toLocalFile()) for url in opened] == [tmp_path.resolve()] * 2 + [report.resolve()]
    assert len(warnings) == 1


def test_init_dataset_leaves_images_already_in_pending_filter(workflow, tmp_path):
    pending = tmp_path / "dataset" / "pending_filter"
    pending.mkdir(parents=True)
    _write_image(pending / "a.png")
    workflow._dataset_source_entry.setText(str(pending / ".." / "pending_filter"))
    workflow._dataset_root_entry.setText(str(pending.parent))

    workflow._btn_init.click()

    assert [path.name for path in pending.iterdir()] == ["a.png"]
    assert load_config(workflow.config_path)["pending_filter_dir"] == str(pending)


def test_init_dataset_warns_on_partial_move_failure(workflow, tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    _write_image(source / "a.png")
    _write_image(source / "b.png")
    root = tmp_path / "dataset"
    workflow._dataset_source_entry.setText(str(source))
    workflow._dataset_root_entry.setText(str(root))
    move = workflow._move_file_unique
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[-1]))

    def move_with_failure(path, destination):
        if path.name == "b.png":
            raise OSError("simulated move failure")
        return move(path, destination)

    monkeypatch.setattr(workflow, "_move_file_unique", move_with_failure)
    workflow._btn_init.click()

    assert [path.name for path in source.iterdir()] == ["b.png"]
    assert [path.name for path in (root / "pending_filter").iterdir()] == ["a.png"]
    assert len(warnings) == 1 and "simulated move failure" in warnings[0]


@pytest.mark.parametrize(("model", "desktop_fails"), [("a", False), ("b", True)])
def test_export_completion_uses_destination_at_start(workflow, app, tmp_path, monkeypatch, model, desktop_fails):
    panel = workflow._export_panel
    configured = tmp_path / "configured"
    output = tmp_path / "active export"
    key = f"model_{model}_export_root"
    workflow._set_cfg_text(key, str(configured))
    workflow._go_to_step(3)
    panel.edit_image_dir.setText(str(tmp_path / "images"))
    panel.edit_annotation_dir.setText(str(tmp_path / "annotations"))
    output_edit = getattr(panel, f"edit_model_{model}_output_dir")
    output_edit.setText(str(output))
    started = threading.Event()
    release = threading.Event()
    opened = []
    finished = []

    def export(*, output_dir, **kwargs):
        started.set()
        if not release.wait(5):
            raise RuntimeError("Test did not release the export")
        Path(output_dir).mkdir()
        return {"images_exported": 1}

    def open_url(url):
        opened.append(Path(url.toLocalFile()))
        if desktop_fails:
            raise RuntimeError("Desktop service unavailable")
        return True

    monkeypatch.setattr(dataset_export_panel, f"export_master_to_model_{model}", export)
    monkeypatch.setattr(QDesktopServices, "openUrl", open_url)
    panel.operationFinished.connect(lambda *result: finished.append(result))
    getattr(panel, f"btn_export_{model}").click()
    try:
        assert started.wait(5)
        workflow._go_to_step(2)
        workflow._go_to_step(3)
        assert output_edit.text() == str(output)
        assert panel.edit_image_dir.text() == str(tmp_path / "images")
        assert panel.edit_annotation_dir.text() == str(tmp_path / "annotations")
        output_edit.setText(str(tmp_path / "changed during export"))
    finally:
        release.set()

    _wait_for(app, lambda: not panel.operation_running)
    assert finished == [("点数据集导出" if model == "a" else "连边数据集导出", True)]
    assert output.is_dir()
    assert opened == [output.resolve()]
    assert load_config(workflow.config_path)[key] == str(output)
    workflow._go_to_step(2)
    workflow._go_to_step(3)
    assert output_edit.text() == str(output)


def test_annotation_folder_switch_replaces_item_at_same_index(editor, app, tmp_path):
    labels = tmp_path / "labels"
    labels.mkdir()
    for name in ("a", "b"):
        folder = tmp_path / name
        folder.mkdir()
        image = folder / f"{name}.png"
        _write_image(image)
        editor.configure_paths(image_dir=str(folder), label_dir=str(labels), overwrite_source=True)
        _wait_for(app, editor.isEnabled)
        assert editor.current_index == 0
        assert editor.canvas.image_path == str(image)
        assert editor.current_output_path == labels / f"{name}.json"

    assert editor.save_current_annotation()
    assert sorted(path.name for path in labels.iterdir()) == ["b.json"]


@pytest.mark.parametrize("invalid", ["image", "json"])
def test_failed_annotation_load_clears_save_target(editor, app, tmp_path, monkeypatch, invalid):
    images, labels = tmp_path / "images", tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    _write_image(images / "a.png")
    failed = labels / "b.json"
    if invalid == "image":
        (images / "b.png").write_bytes(b"broken image")
    else:
        _write_image(images / "b.png")
        failed.write_text("{broken json", encoding="utf-8")
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args[-1]))

    editor.configure_paths(image_dir=str(images), label_dir=str(labels), overwrite_source=True)
    _wait_for(app, editor.isEnabled)
    editor.canvas._add_point(1, 1)
    editor.file_list.setCurrentRow(1)
    _wait_for(app, editor.isEnabled)

    assert len(errors) == 1
    assert editor.current_index == editor.file_list.currentRow() == -1
    assert editor.current_document is editor.current_annotation is editor.current_output_path is None
    assert editor.canvas.image_bgr is None and not editor.canvas.points
    assert not editor.save_current_annotation(silent=False)
    if invalid == "json":
        assert failed.read_text(encoding="utf-8") == "{broken json"
    else:
        assert not failed.exists()


def test_graph_save_preserves_annotation_fields(editor, app, tmp_path):
    images, labels = tmp_path / "images", tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    _write_image(images / "a.png")
    label = labels / "a.json"
    original = {
        "points": [],
        "edges": [],
        "roi": [1, 1, 6, 6],
        "spacing_hint": 2,
        "segments": [{"id": "segment", "points": [[1, 1], [2, 1], [2, 2]]}],
        "metadata": {"source": "original", "custom": {"operator": "reviewer"}},
        "custom_key": {"value": 7},
    }
    label.write_text(json.dumps(original), encoding="utf-8")
    editor.configure_paths(image_dir=str(images), label_dir=str(labels), overwrite_source=True)
    _wait_for(app, editor.isEnabled)

    editor.canvas._add_point(1, 2)
    assert editor.save_current_annotation()

    saved = json.loads(label.read_text(encoding="utf-8"))
    assert [(point["x"], point["y"]) for point in saved["points"]] == [(1, 2)]
    for key in ("roi", "spacing_hint", "segments", "custom_key"):
        assert saved[key] == original[key]
    for key, value in original["metadata"].items():
        assert saved["metadata"][key] == value
    assert saved["metadata"]["point_count"] == 1


def test_overwrite_saves_new_annotation_to_configured_output(editor, app, tmp_path):
    images, labels, output = (tmp_path / name for name in ("images", "labels", "output"))
    images.mkdir()
    labels.mkdir()
    _write_image(images / "new.png")
    editor.configure_paths(
        image_dir=str(images), label_dir=str(labels), output_dir=str(output), overwrite_source=True
    )
    _wait_for(app, editor.isEnabled)

    assert editor.save_current_annotation()
    assert (output / "new.json").is_file()
    assert not (images / "new.json").exists()
    assert not (labels / "new.json").exists()


@pytest.mark.parametrize("advance_by_move", [False, True])
def test_review_failed_preview_clears_active_selection(app, tmp_path, monkeypatch, advance_by_move):
    images, accepted = tmp_path / "images", tmp_path / "accepted"
    images.mkdir()
    _write_image(images / "a.png")
    corrupt = images / "b.png"
    corrupt.write_bytes(b"broken image")
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args[-1]))
    monkeypatch.chdir(tmp_path)
    page = DatasetReviewPage()
    page.configure_paths(image_dir=str(images), save_dir=str(accepted), auto_load=True)
    assert page.current_item.image_path == images / "a.png"

    if advance_by_move:
        page.move_current_to_save()
    else:
        page.file_list.setCurrentRow(1)
    page.move_current_to_save()
    page.move_current_to_trash()

    assert len(errors) == 1
    assert page.current_index == page.file_list.currentRow() == -1
    assert page.current_item is None and page.canvas.image_qimage is None
    assert page.accepted_count == int(advance_by_move) and page.removed_count == 0
    assert corrupt.read_bytes() == b"broken image"


def test_review_move_and_undo_use_shared_collision_free_stem(app, tmp_path):
    images, labels, accepted = (tmp_path / name for name in ("images", "labels", "accepted"))
    for folder in (images, labels, accepted):
        folder.mkdir()
    _write_image(images / "a.png")
    annotation = '{"shapes": []}'
    (labels / "a.json").write_text(annotation, encoding="utf-8")
    (accepted / "a.json").write_text("existing annotation", encoding="utf-8")
    page = DatasetReviewPage()
    page.configure_paths(image_dir=str(images), label_dir=str(labels), save_dir=str(accepted), auto_load=True)

    page.move_current_to_save()

    assert (accepted / "a_1.png").is_file()
    assert (accepted / "a_1.json").read_text(encoding="utf-8") == annotation
    assert (accepted / "a.json").read_text(encoding="utf-8") == "existing annotation"
    (images / "a.png").write_bytes(b"existing image")
    (labels / "a_1.json").write_text("existing annotation", encoding="utf-8")

    page.undo_last_decision()

    assert page.current_item.image_path == images / "a_2.png"
    assert page.current_item.annotation_path == labels / "a_2.json"
    assert (labels / "a_2.json").read_text(encoding="utf-8") == annotation
    assert (images / "a.png").read_bytes() == b"existing image"
    assert (labels / "a_1.json").read_text(encoding="utf-8") == "existing annotation"
