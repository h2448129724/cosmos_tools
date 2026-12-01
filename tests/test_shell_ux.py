"""Tests for global shell UX upgrades: navigation filter/fold, command palette, inspector, and task strip."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from cosmos_toolbox.task_ledger import TaskRecord, TaskStatus
from cosmos_toolbox.task_presentation import present_task
from cosmos_toolbox.workbench_state import (
    WorkbenchEvent,
    WorkbenchEventKind,
    WorkbenchIntentKind,
    WorkbenchState,
    transition_workbench,
)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_workbench_state_toggles_navigation_collapse_on_wide_viewport() -> None:
    state = WorkbenchState(viewport_width=1440)
    assert not state.layout.navigation_compact

    collapsed = transition_workbench(state, WorkbenchEvent(WorkbenchEventKind.NAVIGATION_TOGGLED))
    assert collapsed.state.navigation_collapsed is True
    assert collapsed.state.layout.navigation_compact is True
    assert [i.kind for i in collapsed.intents] == [WorkbenchIntentKind.UPDATE_LAYOUT]

    expanded = transition_workbench(collapsed.state, WorkbenchEvent(WorkbenchEventKind.NAVIGATION_TOGGLED))
    assert expanded.state.navigation_collapsed is False
    assert expanded.state.layout.navigation_compact is False
    assert [i.kind for i in expanded.intents] == [WorkbenchIntentKind.UPDATE_LAYOUT]


def test_workbench_state_ignores_implicit_toggle_on_narrow_viewport() -> None:
    narrow = WorkbenchState(viewport_width=960)
    assert narrow.layout.navigation_compact is True
    res = transition_workbench(narrow, WorkbenchEvent(WorkbenchEventKind.NAVIGATION_TOGGLED))
    assert res.state == narrow
    assert res.intents == ()


@pytest.fixture
def window(tmp_path: Path, monkeypatch):
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    from apps.labeling_ui.app.tools import workflow_page
    from cosmos_toolbox.app import ToolboxWindow
    from cosmos_toolbox.project_context import ProjectContext

    (tmp_path / "ds" / "images").mkdir(parents=True)
    (tmp_path / "ds" / "annotations").mkdir()
    monkeypatch.setattr(workflow_page, "CONFIG_PATH", tmp_path / "flow.json")
    context = ProjectContext(tmp_path / "state.json")
    context.set_dataset_root(tmp_path / "ds")
    shell = ToolboxWindow(context=context)
    shell.resize(1360, 820)
    shell.show()
    yield shell
    shell.close()


def test_navigation_search_filters_capabilities_and_activates_match(window) -> None:
    from PySide6.QtWidgets import QApplication

    rail = window.navigation
    rail.search_edit.setText("PNG")
    QApplication.processEvents()

    visible_keys = [key for key, btn in rail._buttons_by_key.items() if not btn.isHidden()]
    assert "images.png_compress" in visible_keys
    assert "overview" not in visible_keys
    assert not rail.empty_label.isVisible()

    rail._activate_first_match()
    QApplication.processEvents()
    assert window._current_capability_key == "images.png_compress"

    rail.search_edit.setText("完全不存在的功能xyz")
    QApplication.processEvents()
    assert not rail.empty_label.isHidden()

    rail.search_edit.clear()
    QApplication.processEvents()
    assert rail.empty_label.isHidden()
    assert all(not btn.isHidden() for btn in rail._buttons)


def test_navigation_manual_collapse_and_expand(window) -> None:
    from PySide6.QtWidgets import QApplication

    assert not window.navigation.is_compact
    window.navigation.collapse_button.click()
    QApplication.processEvents()
    assert window.navigation.is_compact
    assert window.navigation.search_edit.isHidden()

    window.navigation.collapse_button.click()
    QApplication.processEvents()
    assert not window.navigation.is_compact
    assert not window.navigation.search_edit.isHidden()


def test_command_palette_searches_capabilities_and_workbench_actions(window) -> None:
    from PySide6.QtWidgets import QApplication

    palette = window.command_palette
    palette.open_palette()
    QApplication.processEvents()
    assert palette.isVisible()

    palette.search_edit.setText("数据库")
    QApplication.processEvents()
    assert palette.list.count() >= 1
    palette._accept_item(palette.list.currentItem())
    QApplication.processEvents()
    assert not palette.isVisible()
    assert window._current_capability_key in {"data.database", "data.ng_extract"}

    palette.open_palette()
    palette.search_edit.setText("项目设置")
    QApplication.processEvents()
    palette._accept_item(palette.list.currentItem())
    QApplication.processEvents()
    assert window.inspector.isVisible()
    assert window.project_header.settings_button.isChecked()


def test_inspector_path_validation_and_header_chip_sync(window, tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    window.project_header.dataset_chip.click()
    QApplication.processEvents()
    assert window.inspector.isVisible()
    assert window.project_header.settings_button.isChecked()
    assert window.inspector.dataset_field.line_edit.property("validationState") == "success"
    assert window.inspector.dataset_field.open_button.isEnabled()

    missing = str(tmp_path / "does-not-exist")
    window.context.update(image_dir=missing)
    QApplication.processEvents()
    assert window.inspector.image_dir_field.line_edit.property("validationState") == "error"
    assert not window.inspector.image_dir_field.open_button.isEnabled()


def test_task_status_strip_shows_progress_cancel_and_dismiss(window) -> None:
    from PySide6.QtWidgets import QApplication

    strip = window.task_status_strip
    cancelled: list[str] = []
    strip.cancel_requested.connect(cancelled.append)

    running = present_task(
        TaskRecord(
            task_id="t1",
            title="图片压缩",
            capability_key="images.png_compress",
            status=TaskStatus.RUNNING,
            progress_current=3,
            progress_total=10,
            cancellable=True,
        )
    )
    strip.apply_presentations((running,))
    QApplication.processEvents()
    assert strip.isVisible()
    assert not strip.progress_bar.isHidden()
    assert strip.progress_bar.value() == 30
    assert not strip.cancel_button.isHidden()
    assert strip.dismiss_button.isHidden()
    assert strip.status_badge.text() == "运行中"

    strip.cancel_button.click()
    assert cancelled == ["t1"]

    done = present_task(
        TaskRecord(
            task_id="t1",
            title="图片压缩",
            capability_key="images.png_compress",
            status=TaskStatus.SUCCESS,
            progress_current=10,
            progress_total=10,
            cancellable=False,
        )
    )
    strip.apply_presentations((done,))
    QApplication.processEvents()
    assert strip.progress_bar.isHidden()
    assert strip.cancel_button.isHidden()
    assert not strip.dismiss_button.isHidden()

    strip.dismiss_button.click()
    QApplication.processEvents()
    assert strip.isHidden()


def test_overview_readiness_opens_inspector_and_task_center_uses_plain_text_log(window) -> None:
    from PySide6.QtWidgets import QApplication, QPlainTextEdit

    window.navigate("overview")
    QApplication.processEvents()
    window.overview.readiness.click()
    QApplication.processEvents()
    assert window.inspector.isVisible()

    window.task_center.start("t-log", "示例导出", "cabf.workflow", cancel=lambda: None)
    window.task_center.progress("t-log", 2, 4)
    window.task_center.log("t-log", "line 1")
    window.task_center.log("t-log", "line 2")

    window.navigate("project.tasks")
    QApplication.processEvents()
    tasks_page = window.stack.currentWidget()
    assert isinstance(tasks_page.log, QPlainTextEdit)
    assert "line 1" in tasks_page.log.toPlainText()
    assert "line 2" in tasks_page.log.toPlainText()


def test_project_context_prefills_safe_tools_and_keeps_png_compress_explicit(window) -> None:
    from PySide6.QtWidgets import QApplication

    window.navigate("data.batch_crop")
    QApplication.processEvents()
    batch_page = window.stack.currentWidget()
    assert batch_page._in_entry.text().endswith("images")

    window.navigate("data.single_crop")
    QApplication.processEvents()
    single_page = window.stack.currentWidget()
    assert single_page._in_entry.text().endswith("images")

    window.navigate("annotation.visualize")
    QApplication.processEvents()
    vis_page = window.stack.currentWidget()
    assert vis_page.edit_image_dir.text().endswith("images")
    assert vis_page.edit_label_dir.text().endswith("annotations")

    window.navigate("images.png_compress")
    QApplication.processEvents()
    png_page = window.stack.currentWidget()
    assert png_page.sources.toPlainText() == ""
    assert png_page.add_project_dir.isEnabled()
    png_page.add_project_dir.click()
    QApplication.processEvents()
    assert png_page.sources.toPlainText().endswith("images")


def test_review_canvas_wheel_zoom_anchors_cursor_image_point(window) -> None:
    import numpy as np
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent

    from apps.labeling_ui.app.data_review.page import ReviewCanvas

    canvas = ReviewCanvas()
    canvas.resize(400, 300)
    canvas.set_image(np.zeros((200, 300, 3), dtype=np.uint8))
    anchor = QPointF(160.0, 110.0)
    before = canvas._canvas_to_image(QPoint(int(anchor.x()), int(anchor.y())))
    event = QWheelEvent(
        anchor,
        anchor,
        QPoint(0, 0),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    canvas.wheelEvent(event)
    after = canvas._canvas_to_image(QPoint(int(anchor.x()), int(anchor.y())))
    assert abs(after[0] - before[0]) < 1.0
    assert abs(after[1] - before[1]) < 1.0
    canvas.close()
