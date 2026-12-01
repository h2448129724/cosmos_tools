import json
import os
import sqlite3
from contextlib import closing

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QDialog

from cosmos_toolbox import db_ng_export
from cosmos_toolbox.app import ToolboxWindow
from cosmos_toolbox.data_transfer_ui import DataTransferPage, DataTransferWorker
from cosmos_toolbox.database_reader import inspect_database
from cosmos_toolbox.database_ui import DatabasePage
from cosmos_toolbox.db_ng_ui import DbNgPage
from cosmos_toolbox.inspection_detail_ui import InspectionDetailPanel
from cosmos_toolbox.project_context import ProjectContext
from cosmos_toolbox.task_center import TaskCenter, TaskStatus


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def finish_worker(app, page):
    assert page.worker.wait(5000)
    app.processEvents()
    assert page.worker is None


def test_dialog_cleanup_preserves_callback_navigation_and_cached_page(app, tmp_path):
    with closing(ToolboxWindow(context=ProjectContext(tmp_path / "state.json"))) as window:
        overview = window.stack.currentWidget()
        dialog = QDialog()
        callback_results = []

        def navigate(result):
            callback_results.append(result)
            window.navigate("data.database")

        host = window.page_router.open_dialog(dialog, "Dialog", "overview", on_finished=navigate)
        dialog.accept()

        database = window._native_widgets["data.database"]
        assert callback_results == [QDialog.DialogCode.Accepted]
        assert window.page_router.depth == 0
        assert window.stack.indexOf(host) == -1
        assert window.stack.currentWidget() is database
        assert window._current_capability_key == "data.database"

        window.navigate("overview")
        assert window.stack.currentWidget() is overview
        window.navigate("data.database")
        assert window.stack.currentWidget() is database


def test_generated_columns_align_with_values_and_schema_view(app, tmp_path):
    path = tmp_path / "generated.db"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.executescript("""
            CREATE TABLE records (
                id INTEGER PRIMARY KEY,
                doubled INTEGER GENERATED ALWAYS AS (id * 2) VIRTUAL,
                label TEXT,
                full_label TEXT GENERATED ALWAYS AS (label || doubled) STORED
            );
            INSERT INTO records (id, label) VALUES (1, 'a'), (2, 'b');
        """)

    result = inspect_database(path, column="full_label", keyword="b", order="doubled")
    names = ["id", "doubled", "label", "full_label"]
    assert result["columns"] == names
    assert result["rows"] == [(2, 4, "b", "b4")]

    with closing(DatabasePage()) as page:
        page.path.setText(str(path))
        page.load(reset=True)
        finish_worker(app, page)
        assert [page.data.horizontalHeaderItem(i).text() for i in range(page.data.columnCount())] == names
        assert [page.data.item(0, i).text() for i in range(len(names))] == ["1", "2", "a", "a2"]
        assert page.schema.columnCount() == 6
        assert [page.schema.item(i, 1).text() for i in range(page.schema.rowCount())] == names


@pytest.mark.parametrize("escaped_document", [False, True])
def test_raw_json_keeps_duplicate_keys_escaping_and_whitespace(app, escaped_document):
    raw = ' {\n  "decode_image": "first", "decode_image": "\\u0042"\n} '
    if escaped_document:
        raw = json.dumps(raw)
    with closing(InspectionDetailPanel()) as panel:
        panel.set_documents([("saved", raw)])
        assert panel.raw.toPlainText() == raw
        assert panel.summary.item(1, 2).text() == "B"


@pytest.mark.parametrize("value", [{"face": "正面"}, [{"face": "正面"}]])
def test_raw_json_pretty_formats_objects(app, value):
    with closing(InspectionDetailPanel()) as panel:
        panel.set_documents([("object", value)])
        assert panel.raw.toPlainText() == json.dumps(value, ensure_ascii=False, indent=2)


@pytest.mark.parametrize(("outcome", "expected_progress"), [("success", 100), ("error", 0), ("stopped", 0)])
def test_scan_leaves_busy_progress_on_completion(app, tmp_path, monkeypatch, outcome, expected_progress):
    database = tmp_path / "scan.db"
    database.touch()
    with closing(DbNgPage()) as page:
        page.database.setText(str(database))

        def scan(**options):
            if outcome == "error":
                raise ValueError("scan failed")
            if outcome == "stopped":
                page.control.stopped.set()
            return {"summary": {}, "files": []}

        monkeypatch.setattr(db_ng_export, "scan", scan)
        page.scan_button.click()
        assert (page.progress_bar.minimum(), page.progress_bar.maximum()) == (0, 0)
        finish_worker(app, page)
        assert (page.progress_bar.minimum(), page.progress_bar.maximum()) == (0, 100)
        assert page.progress_bar.value() == expected_progress


@pytest.mark.parametrize(
    ("stopped_result", "late_stop", "expected_status"),
    [(True, False, TaskStatus.STOPPED), (False, True, TaskStatus.STOPPED), (False, False, TaskStatus.FAILED)],
)
def test_transfer_stop_takes_precedence_over_row_failure(app, monkeypatch, stopped_result, late_stop, expected_status):
    monkeypatch.setattr(DataTransferWorker, "start", lambda self: None)
    with closing(DataTransferPage()) as page:
        page.task_center = TaskCenter(page)
        page._start("copy", {"output": ""})
        worker = page.worker
        if stopped_result:
            page.stop_button.click()
        worker.result.emit({
            "operation": "copy",
            "stopped": stopped_result,
            "failed": 1,
            "summary": {"conflict": 1},
            "ng_count": 1,
            "preview": [],
            "report": "",
            "total": 1,
            "output": "",
        })
        if late_stop:
            page.stop_button.click()
        worker.finished.emit()
        assert page.worker is None
        assert page.task_center.tasks[0].status == expected_status
        assert page.status.text().startswith("已停止") == (expected_status == TaskStatus.STOPPED)
