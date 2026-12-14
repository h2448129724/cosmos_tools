"""Exercise the native workbench with an in-memory device and loopback TCP only."""

import csv
import os
import sys
from threading import Event
from time import monotonic, sleep

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QTimer, Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

from cosmos_toolbox.app import ToolboxWindow  # noqa: E402
from cosmos_toolbox.project_context import ProjectContext  # noqa: E402
from cosmos_toolbox.task_center import TaskStatus  # noqa: E402
from plc_peer import Peer  # noqa: E402


def test_plc_command_line_opens_the_native_capability(monkeypatch):
    from cosmos_toolbox import __main__ as cli

    selected = []
    monkeypatch.setattr(sys, "argv", ["cosmos-toolbox", "--workspace", "plc"])
    monkeypatch.setattr(cli, "run_app", lambda key: selected.append(key) or 0)
    assert cli.main() == 0
    assert selected == ["field.plc"]


def wait_until(predicate, timeout=4):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        QApplication.processEvents()
        if predicate():
            return
        sleep(0.005)
    assert predicate(), "Qt or PLC request timed out"


@pytest.fixture
def workbench(tmp_path):
    app = QApplication.instance() or QApplication([])
    with Peer() as peer:
        shell = ToolboxWindow(context=ProjectContext(tmp_path / "state.json"), initial_workspace="field.plc")
        shell.resize(960, 640)
        shell.show()
        app.processEvents()
        page = shell.stack.currentWidget()
        try:
            yield shell, page, peer
        finally:
            shell.close()
            app.processEvents()
            assert not page.connection.worker
            assert shell.task_center.active_count == 0


def configure(page, peer, model="xd3"):
    page.mode.setCurrentIndex(page.mode.findData(model))
    page.host.setText("127.0.0.1")
    page.port.setValue(peer.port)
    page.unit.setValue(7)
    page.interval.setValue(10000)


def add(page, address, kind="UINT16", grant=False, name=""):
    page.add.click()
    editor = page.editor
    editor.address.setText(address)
    editor.kind.setCurrentText(kind)
    editor.name.setText(name)
    assert editor.save_button.isEnabled()
    if grant:
        assert editor.grant.isEnabled()
        editor.grant.setChecked(True)
    editor.save_button.click()
    assert editor.isHidden(), editor.preview.text()
    return page.model.points[-1]


def start(page):
    page.toggle.click()
    wait_until(lambda: page._polls > 0 and page.connection.pending is None)
    assert page.connection.online


def input_value(page, value):
    assert page.unlock.isEnabled()
    page.unlock.click()
    page.write_value.setText(value)
    assert page.preview.isEnabled()


def test_simulation_selection_expiry_and_task_center(workbench):
    shell, page, peer = workbench
    assert page.mode.currentData() == "demo" and not page.connection.device
    assert not page.host.isEnabled()
    assert not page.unlock.isEnabled()
    start(page)
    assert not page.unlock.isEnabled()
    assert page.scroll.verticalScrollBar().maximum() == 0
    page.table.selectRow(4)
    input_value(page, "42")
    page.search.setText("M20")
    assert not page.preview.isEnabled() and not page.write_value.text()
    page.search.clear()
    page.table.selectRow(4)
    input_value(page, "42")
    shell.navigate("overview")
    assert not page.preview.isEnabled()
    shell.navigate("field.plc")
    input_value(page, "42")
    page._expires = monotonic() - 1
    page._expire()
    assert not page.preview.isEnabled()
    assert shell.task_center.active_count == 1
    assert shell.task_center.cancel(shell.task_center.tasks[0].task_id)
    wait_until(lambda: page.connection.worker is None)
    assert shell.task_center.tasks[0].status == TaskStatus.STOPPED
    assert page.model.stale == set(page.model.points)
    assert not peer.requests


def test_native_modbus_confirmation_preview_and_single_write(workbench):
    _, page, peer = workbench
    configure(page, peer)
    point = add(page, "D110", grant=True, name="<b>台架</b>")
    page.log.trace.setChecked(True)
    start(page)
    assert page.model.samples[point].value == "12"
    assert not page.mode.isEnabled()
    page.pause.click()
    input_value(page, "0x25")
    seen = []

    def answer():
        dialog = QApplication.activeModalWidget()
        if isinstance(dialog, QMessageBox):
            seen.append((dialog.text(), dialog.textFormat(), dialog.standardButton(dialog.defaultButton())))
            dialog.button(QMessageBox.Yes).click()

    QTimer.singleShot(0, answer)
    page.preview.click()
    wait_until(lambda: page.connection.pending is None)
    assert seen and seen[0][1:] == (Qt.PlainText, QMessageBox.No)
    assert all(s in seen[0][0] for s in ("写入真实 PLC", "127.0.0.1", "站号 7", "D110", "<b>台架</b>", "000C", "0025"))
    assert [r[1] for r in peer.requests] == [3, 3, 6, 3]
    assert [r[0] for r in peer.requests] == [7] * 4
    assert peer.registers[110] == 37
    assert page.model.samples[point].value == "37" and page.model.counts[point] == 1
    assert page.history.history[-1][-2:] == ("12", "37")
    assert not page.preview.isEnabled() and not page.write_value.text()
    assert "回读一致" in page.log.journal.recent()[0]
    assert "07 06 00 6E 00 25" in page.log.packets.toPlainText()
    page.toggle.click()
    wait_until(lambda: not page.connection.worker)
    assert not page.model.grants and point in page.model.stale


def test_invalid_cancel_and_changed_value_do_not_write(workbench, monkeypatch):
    _, page, peer = workbench
    configure(page, peer, "modbus")
    p = add(page, "HR110", grant=True)
    start(page)
    input_value(page, "65536")
    page.preview.click()
    assert "超出范围" in page.status.label.text()
    monkeypatch.setattr(QMessageBox, "exec", lambda self: QMessageBox.No)
    page.write_value.setText("99")
    page.preview.click()
    assert not page.preview.isEnabled()
    input_value(page, "99")
    peer.registers[110] = 64
    page.once.click()
    wait_until(lambda: page.connection.pending is None)
    assert not page.preview.isEnabled()
    assert page.model.samples[p].value == "64"
    page.model.expire()
    page._write_controls()
    assert not page.unlock.isEnabled()
    assert [r[1] for r in peer.requests] == [3, 3]
    assert not page.log.journal.recent()


def test_lost_write_ack_reconnects_read_only_and_retains_warning(workbench, monkeypatch):
    _, page, peer = workbench
    configure(page, peer, "xd5")
    p = add(page, "D110", grant=True)
    peer.transform = lambda raw: None if raw[7] == 6 else raw
    page.retry_action.setChecked(True)
    start(page)
    input_value(page, "37")
    monkeypatch.setattr(QMessageBox, "exec", lambda self: QMessageBox.Yes)
    page.preview.click()
    wait_until(lambda: peer.connections == 2 and page.connection.online and page._polls == 2)
    assert page.model.samples[p].value == "37"
    assert not page.preview.isEnabled() and not page.unlock.isEnabled() and not page.model.grants
    assert [q[1] for q in peer.requests] == [3, 3, 6, 3]
    assert "结果未知" in page.log.journal.recent()[0]
    assert page.review.isVisible() and "D110" in page.review_summary.label.text()
    page.acknowledge.click()
    assert page.review.isHidden()


def test_deferred_address_browser_sampling_and_monitor_selection(workbench):
    _, page, peer = workbench
    configure(page, peer, "modbus")
    add(page, "HR10")
    first = Event()
    ready = Event()

    def hold(raw):
        first.set()
        ready.wait(1.5)
        return raw

    peer.transform = hold
    page.toggle.click()
    try:
        wait_until(first.is_set)
        page.tabs.setCurrentIndex(1)
        page.browser.address.setText("HR11")
        page.browser.count.setValue(2)
        page.browser.read_button.click()
    finally:
        ready.set()
    wait_until(lambda: len(page.browser.model.samples) == 2)
    assert page.browser.model.data(page.browser.model.index(0, 3)) == str(0x89AB)
    assert page.browser.model.data(page.browser.model.index(0, 4)) == "89AB"
    assert page.browser.model.data(page.browser.model.index(0, 5)) == "1000100110101011"
    assert [req.hex() for req in peer.requests] == ["0703000a0001", "0703000b0002"]
    page.browser.table.selectAll()
    page.browser.add_button.click()
    wait_until(lambda: page.connection.pending is None)
    assert page.tabs.currentIndex() == 0
    assert [p.address.text for p in page.model.points] == ["HR10", "HR11", "HR12"]
    assert not page.model.grants
    assert peer.requests[-1].hex() == "0703000a0003"


def test_configuration_and_excel_never_activate_or_grant(workbench, tmp_path, monkeypatch):
    _, page, peer = workbench
    configure(page, peer)
    p = add(page, "D110", grant=True)
    for suffix, save, load in (
        ("json", page.save_action, page.load_action),
        ("xlsx", page.export_action, page.import_action),
    ):
        path = tmp_path / ("台架." + suffix)
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(path), ""))
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(path), ""))
        save.trigger()
        assert path.is_file()
        page.remove.click()
        load.trigger()
        assert page.model.points == (p,)
        assert not page.model.grants and not page.connection.device
        page.edit.click()
        page.editor.grant.setChecked(True)
        page.editor.save_button.click()
        assert p in page.model.grants
    page.unit.setValue(9)
    assert not page.model.grants
    page.host.setText("127.000.000.0010")
    page.toggle.click()
    assert page.connection.device is None and peer.connections == 0


def test_imported_demo_stays_read_only_when_switching_modes(workbench, tmp_path, monkeypatch):
    _, page, peer = workbench
    path = tmp_path / "simulation.xlsx"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(path), ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Yes)
    page.export_action.trigger()
    page.import_action.trigger()
    assert not page.model.grants
    configure(page, peer)
    add(page, "D110", grant=True)
    page.mode.setCurrentIndex(page.mode.findData("demo"))
    assert not page.model.grants and len(page.model.points) == 6
    page.mode.setCurrentIndex(page.mode.findData("xd3"))
    assert not page.model.grants and len(page.model.points) == 1
    assert not peer.connections


def test_failed_read_preserves_packet_trace_and_stop_cancels_retry(workbench):
    shell, page, peer = workbench
    configure(page, peer)
    add(page, "M10", "BOOL")
    page.log.trace.setChecked(True)
    page.retry_action.setChecked(True)
    peer.transform = lambda raw: raw[:6] + b"\x01" + raw[7:]
    page.toggle.click()
    wait_until(page.connection.retry.isActive)
    assert "站号不匹配" in page.log.events.toPlainText()
    assert " RX " in page.log.packets.toPlainText()
    page.toggle.click()
    assert not page.connection.retry.isActive() and not page.connection.device
    assert shell.task_center.active_count == 0


def test_unattended_confirmation_expires_and_polling_resumes(workbench):
    _, page, peer = workbench
    configure(page, peer)
    add(page, "D110", grant=True)
    start(page)
    input_value(page, "24")
    page._expires = monotonic() + 0.1
    page.preview.click()
    assert not page.preview.isEnabled() and page.timer.isActive()
    assert "授权过期" in page.status.label.text()
    assert [r[1] for r in peer.requests] == [3]
    assert not page.log.journal.recent()


def test_change_history_keeps_signed_numbers_and_escapes_formulas(workbench, tmp_path, monkeypatch):
    _, page, peer = workbench
    configure(page, peer, "xd5")
    add(page, "D110", "INT16", name="=1+1")
    start(page)
    page.tabs.setCurrentIndex(2)
    peer.registers[110] = 65535
    page.once.click()
    wait_until(lambda: "-1" in page.history.events.toPlainText())
    path = tmp_path / "history.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(path), ""))
    page.history.export.click()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    assert rows[1][1:] == ["D110", "'=1+1", "12", "-1"]
    assert page.history.trend.samples[-1][1] == -1


def test_native_word_order_edit_and_overlapping_monitors_revoke_grant(workbench):
    _, page, peer = workbench
    configure(page, peer)
    p = add(page, "D110", "FLOAT32", grant=True)
    assert p.order == "CDAB"
    page.edit.click()
    assert page.editor.grant.isChecked()
    page.editor.order.setCurrentText("ABCD")
    assert not page.editor.grant.isChecked()
    page.editor.cancel_button.click()
    assert p in page.model.grants
    add(page, "D111")
    assert not page.model.grants
    page.edit.click()
    page.editor.grant.setChecked(True)
    page.editor.save_button.click()
    assert "重叠" in page.editor.preview.text()
    assert not page.model.grants


def test_single_coil_and_multi_word_write_through_native_ui(workbench, monkeypatch):
    _, page, peer = workbench
    configure(page, peer)
    bit = add(page, "M20", "BOOL", grant=True)
    real = add(page, "D120", "FLOAT32", grant=True)
    start(page)
    monkeypatch.setattr(QMessageBox, "exec", lambda self: QMessageBox.Yes)
    for row, value in enumerate(("ON", "-3.25")):
        page.table.selectRow(row)
        input_value(page, value)
        page.preview.click()
        wait_until(lambda: page.connection.pending is None)
        assert "回读一致" in page.status.label.text()
    assert [request.hex() for request in peer.requests if request[1] in (5, 6, 16)] == [
        "07050014ff00",
        "071000780002040000c050",
    ]
    assert page.model.samples[bit].raw == (1,)
    assert page.model.samples[real].raw == (0, 0xC050)
