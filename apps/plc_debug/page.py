"""Native Modbus TCP engineering page for the Cosmos workbench."""

from __future__ import annotations

from math import ceil
from pathlib import Path
from time import monotonic

from PySide6.QtCore import QSignalBlocker, QTimer, Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from cosmos_toolbox.ui import PageScaffold, StatusBanner
from .connection import Connection
from .core import MODELS, Device, Point, plan_write, watch_list, write_allowed
from .history import HistoryPanel, LogPanel
from .session import Batch, Read, Receipt, Write
from .simulator import demo_points
from .storage import Profile, WriteJournal, load_profile, save_profile
from .widgets import Browser, PointEditor, WatchModel, button, field, hint, number, watch_table


class PlcPage(PageScaffold):
    capability_key = "field.plc"

    def __init__(self, parent=None, *, directory: Path, task_center=None):
        super().__init__("PLC 在线调试", parent=parent)
        self.directory = directory
        self.connection = Connection(directory / "writes.sqlite", task_center, self)
        self._drafts = {}
        self._mode = "demo"
        self._armed: Point | None = None
        self._before = ()
        self._expires = 0.0
        self._confirming = False
        self._last_fault = ""
        self._polls = 0
        self._errors = 0
        self.model = WatchModel(self)
        self.browser = Browser()
        self.history = HistoryPanel()
        self.log = LogPanel(WriteJournal(self.connection.path))
        self.content_layout.setAlignment(Qt.Alignment())
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.content_layout.setSpacing(6)
        self._build_connection_bar()
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_watch(), "监视与写入")
        self.tabs.addTab(self.browser, "地址浏览")
        self.tabs.addTab(self.history, "信号变化")
        self.tabs.addTab(self.log, "通讯日志")
        self.content_layout.addWidget(self.tabs, 1)
        self.review = QWidget()
        warning = QHBoxLayout(self.review)
        warning.setContentsMargins(0, 0, 0, 0)
        self.review_summary = StatusBanner()
        self.review_summary.label.setTextFormat(Qt.PlainText)
        self.acknowledge = button("已知悉")
        warning.addWidget(self.review_summary, 1)
        warning.addWidget(self.acknowledge)
        self.review.hide()
        self.layout().addWidget(self.review)
        self.status = StatusBanner()
        self.status.label.setTextFormat(Qt.PlainText)
        self.layout().addWidget(self.status)
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self._poll)
        self.clock = QTimer(self)
        self.clock.setInterval(400)
        self.clock.timeout.connect(self._expire)
        self._bind()
        self._set_mode("demo")
        self._state("未连接", "neutral")

    def _build_connection_bar(self):
        line = QHBoxLayout()
        line.setSpacing(6)
        self.mode = QComboBox()
        self.mode.setAccessibleName("连接模式与型号")
        self.mode.addItem("离线模拟 · 信捷", "demo")
        for model, name in MODELS.items():
            self.mode.addItem(name, model)
        self.host = field("PLC IPv4 地址")
        self.host.setMinimumWidth(118)
        self.port = number("TCP 端口", 1, 65535, 502)
        self.unit = number("站号 Unit ID", 1, 255, 1)
        self.toggle = button("连接", True)
        self.options = button("配置")
        menu = QMenu(self.options)
        self.load_action = menu.addAction("加载设备和点表…")
        self.save_action = menu.addAction("保存设备和点表…")
        menu.addSeparator()
        self.import_action = menu.addAction("导入 Excel 点表…")
        self.export_action = menu.addAction("导出 Excel 点表…")
        menu.addSeparator()
        self.retry_action = menu.addAction("断线后自动重连（最多 3 次）")
        self.retry_action.setCheckable(True)
        self.options.setMenu(menu)
        line.addWidget(self.mode)
        line.addWidget(self.host, 1)
        for widget in (QLabel("端口"), self.port, QLabel("站号"), self.unit, self.toggle, self.options):
            line.addWidget(widget)
        self.content_layout.addLayout(line)

    def _build_watch(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(6)
        tools = QHBoxLayout()
        tools.setSpacing(6)
        self.add = button("添加")
        self.edit = button("编辑")
        self.remove = button("移除")
        self.remove.setToolTip("只从监视表移除，不改变设备上的值")
        self.search = field("筛选地址、名称或分组")
        self.search.setClearButtonEnabled(True)
        self.format = QComboBox()
        self.format.setAccessibleName("当前值显示格式")
        self.format.addItems(("解析值", "十六进制", "二进制"))
        self.interval = number("轮询周期（毫秒）", 100, 60000, 500)
        self.interval.setSuffix(" ms")
        self.interval.setSingleStep(100)
        self.pause = button("暂停")
        self.pause.setCheckable(True)
        self.once = button("读一次")
        for w in (self.add, self.edit, self.remove, self.search, self.format, self.interval, self.pause, self.once):
            tools.addWidget(w, 1 if w is self.search else 0)
        layout.addLayout(tools)
        self.table = watch_table(self.model, "PLC 监视表")
        self.empty = hint("尚无点位。点击“添加”或从“配置”导入 Excel，也可以在连接后浏览连续地址。")
        layout.addWidget(self.empty)
        layout.addWidget(self.table, 1)
        self.stats = hint("")
        layout.addWidget(self.stats)
        self.editor = PointEditor()
        self.editor.hide()
        layout.addWidget(self.editor)
        self.write_area = QWidget()
        row = QHBoxLayout(self.write_area)
        row.setContentsMargins(0, 0, 0, 0)
        self.target = hint("选择一个调试点")
        self.unlock = button("解锁此点")
        self.write_value = field("待写值")
        self.write_value.setMaxLength(240)
        self.preview = button("预览写入")
        row.addWidget(self.target, 2)
        row.addWidget(self.unlock)
        row.addWidget(self.write_value, 1)
        row.addWidget(self.preview)
        layout.addWidget(self.write_area)
        return page

    def _bind(self):
        c = self.connection
        c.ready.connect(self._ready)
        c.state_changed.connect(self._state)
        c.message.connect(self._message)
        c.reply.connect(self._reply)
        c.packets.connect(lambda frames: self.log.packets.appendPlainText("\n".join(frames)))
        self.acknowledge.clicked.connect(self._acknowledge)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        for control in (self.host, self.port, self.unit):
            signal = control.textChanged if control is self.host else control.valueChanged
            signal.connect(self._endpoint_changed)
        self.toggle.clicked.connect(self._toggle)
        self.load_action.triggered.connect(self._load)
        self.save_action.triggered.connect(self._save)
        self.import_action.triggered.connect(self._import_sheet)
        self.export_action.triggered.connect(self._export_sheet)
        self.interval.valueChanged.connect(self.timer.setInterval)
        self.pause.toggled.connect(self._pause)
        self.once.clicked.connect(self._read_once)
        self.add.clicked.connect(lambda: self._edit(False))
        self.edit.clicked.connect(lambda: self._edit(True))
        self.table.doubleClicked.connect(lambda: self._edit(True))
        self.remove.clicked.connect(self._remove)
        self.editor.cancel.connect(self._close_editor)
        self.editor.apply.connect(self._apply_editor)
        self.table.selectionModel().selectionChanged.connect(self._lock)
        self.search.textChanged.connect(self._filter)
        self.format.currentIndexChanged.connect(self._format_changed)
        self.model.changed.connect(self.history.record)
        self.unlock.clicked.connect(self._unlock)
        self.preview.clicked.connect(self._preview)
        self.browser.read_button.clicked.connect(self._browse)
        self.browser.add_button.clicked.connect(self._add_browser)
        self.tabs.currentChanged.connect(self._tab_changed)

    @property
    def model_key(self):
        return "xd5" if self._mode == "demo" else self._mode

    def _device(self):
        if self._mode == "demo":
            return Device("xd5", simulated=True)
        return Device(self.model_key, self.host.text().strip(), self.port.value(), self.unit.value())

    def _mode_changed(self):
        if self.connection.device:
            return
        self._drafts[self._mode] = (
            self.host.text(),
            self.port.value(),
            self.unit.value(),
            self.interval.value(),
            self.model.points,
            self.model.grants.copy() if self._mode == "demo" else set(),
        )
        self._set_mode(self.mode.currentData())

    def _set_mode(self, mode, profile=None):
        self._mode = mode
        demo = mode == "demo"
        if profile:
            d = profile.device
            host, port, unit, rate, points = d.host, d.port, d.unit, profile.interval_ms, profile.points
            grants = set()
        elif mode in self._drafts:
            host, port, unit, rate, points, grants = self._drafts[mode]
        else:
            host, port, unit, rate = "", 502, 1, 500
            points = demo_points() if demo else ()
            grants = {p for p in points if p.address.text in ("D110", "M20")}
        with QSignalBlocker(self.mode), QSignalBlocker(self.host), QSignalBlocker(self.port), QSignalBlocker(self.unit):
            self.mode.setCurrentIndex(self.mode.findData(mode))
            self.host.setPlaceholderText("本机模拟 · 不访问网络" if demo else "PLC IPv4 地址")
            self.host.setText(host)
            self.port.setValue(port)
            self.unit.setValue(unit)
        self.interval.setValue(rate)
        self.retry_action.setChecked(False)
        self._replace(points, grants, reset=True)
        self.browser.reset(self.model_key)
        self._controls()
        if demo and {p.address.text for p in self.model.grants} >= {"D110", "M20"}:
            self.status.set_status("离线模拟不会访问网络。点击“连接”，可用 D110 和 M20 练习单点写入。", "info")
        elif demo:
            self.status.set_status("离线模拟不会访问网络，点击“连接”即可采样。", "info")
        elif mode == "modbus":
            self.status.set_status(
                "通用 Modbus TCP 使用零基偏移。C0 线圈、DI0 离散输入、HR0 保持寄存器、IR0 输入寄存器。"
            )
        else:
            self.status.set_status("请核实机型和地址。支持 M、D、X、Y、HM、HD、SM、SD、ID、QD。X、Y 本体地址用八进制。")

    def _endpoint_changed(self):
        if not self.connection.device:
            if self.model.grants:
                self.status.set_status("设备地址或站号已更改，已清除调试点许可。", "warning")
            if self.model.grants or self.model.samples or self.history.history:
                self._replace(self.model.points, reset=True)
            self.editor.grant.setChecked(False)
            if self.browser.model.points:
                self.browser.clear()
            self.retry_action.setChecked(False)

    def _controls(self):
        busy = bool(self.connection.device)
        demo = self._mode == "demo"
        self.mode.setEnabled(not busy)
        for w in (self.host, self.port, self.unit, self.retry_action):
            w.setEnabled(not busy and not demo)
        self.load_action.setEnabled(not busy)
        self.toggle.setText("断开" if busy else "连接")
        self.toggle.setEnabled(not self.connection.stopping)
        self.log.trace.setEnabled(not demo)
        for w in (self.pause, self.once, self.browser.read_button):
            w.setEnabled(self.connection.online)
        self._write_controls()

    def _selected(self) -> Point | None:
        rows = self.table.selectionModel().selectedRows()
        if rows and 0 <= rows[0].row() < len(self.model.points) and not self.table.isRowHidden(rows[0].row()):
            return self.model.points[rows[0].row()]
        return None

    def _replace(self, points, grants=(), select=0, *, reset=False):
        self._close_editor()
        self.search.clear()
        allowed = {p for p in grants if write_allowed(p, points)}
        self.model.replace(points, allowed, keep=not reset)
        self.history.reset(points, keep=not reset)
        self.empty.setVisible(not points)
        self.stats.setText(f"{len(points)} 个点位  ·  等待采样")
        self._filter()
        if points:
            self.table.selectRow(min(max(0, select), len(points) - 1))
        self._lock()
        if self.connection.online and points and not self.pause.isChecked():
            self._poll()

    def _filter(self):
        needle = self.search.text().strip().casefold()
        for i, p in enumerate(self.model.points):
            self.table.setRowHidden(i, needle not in " ".join((p.address.text, p.name, p.group, p.note)).casefold())
        if not self._selected():
            self.table.clearSelection()
        self._lock()

    def _format_changed(self, index):
        self.model.mode = index
        self.table.setColumnWidth(3, (120, 172, 264)[index])
        self.model.refresh()

    def _edit(self, existing):
        if isinstance(self.connection.pending, Write) or not self.editor.isHidden():
            return
        point = self._selected() if existing else None
        if existing and not point:
            return
        self._lock()
        self.write_area.hide()
        self.editor.show()
        self.editor.start(
            self.model_key, self.model.points.index(point) if point else None, point, point in self.model.grants
        )
        self.content_layout.activate()
        QTimer.singleShot(30, self._scroll_editor)

    def _scroll_editor(self):
        if self.editor.isVisible():
            self.scroll.ensureWidgetVisible(self.editor.save_button, 4, 8)

    def _close_editor(self):
        self.editor.hide()
        self.write_area.show()
        self._lock()

    def _apply_editor(self):
        try:
            items = self.editor.proposed()
            points = list(self.model.points)
            grants = self.model.grants.copy()
            at = self.editor.edit_index
            if at is None:
                at = len(points)
                points.extend(items)
            else:
                grants.discard(points[at])
                points[at] = items[0]
            updated = watch_list(self.model_key, [p.row() for p in points])
            if self.editor.grant.isChecked():
                if len(items) != 1 or not write_allowed(items[0], updated):
                    raise ValueError("调试点必须独立且不可与其他点位重叠")
                grants.add(items[0])
        except ValueError as exc:
            self.editor.preview.setText(str(exc))
            return
        self._replace(updated, grants, at)
        self.status.set_status("监视表已更新。通过“配置”保存点表，调试点许可仅本次有效。", "success")

    def _remove(self):
        point = self._selected()
        if point:
            self._replace(
                tuple(p for p in self.model.points if p != point), self.model.grants, self.model.points.index(point)
            )
            self.status.set_status(f"已从监视表移除 {point.address.text}，设备数据未修改。")

    def _tab_changed(self, index):
        self._lock()
        if index == 3:
            self.log.show_view()

    def _browse(self):
        try:
            request = Read(self.browser.request_points(self.model_key), True, self.log.trace.isChecked())
        except ValueError as exc:
            self.status.set_status(str(exc), "danger")
            return
        if self.connection.submit(request, manual=True):
            self.browser.clear()
            self.status.set_status("正在读取地址区域…", "running")
        else:
            self.status.set_status("当前通讯忙，请稍后再读取区域。", "warning")

    def _add_browser(self):
        if isinstance(self.connection.pending, Write):
            self.status.set_status("正在校验写入，请稍后再更改点表。", "warning")
            return
        rows = sorted(idx.row() for idx in self.browser.table.selectionModel().selectedRows())
        if not rows:
            return
        old = self.model.points
        addresses = {p.address.text for p in old}
        add = [self.browser.model.points[i] for i in rows if self.browser.model.points[i].address.text not in addresses]
        try:
            updated = watch_list(self.model_key, [p.row() for p in (*old, *add)])
        except ValueError as exc:
            self.status.set_status(str(exc), "danger")
            return
        if add:
            self._replace(updated, self.model.grants, len(old))
            self.tabs.setCurrentIndex(0)
        self.status.set_status(f"新增 {len(add)} 个只读监视点，跳过 {len(rows) - len(add)} 个已有地址。")

    def _toggle(self):
        if self.connection.device:
            self.connection.stop()
            return
        try:
            device = self._device()
        except ValueError as exc:
            self.status.set_status(str(exc), "danger")
            return
        self._close_editor()
        self._last_fault = ""
        self._polls = self._errors = 0
        self.connection.start(device, self.retry_action.isChecked())

    def _message(self, text):
        self.log.event_line(text)
        self.status.set_status(text, "danger" if "失败" in text or "会话结束" in text else "info")

    def _state(self, text, tone):
        self.page_header.set_status(text, tone)
        if not self.connection.online:
            self.timer.stop()
            self.clock.stop()
            self.model.expire()
            self.browser.model.expire()
            self.history.trend.gap()
            self._lock()
            if self._mode != "demo" and (self.connection.stopping or self.connection.worker is None):
                self.model.grants.clear()
                self.editor.grant.setChecked(False)
                self.model.refresh()
            if self.connection.device is None:
                with QSignalBlocker(self.pause):
                    self.pause.setChecked(False)
                    self.pause.setText("暂停")
        self._controls()

    def _ready(self):
        self.log.packets.appendPlainText("—— " + self.connection.device.label + " ——")
        self.clock.start()
        if self.pause.isChecked():
            self.status.set_status("重连成功，自动轮询仍已暂停，可用“读一次”刷新。", "warning")
            return
        self.timer.start(self.interval.value())
        if self.model.points:
            self._poll()
        else:
            self.status.set_status("TCP 已连接。添加监视点或读取连续地址，确认设备可响应 Modbus 请求。", "info")

    def _pause(self, paused):
        self._lock()
        self.pause.setText("继续" if paused else "暂停")
        if paused:
            self.timer.stop()
            self.history.trend.gap()
            self.status.set_status("已暂停自动轮询，可用“读一次”刷新。", "warning")
        elif self.connection.online:
            self.timer.start(self.interval.value())
            self._poll()
            self.status.set_status("已恢复轮询。", "info")

    def _poll(self):
        if self.model.points and not self._confirming:
            self.connection.submit(Read(self.model.points, trace=self.log.trace.isChecked()))

    def _read_once(self):
        if not self.model.points:
            self.status.set_status("请先添加点位。", "warning")
        elif not self.connection.submit(Read(self.model.points, trace=self.log.trace.isChecked()), manual=True):
            self.status.set_status("有请求正在处理，请等待本轮采样完成。")

    def _expire(self):
        if self._confirming:
            # Polling is suspended while the question is open. The worker still
            # checks the hard deadline and re-reads the old value before sending.
            return
        self.model.expire(self._fresh_seconds())
        if self._armed and monotonic() >= self._expires:
            self._lock()
            self.status.set_status("单次解锁已过期，请重新核对。", "warning")
        self._write_controls()

    def _fresh_seconds(self):
        return max(3.0, self.interval.value() * 0.003)

    def _acknowledge(self):
        self.review.hide()
        self._write_controls()

    def _reply(self, request: Read | Write, result: Batch | Receipt):
        if isinstance(result, Receipt):
            p = request.plan.point
            if result.sample and p in self.model.points:
                self._sample(p, result.sample)
            elif p in self.model.samples:
                self.model.stale.add(p)
            self.model.refresh()
            self.status.set_status(result.message, "success" if result.success else "danger")
            if result.needs_review:
                self.review_summary.set_status(
                    f"{request.plan.device.label} · {p.address.text} 写入需复核。请查看写入记录并重新读取该点。",
                    "danger",
                )
                self.review.show()
            self._write_controls()
            return
        if request.browse:
            try:
                if request.points != self.browser.request_points(self.model_key):
                    return
            except ValueError:
                return
            self.browser.model.replace(request.points)
            for point, sample in zip(request.points, result.samples):
                self.browser.model.update_sample(point, sample)
            self.browser.model.refresh()
            errors = [s.error for s in result.samples if s.error]
            if errors:
                self.status.set_status(errors[0], "danger")
                self.log.event_line(errors[0])
            else:
                self.status.set_status(
                    f"已读取 {len(request.points)} 个地址 · 快照 {result.samples[-1].timestamp}", "success"
                )
            return
        if request.points is not self.model.points:
            return
        fault = ""
        for p, s in zip(request.points, result.samples):
            self._sample(p, s)
            if s.error and not fault:
                fault = f"{p.address.text} · {s.error}"
        self.model.refresh()
        self._polls += 1
        self._errors += bool(fault)
        if fault != self._last_fault:
            message = fault or "采样恢复正常"
            self.status.set_status(message, "warning" if fault else "success")
            self.log.event_line(message)
            self._last_fault = fault
        self.stats.setText(
            f"{len(request.points)} 个点  ·  {result.blocks} 个读请求  ·  本轮 {result.elapsed_ms:.1f} ms"
            f"  ·  已采样 {self._polls} 轮  ·  异常 {self._errors} 轮"
        )
        self._write_controls()

    def _sample(self, p, s):
        self.model.update_sample(p, s)
        if p == self.history.trend.point:
            self.history.trend.add(s)
        if self._armed == p and (s.error or self._before != s.raw):
            self._lock()
            self.status.set_status("目标值发生变化或读取异常，已取消解锁。", "warning")

    def _lock(self):
        if self._armed:
            self.status.set_status("单次授权已结束，写入已锁定。")
        self._armed = None
        self._before = ()
        self._expires = 0.0
        self.write_value.clear()
        self._write_controls()

    def _write_controls(self):
        p = self._selected()
        editing = not self.editor.isHidden()
        sending = isinstance(self.connection.pending, Write)
        self.edit.setEnabled(bool(p) and not editing and not sending)
        self.remove.setEnabled(self.edit.isEnabled())
        self.add.setEnabled(not editing and not sending)
        self.import_action.setEnabled(not editing and not sending)
        s = self.model.samples.get(p)
        fresh = bool(
            s and not s.error and p not in self.model.stale and monotonic() - s.received <= self._fresh_seconds()
        )
        eligible = (
            self.connection.online
            and self.review.isHidden()
            and not editing
            and not sending
            and fresh
            and p in self.model.grants
        )
        if self._armed and (not eligible or p != self._armed):
            self._lock()
            return
        if not p:
            text = "请选择要查看的点位"
        elif p not in self.model.grants:
            text = f"{p.address.text} · 只读"
            if p.address.writable:
                text += "，可在编辑中指定调试点"
        elif not self.connection.online or not fresh:
            text = f"{p.address.text} · 等待有效采样"
        else:
            value = repr(s.value)
            text = f"{p.address.text}  ·  {p.kind}  ·  {value[:32] + '…' if len(value) > 32 else value}"
        self.target.setText(text)
        seconds = max(0, ceil(self._expires - monotonic()))
        self.unlock.setText(f"取消解锁 ({seconds}s)" if self._armed else "解锁此点")
        self.unlock.setEnabled(bool(eligible))
        self.write_value.setEnabled(self._armed is not None)
        self.preview.setEnabled(self._armed is not None and not self._confirming)

    def _unlock(self):
        if self._armed:
            self._lock()
            self.status.set_status("已取消解锁。")
            return
        self._write_controls()
        if not self.unlock.isEnabled():
            return
        p = self._selected()
        self._armed = p
        self._before = self.model.samples[p].raw
        self._expires = monotonic() + 30.0
        self.write_value.setPlaceholderText("ON / OFF 或 1 / 0" if p.address.bit else "输入待写值")
        self._write_controls()
        self.write_value.setFocus()
        self.status.set_status(f"已解锁 {p.address.text}，限 30 秒内单次写入。请核对设备与调试点用途。", "warning")

    def _preview(self):
        self._expire()
        p = self._armed
        if not p or self._confirming:
            return
        c = self.connection
        if c.pending:
            self.status.set_status("本轮读请求尚未完成，请稍后预览。", "warning")
            return
        try:
            plan = plan_write(c.device, self.model.points, p, self._before, self.write_value.text())
        except ValueError as exc:
            self.status.set_status(str(exc), "danger")
            return
        worker = c.worker
        request = Write(
            plan, self.model.points, frozenset(self.model.grants), self._expires, self.log.trace.isChecked()
        )
        self._confirming = True
        self._write_controls()
        try:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Warning)
            title = "模拟单次写入" if plan.device.simulated else "确认写入真实 PLC"
            box.setWindowTitle(title)
            box.setTextFormat(Qt.PlainText)
            box.setText(f"{title}\n\n{plan.summary}\n\n确认该点仅用于调试，不涉及设备动作或安全控制？")
            box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
            box.setDefaultButton(QMessageBox.No)
            # The modal question pauses periodic reads. Close it at the deadline
            # even if the operator leaves the dialog unattended.
            timeout = QTimer(box)
            timeout.setSingleShot(True)
            timeout.setTimerType(Qt.PreciseTimer)
            timeout.timeout.connect(box.reject)
            timeout.start(max(1, ceil((request.expires - monotonic()) * 1000)))
            approved = box.exec() == QMessageBox.Yes
            timeout.stop()
            box.deleteLater()
        finally:
            self._confirming = False
        valid = (
            p == self._armed
            and p == self._selected()
            and request.points is self.model.points
            and p in self.model.grants
            and self.isVisible()
            and worker is c.worker
            and c.online
            and monotonic() < request.expires
        )
        self._lock()
        if not approved or not valid or not c.submit(request):
            self.status.set_status("已取消或授权过期，未发出写请求。", "warning")
            return
        self._write_controls()
        self.status.set_status("正在复读旧值、单次写入并校验…", "running")

    def _load(self):
        if self.connection.device:
            return
        name, _ = QFileDialog.getOpenFileName(self, "加载设备和点表", str(self.directory), "PLC 配置 (*.json)")
        if not name:
            return
        try:
            profile = load_profile(Path(name))
        except (ValueError, OSError) as exc:
            self.status.set_status(f"配置加载失败，{exc}", "danger")
            return
        if not self._confirm_replace():
            return
        self._set_mode("demo" if profile.device.simulated else profile.device.model, profile)
        self.status.set_status("已加载配置，所有点位只读。核对连接信息后点击“连接”。", "success")

    def _confirm_replace(self):
        return (
            not self.model.points
            or QMessageBox.question(
                self,
                "替换监视表",
                "将替换当前点表并清除本次变化记录。未保存的点位将丢失，继续吗？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            == QMessageBox.Yes
        )

    def _save(self):
        try:
            profile = Profile(self._device(), self.model.points, self.interval.value())
            self.directory.mkdir(parents=True, exist_ok=True)
            name, _ = QFileDialog.getSaveFileName(
                self, "保存设备和点表", str(self.directory / f"{self._mode}.json"), "PLC 配置 (*.json)"
            )
            if name:
                save_profile(Path(name), profile)
                self.status.set_status(f"配置已保存到 {name}，不包含写入许可。", "success")
        except (ValueError, OSError) as exc:
            self.status.set_status(f"配置保存失败，{exc}", "danger")

    def _import_sheet(self):
        from .workbook import import_rows

        name, _ = QFileDialog.getOpenFileName(self, "导入点表", "", "Excel (*.xlsx)")
        if not name:
            return
        try:
            points = watch_list(self.model_key, import_rows(Path(name)))
        except Exception as exc:
            self.status.set_status(f"点表导入失败，{exc}", "danger")
            return
        if self._confirm_replace():
            self._replace(points, reset=True)
            self.tabs.setCurrentIndex(0)
            self.status.set_status(f"已导入 {len(points)} 个只读点位。", "success")

    def _export_sheet(self):
        from .workbook import export_rows

        name, _ = QFileDialog.getSaveFileName(self, "导出点表", "PLC点表.xlsx", "Excel (*.xlsx)")
        if name:
            try:
                export_rows(Path(name), [p.row() for p in self.model.points])
                self.status.set_status(f"已导出 {len(self.model.points)} 个点位到 {name}。", "success")
            except Exception as exc:
                self.status.set_status(f"点表导出失败，{exc}", "danger")

    def hideEvent(self, event):
        self._lock()
        super().hideEvent(event)

    def closeEvent(self, event):
        self.shutdown()
        super().closeEvent(event)

    def shutdown(self):
        self._lock()
        self.timer.stop()
        self.clock.stop()
        self.connection.shutdown()
