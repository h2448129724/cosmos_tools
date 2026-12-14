"""Short, bounded device traces and persistent write receipts."""

from __future__ import annotations

from collections import deque
import csv
from datetime import datetime
import math
from pathlib import Path
import re
import sqlite3
from time import monotonic

from PySide6.QtCore import QPointF, QRectF, Qt, QSignalBlocker, QTimer
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QPlainTextEdit,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from cosmos_toolbox.ui import DEFAULT_TOKENS, set_ui_role

from .core import Point, STRING_KINDS
from .session import Sample
from .storage import WriteJournal
from .widgets import button, hint


def _csv_text(text: str) -> str:
    """Keep signed measurements numeric and quote potential spreadsheet formulas."""
    if text.lstrip().startswith(("=", "+", "-", "@")) and not re.fullmatch(r"[+-]\d+(?:\.\d*)?(?:[Ee][+-]?\d+)?", text):
        return "'" + text
    return text


def _viewer(label: str, limit: int) -> QPlainTextEdit:
    edit = QPlainTextEdit()
    edit.setAccessibleName(label)
    edit.setReadOnly(True)
    edit.setMaximumBlockCount(limit)
    edit.setLineWrapMode(QPlainTextEdit.NoWrap)
    set_ui_role(edit, "logViewer")
    return edit


class LogPanel(QWidget):
    def __init__(self, journal: WriteJournal):
        super().__init__()
        self.journal = journal
        layout = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.trace = QCheckBox("记录收发报文 (HEX)")
        self.trace.setToolTip("仅真实 TCP 连接。每轮最多显示最近 100 帧。")
        self.view = QComboBox()
        self.view.setAccessibleName("日志类别")
        self.view.addItems(("通讯事件", "原始报文", "写入记录"))
        self.refresh = button("刷新记录")
        self.clear = button("清空显示")
        self.export = button("导出日志")
        bar.addWidget(self.view)
        bar.addWidget(self.trace)
        bar.addStretch()
        for b in (self.refresh, self.clear, self.export):
            bar.addWidget(b)
        layout.addLayout(bar)
        self.events = _viewer("通讯事件", 1500)
        self.packets = _viewer("收发报文", 1000)
        self.writes = _viewer("最近 200 条写入记录", 1800)
        self.editors = (self.events, self.packets, self.writes)
        for edit in self.editors:
            layout.addWidget(edit, 1)
        self.note = hint("")
        layout.addWidget(self.note)
        self.refresh.clicked.connect(self.show_view)
        self.view.currentIndexChanged.connect(self.show_view)
        self.clear.clicked.connect(lambda: self.editors[self.view.currentIndex()].clear())
        self.export.clicked.connect(self.save)
        self.show_view()

    def event_line(self, text):
        self.events.appendPlainText(datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + "  " + text)

    def show_view(self):
        i = self.view.currentIndex()
        for n, edit in enumerate(self.editors):
            edit.setVisible(i == n)
        self.refresh.setVisible(i == 2)
        self.clear.setVisible(i != 2)
        self.note.setText(
            (
                "最近 1500 行，保留连接、采样异常和写入结果。",
                "仅记录启用后的 TCP 报文，最多保留 1000 行。",
                "本机最近 200 条写入记录，包含设备、原始字与校验结果。",
            )[i]
        )
        if i == 2:
            try:
                self.writes.setPlainText("\n\n".join(self.journal.recent()) or "暂无写入记录")
            except (sqlite3.Error, OSError) as exc:
                self.note.setText(f"无法打开写入记录，{exc}")

    def save(self):
        name, _ = QFileDialog.getSaveFileName(
            self, "导出日志", "PLC-" + self.view.currentText() + ".txt", "文本 (*.txt)"
        )
        if name:
            try:
                Path(name).write_text(self.editors[self.view.currentIndex()].toPlainText(), encoding="utf-8")
                self.note.setText(f"已导出到 {name}")
            except OSError as exc:
                self.note.setText(f"导出失败，{exc}")


class Trend(QWidget):
    """Plot one numeric watch variable against monotonic time. Gaps mean no data."""

    def __init__(self):
        super().__init__()
        self.setAccessibleName("最近 60 秒采样趋势")
        self.setMinimumHeight(120)
        self.point = None
        self.samples = deque(maxlen=720)

    def add(self, sample: Sample):
        value = None
        if not sample.error:
            value = float(sample.raw[0]) if self.point.address.bit else float(sample.value)
        self.samples.append((sample.received, value))
        self.update()

    def gap(self):
        if self.samples and self.samples[-1][1] is not None:
            self.samples.append((monotonic(), None))
            self.update()

    def paintEvent(self, event):
        t = DEFAULT_TOKENS
        with QPainter(self) as painter:
            painter.fillRect(self.rect(), QColor(t.surface))
            painter.setPen(QColor(t.text_secondary))
            now = self.samples[-1][0] if self.samples else 0
            points = [(stamp, v) for stamp, v in self.samples if stamp >= now - 60]
            vals = [v for _, v in points if v is not None]
            if not vals:
                painter.drawText(self.rect(), Qt.AlignCenter, "等待数值采样")
                return
            lo, hi = min(vals), max(vals)
            if self.point.address.bit:
                lo, hi = 0, 1
            left = max(52, max(self.fontMetrics().horizontalAdvance(f"{v:.6g}") for v in (lo, hi)) + 12)
            w, h = max(1, self.width() - left - 28), self.height() - 44
            # Fit short captures to the chart instead of squeezing them against the right edge.
            span = next(seconds for seconds in (4, 12, 24, 60) if now - points[0][0] <= seconds)
            for seconds in range(span, -1, -span // 4):
                x = left + w * (1 - seconds / span)
                painter.setPen(QColor(t.border_weak))
                painter.drawLine(QPointF(x, 16), QPointF(x, h + 16))
                painter.setPen(QColor(t.text_secondary))
                painter.drawText(QRectF(x - 25, h + 19, 50, 24), Qt.AlignCenter, f"−{seconds}s" if seconds else "最近")
            for value, y in [(hi, 16), (lo, h + 16)] if hi != lo else [(hi, h / 2 + 16)]:
                painter.drawText(QRectF(0, y - 10, left - 8, 20), Qt.AlignRight | Qt.AlignVCenter, f"{value:.6g}")
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(QPen(QColor(t.primary), 2))
            previous = None
            for stamp, v in points:
                if v is None:
                    previous = None
                    continue
                ratio = 0.5 if hi == lo else (hi - v) / (hi - lo)
                if not math.isfinite(ratio):
                    ratio = (hi / 2 - v / 2) / (hi / 2 - lo / 2)
                p = QPointF(left + (1 - (now - stamp) / span) * w, 16 + ratio * h)
                if previous is not None:
                    if self.point.address.bit:
                        corner = QPointF(p.x(), previous.y())
                        painter.drawLine(previous, corner)
                        previous = corner
                    painter.drawLine(previous, p)
                else:
                    painter.drawPoint(p)
                previous = p


class HistoryPanel(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.pick = QComboBox()
        self.pick.setMinimumContentsLength(12)
        self.pick.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.pick.setAccessibleName("趋势变量")
        self.export = button("导出变化 CSV")
        bar.addWidget(self.pick, 1)
        bar.addWidget(self.export)
        layout.addLayout(bar)
        self.trend = Trend()
        layout.addWidget(self.trend, 1)
        self.events = _viewer("全部点位的变化记录", 2000)
        # The hidden tab's default text-edit height otherwise pushes the write controls
        # off-screen on a 960 x 640 workbench.
        self.events.setMinimumHeight(84)
        self.events.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        layout.addWidget(self.events, 1)
        self.note = hint("趋势从选中变量时开始，最多显示 60 秒。下方记录最近 2000 次变化，轮询可能漏掉短脉冲。")
        layout.addWidget(self.note)
        self.history = deque(maxlen=2000)
        self._pending = deque(maxlen=2000)
        self.pick.currentIndexChanged.connect(self._select)
        self.export.clicked.connect(self.save)

    def reset(self, points, *, keep=False):
        if not keep:
            self.events.clear()
            self.history.clear()
            self._pending.clear()
        with QSignalBlocker(self.pick):
            self.pick.clear()
            for p in points:
                if p.kind not in STRING_KINDS:
                    self.pick.addItem(f"{p.address.text}  {p.name}", p)
                    if keep and p == self.trend.point:
                        self.pick.setCurrentIndex(self.pick.count() - 1)
        if not keep or self.trend.point != self.pick.currentData():
            self._select()

    def _select(self):
        self.trend.point = self.pick.currentData()
        self.trend.samples.clear()
        self.trend.update()

    def record(self, point: Point, old: Sample, new: Sample):
        event = (new.timestamp, point.address.text, point.name, old.value, new.value)
        self.history.append(event)
        if self.isVisible():
            # A large read can change hundreds of signals. Lay out their text once per batch.
            if not self._pending:
                QTimer.singleShot(0, self._flush)
            self._pending.append(self._line(event))

    def _flush(self):
        if self._pending:
            self.events.appendPlainText("\n".join(self._pending))
            self._pending.clear()

    @staticmethod
    def _line(event):
        stamp, address, name, old, new = event
        return f"{stamp}  {address}  {name}  {old!r} → {new!r}"

    def showEvent(self, event):
        super().showEvent(event)
        self._pending.clear()
        self.events.setPlainText("\n".join(map(self._line, self.history)))
        self.events.verticalScrollBar().setValue(self.events.verticalScrollBar().maximum())

    def save(self):
        name, _ = QFileDialog.getSaveFileName(self, "导出变化", "PLC-变化.csv", "CSV (*.csv)")
        if not name:
            return
        try:
            with Path(name).open("w", encoding="utf-8-sig", newline="") as stream:
                out = csv.writer(stream)
                out.writerow(["采样时间", "地址", "名称", "原值", "新值"])
                for event in self.history:
                    out.writerow(map(_csv_text, event))
            self.note.setText(f"已导出 {len(self.history)} 条记录到 {name}")
        except OSError as exc:
            self.note.setText(f"导出失败，{exc}")
