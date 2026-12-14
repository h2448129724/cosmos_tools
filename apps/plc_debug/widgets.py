"""Table, editor and address browser for the embedded PLC page."""

from __future__ import annotations

from time import monotonic

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from cosmos_toolbox.ui import DEFAULT_TOKENS, SectionSurface, set_ui_role

from .codec import KINDS, ORDERS
from .core import MAX_POINTS, Point, STRING_KINDS, consecutive, default_order, make_point, parse_address, raw_text
from .session import Sample


def field(hint: str) -> QLineEdit:
    edit = QLineEdit()
    edit.setAccessibleName(hint)
    edit.setPlaceholderText(hint)
    edit.setMaxLength(128)
    edit.setMinimumWidth(52)
    return edit


def number(label: str, minimum: int, maximum: int, value: int) -> QSpinBox:
    widget = QSpinBox()
    widget.setRange(minimum, maximum)
    widget.setValue(value)
    widget.setAccessibleName(label)
    widget.setKeyboardTracking(False)
    return widget


def button(text: str, primary: bool = False) -> QPushButton:
    control = QPushButton(text)
    if primary:
        control.setProperty("buttonRole", "primary")
    return control


def hint(text: str) -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.PlainText)
    label.setWordWrap(True)
    set_ui_role(label, "muted")
    return label


class WatchModel(QAbstractTableModel):
    """Keep selection stable across polls, even for an errored or stale reading."""

    WATCH = (
        ("address", "地址", 86),
        ("name", "名称", 120),
        ("kind", "类型", 92),
        ("value", "当前值", 120),
        ("quality", "质量", 72),
        ("grant", "写入", 72),
        ("count", "变化", 60),
        ("time", "采样时间", 125),
        ("offset", "零基地址", 96),
        ("order", "字序", 76),
        ("hex", "原始字 HEX", 146),
        ("group", "分组", 100),
        ("note", "备注", 220),
    )
    SNAPSHOT = (
        ("address", "地址", 84),
        ("offset", "零基地址", 92),
        ("kind", "类型", 80),
        ("value", "快照值", 92),
        ("hex", "HEX", 76),
        ("binary", "BIN · 位 15 至 0", 168),
        ("quality", "质量", 70),
        ("time", "采样时间", 124),
    )
    changed = Signal(object, object, object)

    def __init__(self, parent=None, *, snapshot=False):
        super().__init__(parent)
        self.columns = self.SNAPSHOT if snapshot else self.WATCH
        self.points: tuple[Point, ...] = ()
        self.grants: set[Point] = set()
        self.samples: dict[Point, Sample] = {}
        self.counts: dict[Point, int] = {}
        self.last_change: dict[Point, float] = {}
        self.stale: set[Point] = set()
        self.mode = 0

    def replace(self, points: tuple[Point, ...], grants=(), *, keep=False) -> None:
        self.beginResetModel()
        self.points = points
        self.grants = set(grants)
        retained = set(points) if keep else set()
        for values in (self.samples, self.counts, self.last_change):
            for removed in values.keys() - retained:
                del values[removed]
        self.stale.intersection_update(retained)
        self.endResetModel()

    def refresh(self) -> None:
        if self.points:
            self.dataChanged.emit(self.index(0, 0), self.index(len(self.points) - 1, len(self.columns) - 1))

    def expire(self, age: float = 0) -> None:
        limit = monotonic() - age
        expired = {p for p, s in self.samples.items() if s.received <= limit}
        faded = [p for p, stamp in self.last_change.items() if monotonic() - stamp >= 0.7]
        for p in faded:
            del self.last_change[p]
        if faded or not expired.issubset(self.stale):
            self.stale.update(expired)
            self.refresh()

    def update_sample(self, point: Point, sample: Sample) -> None:
        old = self.samples.get(point)
        if old and not old.error and not sample.error and point not in self.stale and old.raw != sample.raw:
            self.counts[point] = self.counts.get(point, 0) + 1
            self.last_change[point] = sample.received
            self.changed.emit(point, old, sample)
        self.samples[point] = sample
        self.stale.discard(point)

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.points)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.columns)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal:
            return self.columns[section][1]
        return None

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        p = self.points[index.row()]
        a = p.address
        column = self.columns[index.column()][0]
        s = self.samples.get(p)
        stale = p in self.stale
        if role == Qt.TextAlignmentRole and column not in ("name", "group", "note"):
            return int(Qt.AlignCenter)
        if role == Qt.ForegroundRole:
            if stale:
                return QColor(DEFAULT_TOKENS.text_weak)
            if column == "quality" and s:
                return QColor(DEFAULT_TOKENS.danger if s.error else DEFAULT_TOKENS.success)
        if (
            role == Qt.BackgroundRole
            and column == "value"
            and not stale
            and monotonic() - self.last_change.get(p, -1) < 0.7
        ):
            return QColor(DEFAULT_TOKENS.success_bg)
        if role == Qt.ToolTipRole:
            return f"{a.text} → {a.area}{a.start} · {p.size} {'位' if a.bit else '字'} · {p.order}\n" + (
                s.error if s and s.error else f"{p.note}\n{s.value if s else ''}"
            )
        if role != Qt.DisplayRole:
            return None
        if column == "value":
            if not s or not s.raw:
                return "—"
            if self.mode:
                return raw_text(s.raw, self.mode == 2)
            return s.value if not s.error else "—"
        if column == "quality":
            return "已过期" if stale else ("未采样" if not s else ("异常" if s.error else "正常"))
        if column in ("hex", "binary"):
            if not s or not s.raw:
                return "—"
            if a.bit:
                return str(s.raw[0])
            return raw_text(s.raw, column == "binary")
        return {
            "address": a.text,
            "name": p.name or "—",
            "kind": p.kind,
            "grant": "调试点" if p in self.grants else "只读",
            "count": str(self.counts.get(p, 0)),
            "time": s.timestamp[11:] if s else "—",
            "offset": f"{a.area}{a.start}",
            "order": "—" if a.bit else p.order,
            "group": p.group,
            "note": p.note,
        }.get(column)


def watch_table(model: WatchModel, name: str) -> QTableView:
    table = QTableView()
    table.setAccessibleName(name)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setSelectionMode(QAbstractItemView.SingleSelection)
    table.setAlternatingRowColors(True)
    table.setShowGrid(False)
    table.setWordWrap(False)
    table.setModel(model)
    table.setMinimumHeight(168)
    table.verticalHeader().hide()
    table.verticalHeader().setDefaultSectionSize(31)
    table.horizontalHeader().setStretchLastSection(True)
    table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
    for i, (_, _, w) in enumerate(model.columns):
        table.setColumnWidth(i, w)
    return table


class PointEditor(SectionSurface):
    """Inline editor. A write designation is local only, never obtained from imported fields."""

    apply = Signal()
    cancel = Signal()

    def __init__(self):
        super().__init__()
        self.edit_index: int | None = None
        self.model = "xd5"
        grid = QGridLayout()
        self.address = field("起始地址")
        self.kind = QComboBox()
        self.kind.setAccessibleName("数据类型")
        self.kind.addItems(KINDS)
        self.order = QComboBox()
        self.order.setAccessibleName("字序")
        self.order.addItems(ORDERS)
        self.order.setToolTip("ABCD 高字在前，CDAB 低字在前。BADC 字内交换，DCBA 同时交换字和字节。")
        self.words = number("字符串字数", 1, 60, 8)
        self.count = number("连续点数", 1, MAX_POINTS, 1)
        self.name = field("名称")
        self.group = field("分组")
        self.note = field("备注")
        for col, (name, widget) in enumerate(
            (
                ("地址", self.address),
                ("类型", self.kind),
                ("字序", self.order),
                ("字符串字数", self.words),
                ("连续点数", self.count),
            )
        ):
            grid.addWidget(QLabel(name), 0, col)
            grid.addWidget(widget, 1, col)
        grid.setColumnStretch(0, 1)
        self.body_layout.addLayout(grid)
        fields = QHBoxLayout()
        for widget in (self.name, self.group, self.note):
            fields.addWidget(widget)
        self.body_layout.addLayout(fields)
        self.preview = hint("")
        self.body_layout.addWidget(self.preview)
        row = QHBoxLayout()
        self.grant = QCheckBox("指定为调试点，允许单次解锁")
        self.grant.setToolTip("仅限已核实的非安全、非执行机构调试变量。写入许可不导入、不保存。")
        row.addWidget(self.grant)
        row.addStretch()
        self.save_button = button("加入监视", True)
        self.cancel_button = button("取消")
        row.addWidget(self.cancel_button)
        row.addWidget(self.save_button)
        self.body_layout.addLayout(row)
        self.save_button.clicked.connect(self.apply.emit)
        self.cancel_button.clicked.connect(self.cancel.emit)
        self.address.textChanged.connect(self._address_changed)
        self.kind.currentTextChanged.connect(self._kind_changed)
        self.count.valueChanged.connect(self._refresh)
        self.words.valueChanged.connect(self._layout_changed)
        self.order.currentIndexChanged.connect(self._layout_changed)

    def start(self, model: str, index: int | None, point: Point | None, grant: bool) -> None:
        self.model = model
        self.edit_index = index
        self.count.setValue(1)
        self.count.setEnabled(index is None)
        self.address.setPlaceholderText("HR0 / C0" if model == "modbus" else "D100 / M10")
        self.address.setText(point.address.text if point else "")
        self.kind.setCurrentText(point.kind if point else "UINT16")
        self.order.setCurrentText(point.order if point else "ABCD")
        self.words.setValue(point.words if point and point.kind in STRING_KINDS else 8)
        self.name.setText(point.name if point else "")
        self.group.setText(point.group if point else "")
        self.note.setText(point.note if point else "")
        self.grant.setChecked(grant)
        self.save_button.setText("保存修改" if index is not None else "加入监视")
        self._refresh()
        self.address.setFocus()
        self.address.selectAll()

    def _address_changed(self):
        self.grant.setChecked(False)
        try:
            a = parse_address(self.model, self.address.text())
        except ValueError:
            pass
        else:
            if a.bit:
                self.kind.setCurrentText("BOOL")
            elif self.kind.currentText() == "BOOL":
                self.kind.setCurrentText("UINT16")
        self._refresh()

    def _kind_changed(self):
        self.grant.setChecked(False)
        self.order.setCurrentText(default_order(self.model, self.kind.currentText()))
        self._refresh()

    def _layout_changed(self):
        self.grant.setChecked(False)
        self._refresh()

    def proposed(self) -> tuple[Point, ...]:
        point = make_point(
            self.model,
            dict(
                address=self.address.text(),
                kind=self.kind.currentText(),
                order=self.order.currentText(),
                words=str(self.words.value()),
                name=self.name.text(),
                group=self.group.text(),
                note=self.note.text(),
            ),
        )
        return consecutive(point, self.count.value())

    def _refresh(self):
        kind = self.kind.currentText()
        self.order.setEnabled(kind != "BOOL")
        self.words.setEnabled(kind in STRING_KINDS)
        try:
            proposed = self.proposed()
        except ValueError as exc:
            self.preview.setText(str(exc))
            self.grant.setEnabled(False)
            self.grant.setChecked(False)
            self.save_button.setEnabled(False)
            return
        self.save_button.setEnabled(True)
        p = proposed[0]
        a = p.address
        first, last = a.start, a.start + p.size * len(proposed) - 1
        area = {"C": "线圈", "DI": "离散输入", "HR": "保持寄存器", "IR": "输入寄存器"}[a.area]
        end = "" if first == last else f"–{a.offset(last - first)}"
        offsets = str(first) if first == last else f"{first}–{last}"
        self.preview.setText(f"{a.text}{end}  ·  {area} {a.area}  ·  零基偏移 {offsets}  ·  {len(proposed)} 个点")
        can_grant = a.writable and len(proposed) == 1
        self.grant.setEnabled(can_grant)
        if not can_grant:
            self.grant.setChecked(False)


class Browser(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        self.address = field("起始地址")
        self.count = number("连续数量", 1, 125, 16)
        self.read_button = button("读取区域", True)
        self.add_button = button("选中行加入监视")
        self.add_button.setEnabled(False)
        for w in (QLabel("起始地址"), self.address, QLabel("数量"), self.count, self.read_button, self.add_button):
            row.addWidget(w)
        layout.addLayout(row)
        self.help = hint("")
        layout.addWidget(self.help)
        self.model = WatchModel(self, snapshot=True)
        self.table = watch_table(self.model, "连续地址快照")
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.selectionModel().selectionChanged.connect(self._selection)
        self.address.textChanged.connect(self.clear)
        self.count.valueChanged.connect(self.clear)
        layout.addWidget(self.table, 1)

    def _selection(self):
        self.add_button.setEnabled(bool(self.table.selectionModel().selectedRows()))

    def clear(self):
        self.model.replace(())
        self.add_button.setEnabled(False)

    def reset(self, model: str):
        self.clear()
        self.address.setText("HR0" if model == "modbus" else "D100")
        self.help.setText(
            ("C、DI、HR、IR 使用零基十进制偏移。" if model == "modbus" else "本体 X、Y 用八进制，M、D 用十进制。")
            + "按单个位或无符号 16 位字读取快照，支持多选。"
        )

    def request_points(self, model: str):
        addr = parse_address(model, self.address.text())
        point = make_point(model, dict(address=addr.text, kind="BOOL" if addr.bit else "UINT16"))
        return consecutive(point, self.count.value())
