from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QEvent, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QKeyEvent
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .capabilities import CapabilityCatalog, STAGE_TITLES
from .capability_catalog import short_title
from .layout_presentation import LayoutPresentation
from .project_context import ProjectState
from .project_session import ProjectArtifact
from .ui.primitives import PathField, set_tone, set_ui_role


def _refresh_widget_style(widget: QWidget) -> None:
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


def _open_local_path(path_text: str) -> bool:
    raw = str(path_text or "").strip()
    if not raw:
        return False
    target = Path(raw)
    if not target.exists():
        return False
    open_target = target if target.is_dir() else target.parent
    return bool(QDesktopServices.openUrl(QUrl.fromLocalFile(str(open_target))))


def _truncate_label(text: str, limit: int = 18) -> str:
    if len(text) <= limit:
        return text
    return text[: max(1, limit - 1)] + "…"


class NavigationRail(QFrame):
    """Project-flow navigation projected from the capability catalog."""

    currentChanged = Signal(int)
    collapse_requested = Signal()

    def __init__(self, catalog: CapabilityCatalog, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.catalog = catalog
        self._keys: list[str] = []
        self._buttons: list[QPushButton] = []
        self._buttons_by_key: dict[str, QPushButton] = {}
        self._headings: list[QLabel] = []
        self._stage_groups: list[tuple[QLabel, list[str]]] = []
        self._current_index = -1
        self._compact = False
        self._can_toggle_collapse = True
        self.setObjectName("navigationRail")
        self.setMinimumWidth(196)
        self.setMaximumWidth(232)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 14, 12, 12)
        outer.setSpacing(6)

        brand_row = QHBoxLayout()
        brand_row.setContentsMargins(2, 0, 0, 0)
        brand_row.setSpacing(4)
        self.brand = QLabel("COSMOS")
        self.brand.setObjectName("navigationBrand")
        brand_row.addWidget(self.brand, 1)
        self.collapse_button = QPushButton("«")
        self.collapse_button.setObjectName("navigationCollapse")
        self.collapse_button.setFixedSize(26, 26)
        self.collapse_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.collapse_button.setAccessibleName("折叠或展开导航栏")
        self.collapse_button.setToolTip("折叠导航栏 (Ctrl+B)")
        self.collapse_button.clicked.connect(self.collapse_requested)
        brand_row.addWidget(self.collapse_button)
        outer.addLayout(brand_row)

        self.subtitle = QLabel("个人项目工作台")
        self.subtitle.setObjectName("navigationSubtitle")
        outer.addWidget(self.subtitle)

        self.search_edit = QLineEdit()
        self.search_edit.setObjectName("navigationSearch")
        self.search_edit.setPlaceholderText("筛选功能…")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setAccessibleName("筛选左侧导航功能")
        self.search_edit.setToolTip("按名称、说明或关键词过滤功能；按 Enter 直接打开首项")
        self.search_edit.textChanged.connect(self._apply_filter)
        self.search_edit.returnPressed.connect(self._activate_first_match)
        self.search_edit.installEventFilter(self)
        outer.addWidget(self.search_edit)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        content.setObjectName("navigationContent")
        self.content_layout = QVBoxLayout(content)
        self.content_layout.setContentsMargins(0, 6, 0, 0)
        self.content_layout.setSpacing(2)
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)
        self._scroll = scroll

        for stage, capabilities in catalog.grouped():
            heading = QLabel(STAGE_TITLES[stage])
            heading.setObjectName("navigationSection")
            self._headings.append(heading)
            self.content_layout.addWidget(heading)
            group_keys: list[str] = []
            for capability in capabilities:
                self._add_capability(capability.key, capability.title, capability.description)
                group_keys.append(capability.key)
            self._stage_groups.append((heading, group_keys))

        self.empty_label = QLabel("未找到匹配功能")
        self.empty_label.setObjectName("navigationEmpty")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.hide()
        self.content_layout.addWidget(self.empty_label)
        self.content_layout.addStretch(1)

    @property
    def is_compact(self) -> bool:
        return self._compact

    def set_collapse_enabled(self, enabled: bool) -> None:
        self._can_toggle_collapse = bool(enabled)
        self.collapse_button.setEnabled(self._can_toggle_collapse)
        self._update_collapse_button()

    def _update_collapse_button(self) -> None:
        if self._compact:
            self.collapse_button.setText("»")
            tip = "展开导航栏 (Ctrl+B)" if self._can_toggle_collapse else "窗口较窄，导航栏自动保持紧凑模式"
        else:
            self.collapse_button.setText("«")
            tip = "折叠导航栏 (Ctrl+B)"
        self.collapse_button.setToolTip(tip)

    def set_compact(self, compact: bool) -> None:
        compact = bool(compact)
        if compact == self._compact:
            self._update_collapse_button()
            return
        self._compact = compact
        if compact:
            self.setMinimumWidth(88)
            self.setMaximumWidth(88)
            self.layout().setContentsMargins(8, 12, 8, 12)
            # The scrollbar would cover the short labels; the wheel still scrolls.
            self._scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            self.brand.setText("C")
            self.brand.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.subtitle.hide()
            self.search_edit.hide()
            if self.search_edit.text():
                self.search_edit.clear()
        else:
            self._scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            self.setMinimumWidth(196)
            self.setMaximumWidth(232)
            self.layout().setContentsMargins(12, 14, 12, 12)
            self.brand.setText("COSMOS")
            self.brand.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            self.subtitle.show()
            self.search_edit.show()
        self._update_collapse_button()
        for button in self._buttons:
            title = str(button.property("fullTitle") or button.text())
            desc = str(button.property("fullDescription") or "")
            button.setText(str(button.property("shortTitle") or title) if compact else title)
            button.setToolTip(f"{title}\n{desc}" if desc else title)
            button.setAccessibleName(title)
            button.setProperty("compact", compact)
            _refresh_widget_style(button)
        self._apply_filter(self.search_edit.text())

    def _add_capability(self, key: str, title: str, description: str = "") -> None:
        index = len(self._keys)
        button = QPushButton(title)
        button.setObjectName("navigationItem")
        button.setCheckable(True)
        button.setProperty("navItem", True)
        button.setProperty("fullTitle", title)
        button.setProperty("fullDescription", description)
        button.setProperty("shortTitle", short_title(key, title))
        button.setToolTip(f"{title}\n{description}" if description else title)
        button.setAccessibleName(title)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.clicked.connect(lambda checked=False, row=index: self.setCurrentIndex(row))
        self._keys.append(key)
        self._buttons.append(button)
        self._buttons_by_key[key] = button
        self.content_layout.addWidget(button)

    def _apply_filter(self, query: str) -> None:
        text = query.strip()
        if not text or self._compact:
            for heading, group_keys in self._stage_groups:
                heading.setVisible(not self._compact)
                for key in group_keys:
                    self._buttons_by_key[key].setVisible(True)
            self.empty_label.hide()
            return
        matched_keys = {item.key for item in self.catalog.search(text)}
        any_visible = False
        for heading, group_keys in self._stage_groups:
            group_has_match = False
            for key in group_keys:
                visible = key in matched_keys
                self._buttons_by_key[key].setVisible(visible)
                if visible:
                    group_has_match = True
                    any_visible = True
            heading.setVisible(group_has_match)
        self.empty_label.setVisible(not any_visible)

    def _activate_first_match(self) -> None:
        query = self.search_edit.text().strip()
        if not query:
            return
        matches = self.catalog.search(query)
        if not matches:
            return
        row = self.index_for_key(matches[0].key)
        if row >= 0:
            self.setCurrentIndex(row)

    def eventFilter(self, watched, event) -> bool:
        if watched is self.search_edit and event.type() == QEvent.Type.KeyPress:
            if isinstance(event, QKeyEvent) and event.key() == Qt.Key.Key_Escape and self.search_edit.text():
                self.search_edit.clear()
                return True
        return super().eventFilter(watched, event)

    def count(self) -> int:
        return len(self._keys)

    def currentIndex(self) -> int:
        return self._current_index

    def tabData(self, index: int) -> str | None:
        return self._keys[index] if 0 <= index < len(self._keys) else None

    def index_for_key(self, key: str) -> int:
        try:
            return self._keys.index(key)
        except ValueError:
            return -1

    def setCurrentIndex(self, index: int) -> None:
        if not 0 <= index < len(self._keys):
            return
        previous = self._current_index
        self._current_index = index
        for row, button in enumerate(self._buttons):
            button.setChecked(row == index)
        if previous != index:
            self.currentChanged.emit(index)


class ProjectHeader(QFrame):
    settings_requested = Signal()
    quick_jump_requested = Signal()
    dataset_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("projectHeader")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(18, 7, 14, 7)
        layout.setSpacing(10)

        text = QVBoxLayout()
        text.setSpacing(0)
        self.project_label = QLabel("未命名项目")
        self.project_label.setObjectName("projectHeaderTitle")
        self.activity_label = QLabel("项目 / 项目概览")
        self.activity_label.setObjectName("projectHeaderBreadcrumb")
        text.addWidget(self.project_label)
        text.addWidget(self.activity_label)
        layout.addLayout(text)
        layout.addStretch(1)

        self.quick_jump_button = QPushButton("快速跳转  Ctrl+K")
        self.quick_jump_button.setObjectName("quickJumpButton")
        self.quick_jump_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.quick_jump_button.setAccessibleName("快速跳转功能")
        self.quick_jump_button.setToolTip("搜索并快速切换工具页面或工作台动作 (Ctrl+K)")
        self.quick_jump_button.clicked.connect(self.quick_jump_requested)
        layout.addWidget(self.quick_jump_button)

        self.dataset_chip = QPushButton("数据集未选择")
        self.dataset_chip.setObjectName("contextChip")
        self.dataset_chip.setCursor(Qt.CursorShape.PointingHandCursor)
        self.dataset_chip.setAccessibleName("当前数据集")
        self.dataset_chip.clicked.connect(self.dataset_requested)
        layout.addWidget(self.dataset_chip)

        self.settings_button = QPushButton("项目设置")
        self.settings_button.setObjectName("headerSettingsButton")
        self.settings_button.setCheckable(True)
        self.settings_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.settings_button.setAccessibleName("项目设置面板")
        self.settings_button.setToolTip("打开或关闭项目上下文设置 (Ctrl+,)")
        self.settings_button.clicked.connect(self.settings_requested)
        layout.addWidget(self.settings_button)

    def apply_state(self, state: ProjectState) -> None:
        self.project_label.setText(state.project_name or "未命名项目")
        if state.dataset_root:
            folder_name = Path(state.dataset_root).name or state.dataset_root
            self.dataset_chip.setText(f"数据集：{_truncate_label(folder_name, 16)}")
            self.dataset_chip.setToolTip(f"{state.dataset_root}\n点击打开项目设置")
            self.dataset_chip.setProperty("configured", True)
        else:
            self.dataset_chip.setText("数据集未选择")
            self.dataset_chip.setToolTip("点击打开项目设置并选择数据集根目录")
            self.dataset_chip.setProperty("configured", False)
        _refresh_widget_style(self.dataset_chip)

    def set_activity(self, stage_title: str, activity_title: str) -> None:
        self.activity_label.setText(f"{stage_title}  /  {activity_title}")

    def set_inspector_open(self, opened: bool) -> None:
        blocked = self.settings_button.blockSignals(True)
        self.settings_button.setChecked(bool(opened))
        self.settings_button.blockSignals(blocked)


class ActivityHost(QFrame):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("activityHost")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 12)
        layout.setSpacing(10)

        self.header = QFrame()
        self.header.setObjectName("activityTitleBar")
        header_layout = QVBoxLayout(self.header)
        header_layout.setContentsMargins(2, 0, 2, 4)
        header_layout.setSpacing(2)
        self.title = QLabel()
        self.title.setObjectName("activityTitle")
        self.description = QLabel()
        self.description.setObjectName("activityDescription")
        self.description.setWordWrap(True)
        header_layout.addWidget(self.title)
        header_layout.addWidget(self.description)
        layout.addWidget(self.header)

        self.stack = QStackedWidget()
        self.stack.setObjectName("activityStack")
        layout.addWidget(self.stack, 1)

    def set_activity(self, title: str, description: str) -> None:
        self.title.setText(title)
        self.description.setText(description)

    def set_nested(self, nested: bool) -> None:
        self.header.setVisible(not nested)

    def apply_layout(self, presentation: LayoutPresentation) -> None:
        layout = self.layout()
        layout.setContentsMargins(
            presentation.page_margin,
            presentation.page_margin,
            presentation.page_margin,
            max(10, presentation.page_margin - 4),
        )
        layout.setSpacing(presentation.page_spacing)
        self.setProperty("density", presentation.density.value)


class ProjectInspector(QFrame):
    dataset_requested = Signal()
    image_dir_requested = Signal()
    annotation_dir_requested = Signal()
    output_root_requested = Signal()
    close_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("projectInspector")
        self.setMinimumWidth(296)
        self.setMaximumWidth(372)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(8)

        header = QHBoxLayout()
        title = QLabel("项目上下文")
        title.setObjectName("inspectorTitle")
        header.addWidget(title)
        header.addStretch(1)
        close_button = QPushButton("×")
        close_button.setObjectName("inspectorClose")
        close_button.setProperty("buttonRole", "ghost")
        close_button.setFixedSize(28, 28)
        close_button.setToolTip("关闭项目设置 (Esc)")
        close_button.clicked.connect(self.close_requested)
        header.addWidget(close_button)
        outer.addLayout(header)

        self.readiness_summary = QLabel("路径就绪度 0/3 · 可直接拖入文件夹")
        self.readiness_summary.setObjectName("inspectorSummary")
        self.readiness_summary.setWordWrap(True)
        outer.addWidget(self.readiness_summary)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        content.setObjectName("inspectorContent")
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 4, 2, 8)
        content_layout.setSpacing(10)

        self.project_name_edit = self._field(content_layout, "项目名称", placeholder="输入项目名称")
        self.dataset_field = self._make_path_field(
            content_layout, "数据集", self.dataset_requested, placeholder="选择或拖入数据集根目录"
        )
        self.image_dir_field = self._make_path_field(
            content_layout, "图片目录", self.image_dir_requested, placeholder="选择或拖入图片目录"
        )
        self.annotation_dir_field = self._make_path_field(
            content_layout, "标注目录", self.annotation_dir_requested, placeholder="选择或拖入标注目录"
        )
        self.output_root_field = self._make_path_field(
            content_layout, "产物目录", self.output_root_requested, placeholder="选择或拖入输出目录"
        )
        self.dataset_edit = self.dataset_field.line_edit
        self.image_dir_edit = self.image_dir_field.line_edit
        self.annotation_dir_edit = self.annotation_dir_field.line_edit
        self.output_root_edit = self.output_root_field.line_edit

        artifact_header = QHBoxLayout()
        artifact_title = QLabel("最近产物")
        artifact_title.setObjectName("inspectorSection")
        artifact_header.addWidget(artifact_title)
        artifact_header.addStretch(1)
        self.open_artifact_button = QPushButton("打开位置")
        self.open_artifact_button.setProperty("buttonRole", "ghost")
        self.open_artifact_button.setProperty("compact", True)
        self.open_artifact_button.setEnabled(False)
        self.open_artifact_button.clicked.connect(self._open_selected_artifact)
        artifact_header.addWidget(self.open_artifact_button)
        content_layout.addLayout(artifact_header)

        self.artifact_list = QListWidget()
        self.artifact_list.setObjectName("artifactList")
        self.artifact_list.setMinimumHeight(150)
        self.artifact_list.setToolTip("双击在文件管理器中打开产物所在位置")
        self.artifact_list.itemDoubleClicked.connect(self._open_artifact_item)
        self.artifact_list.currentItemChanged.connect(self._on_artifact_selection_changed)
        content_layout.addWidget(self.artifact_list)
        content_layout.addStretch(1)
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)

    @staticmethod
    def _field(layout: QVBoxLayout, title: str, *, placeholder: str = "") -> QLineEdit:
        label = QLabel(title)
        label.setObjectName("fieldLabel")
        layout.addWidget(label)
        edit = QLineEdit()
        edit.setPlaceholderText(placeholder)
        edit.setClearButtonEnabled(True)
        layout.addWidget(edit)
        return edit

    def _make_path_field(
        self,
        layout: QVBoxLayout,
        title: str,
        browse_signal: Signal,
        *,
        placeholder: str = "",
    ) -> PathField:
        field = PathField(title, placeholder=placeholder, browse_text="选择", show_open=True, directories_only=True)
        field.browse_button.setProperty("compact", True)
        field.open_button.setProperty("compact", True)
        _refresh_widget_style(field.browse_button)
        _refresh_widget_style(field.open_button)
        field.browse_requested.connect(browse_signal)
        field.open_requested.connect(lambda f=field: _open_local_path(f.text()))
        field.open_button.setToolTip(f"在文件管理器中打开{title}")
        layout.addWidget(field)
        return field

    def _sync_path_field(self, field: PathField, value: str) -> None:
        edit = field.line_edit
        blocked = edit.blockSignals(True)
        edit.setText(value)
        edit.blockSignals(blocked)
        cleaned = str(value or "").strip()
        if not cleaned:
            field.set_validation("", "尚未配置，可点击选择或直接拖入目录")
            field.open_button.setEnabled(False)
        elif Path(cleaned).is_dir():
            field.set_validation("success", cleaned)
            field.open_button.setEnabled(True)
        else:
            field.set_validation("error", f"目录不存在：{cleaned}")
            field.open_button.setEnabled(False)

    def apply_state(self, state: ProjectState) -> None:
        blocked = self.project_name_edit.blockSignals(True)
        self.project_name_edit.setText(state.project_name)
        self.project_name_edit.blockSignals(blocked)

        self._sync_path_field(self.dataset_field, state.dataset_root)
        self._sync_path_field(self.image_dir_field, state.image_dir)
        self._sync_path_field(self.annotation_dir_field, state.annotation_dir)
        self._sync_path_field(self.output_root_field, state.output_root)

        core_paths = (state.dataset_root, state.image_dir, state.annotation_dir)
        configured = sum(bool(value and Path(value).is_dir()) for value in core_paths)
        all_ready = configured == 3
        self.readiness_summary.setProperty("ready", all_ready)
        if all_ready:
            self.readiness_summary.setText("核心目录已就绪 (3/3) · 支持拖入目录快速更新")
        else:
            self.readiness_summary.setText(f"核心目录就绪度 {configured}/3 · 可点击选择或拖入文件夹")
        _refresh_widget_style(self.readiness_summary)

    def apply_artifacts(self, artifacts: tuple[ProjectArtifact, ...]) -> None:
        self.artifact_list.clear()
        self.open_artifact_button.setEnabled(False)
        if not artifacts:
            item = QListWidgetItem("还没有登记产物")
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsSelectable)
            self.artifact_list.addItem(item)
            return
        for artifact in artifacts:
            item = QListWidgetItem(f"{artifact.name}\n{artifact.kind.value} · {Path(artifact.path).name}")
            item.setToolTip(f"{artifact.path}\n双击打开所在目录")
            item.setData(Qt.ItemDataRole.UserRole, artifact.path)
            self.artifact_list.addItem(item)

    def _on_artifact_selection_changed(self, current: QListWidgetItem | None, _previous: QListWidgetItem | None) -> None:
        path = str(current.data(Qt.ItemDataRole.UserRole) or "") if current is not None else ""
        self.open_artifact_button.setEnabled(bool(path and Path(path).exists()))

    def _open_selected_artifact(self) -> None:
        self._open_artifact_item(self.artifact_list.currentItem())

    @staticmethod
    def _open_artifact_item(item: QListWidgetItem | None) -> None:
        if item is None:
            return
        path = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if path:
            _open_local_path(path)

    def apply_layout(self, presentation: LayoutPresentation) -> None:
        mode = "overlay" if presentation.inspector_overlay else "docked"
        self.setProperty("presentationMode", mode)
        if presentation.inspector_overlay:
            self.setMinimumWidth(268)
            self.setMaximumWidth(312)
        else:
            self.setMinimumWidth(296)
            self.setMaximumWidth(372)


class TaskStatusStrip(QFrame):
    """Persistent compact projection of the shared task ledger."""

    open_requested = Signal()
    cancel_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._current_task_id = ""
        self._dismissed_signature: tuple[str, str] | None = None
        self.setObjectName("taskStatusStrip")
        self.setAccessibleName("运行任务摘要")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 6, 14, 6)
        layout.setSpacing(10)

        self.status_badge = QLabel("")
        set_ui_role(self.status_badge, "statusBadge")
        layout.addWidget(self.status_badge)

        self.title = QLabel("任务")
        self.title.setObjectName("taskStatusTitle")
        layout.addWidget(self.title)

        self.summary = QLabel()
        self.summary.setObjectName("taskStatusSummary")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary, 1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("taskStripProgress")
        self.progress_bar.setTextVisible(False)
        self.progress_bar.hide()
        layout.addWidget(self.progress_bar)

        self.cancel_button = QPushButton("停止")
        self.cancel_button.setProperty("buttonRole", "danger")
        self.cancel_button.setProperty("compact", True)
        self.cancel_button.setAccessibleName("停止当前运行任务")
        self.cancel_button.clicked.connect(self._emit_cancel)
        self.cancel_button.hide()
        layout.addWidget(self.cancel_button)

        self.open_button = QPushButton("查看任务")
        self.open_button.setProperty("buttonRole", "ghost")
        self.open_button.setProperty("compact", True)
        self.open_button.setAccessibleName("打开任务中心")
        self.open_button.clicked.connect(self.open_requested)
        layout.addWidget(self.open_button)

        self.dismiss_button = QPushButton("×")
        self.dismiss_button.setProperty("buttonRole", "ghost")
        self.dismiss_button.setProperty("compact", True)
        self.dismiss_button.setFixedWidth(26)
        self.dismiss_button.setAccessibleName("收起任务状态条")
        self.dismiss_button.setToolTip("收起提示")
        self.dismiss_button.clicked.connect(self._dismiss)
        self.dismiss_button.hide()
        layout.addWidget(self.dismiss_button)
        self.hide()

    def _emit_cancel(self) -> None:
        if self._current_task_id:
            self.cancel_requested.emit(self._current_task_id)

    def _dismiss(self) -> None:
        self._dismissed_signature = (self._current_task_id, self.summary.text())
        self.hide()

    def apply_presentations(self, presentations: tuple[object, ...]) -> None:
        # ``TaskPresentation`` is the single status projection.  This shell
        # must not duplicate the ledger's status set or vocabulary.
        active = [item for item in presentations if bool(getattr(item, "active", False))]
        if not presentations:
            self._current_task_id = ""
            self._dismissed_signature = None
            self.hide()
            return

        latest = active[0] if active else presentations[0]
        task_id = str(getattr(latest, "task_id", ""))
        summary_text = str(getattr(latest, "summary", ""))
        status_text = str(getattr(latest, "status_text", ""))
        tone = str(getattr(latest, "tone", "neutral") or "neutral")
        progress = getattr(latest, "progress", None)
        cancellable = bool(getattr(latest, "cancellable", False))
        button_label = str(getattr(latest, "button_label", "") or "停止")

        self._current_task_id = task_id
        signature = (task_id, summary_text)
        if not active and self._dismissed_signature == signature:
            return
        if active:
            self._dismissed_signature = None

        count = len(active)
        self.title.setText(f"运行任务 {count}" if active else "最近任务")
        self.summary.setText(summary_text)
        self.setAccessibleDescription(summary_text)

        self.status_badge.setText(status_text)
        self.status_badge.setVisible(bool(status_text))
        set_tone(self.status_badge, tone)
        set_tone(self, tone)

        if active:
            if progress is None:
                self.progress_bar.setRange(0, 0)
            else:
                self.progress_bar.setRange(0, 100)
                self.progress_bar.setValue(int(progress))
            self.progress_bar.show()
        else:
            self.progress_bar.hide()

        self.cancel_button.setText(button_label)
        self.cancel_button.setVisible(bool(active and cancellable))
        self.dismiss_button.setVisible(not active)
        self.show()


@dataclass(frozen=True, slots=True)
class CommandEntry:
    kind: str
    target: str
    title: str
    group: str
    description: str = ""
    keywords: tuple[str, ...] = ()


class CommandPaletteDialog(QDialog):
    """Lightweight keyboard-first launcher for capabilities and workbench actions."""

    entry_selected = Signal(str, str)

    def __init__(
        self,
        catalog: CapabilityCatalog,
        *,
        extra_actions: tuple[CommandEntry, ...] = (),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.catalog = catalog
        self._extra_actions = extra_actions
        self._entries: list[CommandEntry] = []
        self.setObjectName("commandPalette")
        self.setWindowTitle("快速跳转")
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint, True)
        self.setWindowFlag(Qt.WindowType.Popup, True)
        self.setModal(False)
        self.setMinimumWidth(520)
        self.setMaximumWidth(620)
        self.resize(560, 420)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 12)
        layout.setSpacing(8)

        self.search_edit = QLineEdit()
        self.search_edit.setObjectName("commandPaletteInput")
        self.search_edit.setPlaceholderText("输入功能名称、分组或关键词（例如：压缩、NG、ROI、设置）…")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setAccessibleName("命令搜索")
        self.search_edit.textChanged.connect(self._refresh)
        self.search_edit.installEventFilter(self)
        layout.addWidget(self.search_edit)

        self.list = QListWidget()
        self.list.setObjectName("commandPaletteList")
        self.list.setAccessibleName("匹配结果")
        self.list.itemActivated.connect(self._accept_item)
        self.list.itemClicked.connect(self._accept_item)
        layout.addWidget(self.list, 1)

        hint = QLabel("↑ / ↓ 选择 · Enter 打开 · Esc 关闭")
        hint.setObjectName("commandPaletteHint")
        layout.addWidget(hint)

        self._refresh("")

    def open_palette(self) -> None:
        self.search_edit.clear()
        self._refresh("")
        parent = self.parentWidget()
        if parent is not None:
            top_left = parent.mapToGlobal(parent.rect().topLeft())
            x = top_left.x() + max(16, (parent.width() - self.width()) // 2)
            y = top_left.y() + max(48, min(96, parent.height() // 8))
            self.move(x, y)
        self.show()
        self.raise_()
        self.activateWindow()
        self.search_edit.setFocus()

    def _refresh(self, query: str) -> None:
        self.list.clear()
        self._entries.clear()

        for capability in self.catalog.search(query):
            self._entries.append(
                CommandEntry(
                    kind="capability",
                    target=capability.key,
                    title=capability.title,
                    group=STAGE_TITLES[capability.stage],
                    description=capability.description,
                    keywords=capability.keywords,
                )
            )

        needle = query.strip().casefold()
        for action in self._extra_actions:
            haystack = " ".join((action.title, action.group, action.description, *action.keywords)).casefold()
            if not needle or needle in haystack:
                self._entries.append(action)

        if not self._entries:
            empty = QListWidgetItem("没有匹配的功能或操作")
            empty.setFlags(empty.flags() & ~Qt.ItemFlag.ItemIsSelectable)
            self.list.addItem(empty)
            return

        for index, entry in enumerate(self._entries):
            text = f"[{entry.group}]  {entry.title}"
            if entry.description:
                text += f"\n{entry.description}"
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, index)
            self.list.addItem(item)
        self.list.setCurrentRow(0)

    def _accept_item(self, item: QListWidgetItem | None) -> None:
        if item is None:
            return
        index = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(index, int) or not 0 <= index < len(self._entries):
            return
        entry = self._entries[index]
        self.accept()
        self.entry_selected.emit(entry.kind, entry.target)

    def eventFilter(self, watched, event) -> bool:
        if watched is self.search_edit and event.type() == QEvent.Type.KeyPress and isinstance(event, QKeyEvent):
            key = event.key()
            if key in (Qt.Key.Key_Down, Qt.Key.Key_Up):
                count = self.list.count()
                if count and self._entries:
                    delta = 1 if key == Qt.Key.Key_Down else -1
                    row = (self.list.currentRow() + delta) % count
                    self.list.setCurrentRow(row)
                return True
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self._accept_item(self.list.currentItem())
                return True
            if key == Qt.Key.Key_Escape:
                self.reject()
                return True
        return super().eventFilter(watched, event)
