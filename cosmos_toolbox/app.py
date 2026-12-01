from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence
from weakref import ref

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QKeyEvent, QKeySequence, QResizeEvent, QShortcut
from PySide6.QtWidgets import QApplication, QFileDialog, QHBoxLayout, QLabel, QMainWindow, QVBoxLayout, QWidget

from .capabilities import Capability, CapabilityCatalog, STAGE_TITLES
from .default_capabilities import build_capability_catalog
from .page_router import PageRouter
from .paths import TOOLBOX_ROOT, ensure_import_paths
from .project_context import ProjectContext, ProjectState
from .project_session import ArtifactKind, ProjectSession
from .shell_widgets import (
    ActivityHost,
    CommandEntry,
    CommandPaletteDialog,
    NavigationRail,
    ProjectHeader,
    ProjectInspector,
    TaskStatusStrip,
)
from .task_center import TaskCenter
from .task_ledger import TaskStatus
from .ui.theme import build_toolbox_stylesheet
from .workbench_state import (
    WorkbenchEvent,
    WorkbenchEventKind,
    WorkbenchIntentKind,
    WorkbenchState,
    transition_workbench,
)
from .workspaces import WorkspaceAdapter, default_workspace_adapters, request_shutdown


class _ToolboxRuntime:
    def __init__(self, window: "ToolboxWindow") -> None:
        self._window_ref = ref(window)

    @property
    def window(self) -> "ToolboxWindow":
        window = self._window_ref()
        if window is None:
            raise RuntimeError("Toolbox window is no longer available")
        return window

    @property
    def project_context(self) -> ProjectContext:
        return self.window.context

    @property
    def project_session(self) -> ProjectSession:
        return self.window.project_session

    @property
    def page_router(self) -> PageRouter:
        return self.window.page_router

    @property
    def task_center(self) -> TaskCenter:
        return self.window.task_center

    def open_capability(self, key: str) -> None:
        self.window.navigate(key)

    def workspace(self, key: str) -> QWidget | None:
        return self.window._workspace_widgets.get(key)


class ToolboxWindow(QMainWindow):
    def __init__(
        self,
        context: ProjectContext | None = None,
        workspace_adapters: Sequence[WorkspaceAdapter] | None = None,
        initial_workspace: str = "overview",
        capability_catalog: CapabilityCatalog | None = None,
    ) -> None:
        super().__init__()
        using_default_workspaces = workspace_adapters is None
        self.context = context or ProjectContext(parent=self)
        self.workspace_adapters = tuple(workspace_adapters or default_workspace_adapters())
        self._adapters_by_key = {adapter.key: adapter for adapter in self.workspace_adapters}
        self.catalog = capability_catalog or build_capability_catalog(
            self.workspace_adapters,
            include_project_capabilities=using_default_workspaces,
        )
        session_path = self.context.state_path.with_name("project_session.json")
        self.project_session = ProjectSession(session_path, self)
        self.task_center = TaskCenter(self)
        self._runtime = _ToolboxRuntime(self)
        self._workspace_widgets: dict[str, QWidget] = {}
        self._native_widgets: dict[str, QWidget] = {}
        self._stack_widgets: dict[str, QWidget] = {}
        self._last_capability_for_workspace: dict[str, str] = {}
        self._current_capability_key = ""
        self._pending_return_capability_key: str | None = None
        self._workbench_state = WorkbenchState(viewport_width=1540)

        self.setObjectName("toolboxShell")
        self.setWindowTitle("Cosmos 个人工具箱")
        self.resize(1540, 920)
        self.setMinimumSize(960, 640)
        self.setStyleSheet(_toolbox_stylesheet())
        self.setCentralWidget(self._build_ui())
        self._install_shortcuts()

        self.context.changed.connect(self._on_context_changed)
        self.project_session.changed.connect(self._on_session_changed)
        self.task_center.changed.connect(self._on_tasks_changed)
        self.task_center.task_finished.connect(self._on_task_finished)
        self._on_context_changed(self.context.state)
        self._on_session_changed()

        initial = initial_workspace if self.catalog.find(initial_workspace) else "overview"
        self.navigate(initial)

    def _build_ui(self) -> QWidget:
        root = QWidget()
        root.setObjectName("shellRoot")
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        self.project_header = ProjectHeader()
        self.project_header.settings_requested.connect(self._toggle_inspector)
        self.project_header.quick_jump_requested.connect(self.open_command_palette)
        self.project_header.dataset_requested.connect(self._open_inspector_dataset)
        root_layout.addWidget(self.project_header)

        body = QWidget()
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(0)
        self.navigation = NavigationRail(self.catalog)
        self._nav_rows = {
            str(self.navigation.tabData(index)): index
            for index in range(self.navigation.count())
        }
        self.navigation.currentChanged.connect(self._on_navigation_changed)
        self.navigation.collapse_requested.connect(self._toggle_navigation)
        body_layout.addWidget(self.navigation)

        work_area = QWidget()
        work_layout = QVBoxLayout(work_area)
        work_layout.setContentsMargins(0, 0, 0, 0)
        work_layout.setSpacing(0)
        content = QWidget()
        content_layout = QHBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(0)

        self.activity_host = ActivityHost()
        self.stack = self.activity_host.stack
        content_layout.addWidget(self.activity_host, 1)

        self.inspector = ProjectInspector()
        self.inspector.close_requested.connect(self._close_inspector)
        self.inspector.dataset_requested.connect(self._choose_dataset)
        self.inspector.image_dir_requested.connect(lambda: self._choose_directory("image_dir"))
        self.inspector.annotation_dir_requested.connect(lambda: self._choose_directory("annotation_dir"))
        self.inspector.output_root_requested.connect(lambda: self._choose_directory("output_root"))
        self.inspector.hide()
        content_layout.addWidget(self.inspector)
        work_layout.addWidget(content, 1)

        self.task_status_strip = TaskStatusStrip()
        self.task_status_strip.open_requested.connect(lambda: self.navigate("project.tasks"))
        self.task_status_strip.cancel_requested.connect(self.task_center.cancel)
        self.task_drawer = self.task_status_strip
        work_layout.addWidget(self.task_status_strip)
        body_layout.addWidget(work_area, 1)
        root_layout.addWidget(body, 1)

        self.page_router = PageRouter(self.stack, self._return_to_workspace, self)
        self.page_router.depth_changed.connect(self._on_route_depth_changed)

        # Compatibility attributes remain available while legacy workspaces migrate.
        self.project_name_edit = self.inspector.project_name_edit
        self.dataset_edit = self.inspector.dataset_edit
        self.image_dir_edit = self.inspector.image_dir_edit
        self.annotation_dir_edit = self.inspector.annotation_dir_edit
        self.output_root_edit = self.inspector.output_root_edit
        self.project_name_edit.editingFinished.connect(
            lambda: self.context.update(project_name=self.project_name_edit.text())
        )
        self.dataset_edit.editingFinished.connect(self._apply_dataset_text)
        self.image_dir_edit.editingFinished.connect(
            lambda: self.context.update(image_dir=self.image_dir_edit.text())
        )
        self.annotation_dir_edit.editingFinished.connect(
            lambda: self.context.update(annotation_dir=self.annotation_dir_edit.text())
        )
        self.output_root_edit.editingFinished.connect(
            lambda: self.context.update(output_root=self.output_root_edit.text())
        )
        self.context_status = QLabel()
        self.context_status.hide()

        self.overview = self._ensure_capability_widget(self.catalog.get("overview"))
        self.command_palette = CommandPaletteDialog(
            self.catalog,
            extra_actions=(
                CommandEntry(
                    kind="action",
                    target="toggle_inspector",
                    title="打开 / 关闭项目设置",
                    group="工作台",
                    description="查看或修改数据集、图片、标注和产物目录 (Ctrl+,)",
                    keywords=("设置", "路径", "数据集", "项目上下文", "inspector"),
                ),
                CommandEntry(
                    kind="action",
                    target="toggle_navigation",
                    title="折叠 / 展开左侧导航栏",
                    group="工作台",
                    description="在大屏下切换紧凑侧栏以获得更大画布空间 (Ctrl+B)",
                    keywords=("导航", "侧栏", "折叠", "展开", "sidebar"),
                ),
                CommandEntry(
                    kind="action",
                    target="choose_dataset",
                    title="选择数据集根目录…",
                    group="工作台",
                    description="选择项目数据集目录并自动识别常见子目录",
                    keywords=("数据集", "目录", "dataset", "folder"),
                ),
            ),
            parent=self,
        )
        self.command_palette.entry_selected.connect(self._on_command_selected)
        self._apply_layout(self._workbench_state.layout)
        return root

    def _install_shortcuts(self) -> None:
        self._global_shortcuts: list[QShortcut] = []
        bindings = (
            ("Ctrl+K", self.open_command_palette),
            ("Ctrl+B", self._toggle_navigation),
            ("Ctrl+,", self._toggle_inspector),
        )
        for sequence, handler in bindings:
            shortcut = QShortcut(QKeySequence(sequence), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(handler)
            self._global_shortcuts.append(shortcut)

    def open_command_palette(self) -> None:
        self.command_palette.open_palette()

    def _on_command_selected(self, kind: str, target: str) -> None:
        if kind == "capability":
            self.navigate(target)
            return
        if target == "toggle_inspector":
            self._toggle_inspector()
        elif target == "toggle_navigation":
            self._toggle_navigation()
        elif target == "choose_dataset":
            self._choose_dataset()

    def _open_inspector_dataset(self) -> None:
        if not self._workbench_state.inspector_open:
            self._toggle_inspector()
        self.inspector.dataset_edit.setFocus()
        self.inspector.dataset_edit.selectAll()

    def _toggle_navigation(self) -> None:
        self._dispatch_workbench(WorkbenchEvent(WorkbenchEventKind.NAVIGATION_TOGGLED))

    def navigate(self, key: str) -> None:
        capability = self.catalog.find(key)
        if capability is None:
            return
        self._capture_navigation_origin()
        self._dispatch_workbench(WorkbenchEvent(WorkbenchEventKind.NAVIGATE, key))

    def _on_navigation_changed(self, row: int) -> None:
        key = self.navigation.tabData(row)
        capability = self.catalog.find(str(key)) if key else None
        if capability is None:
            return
        self.navigate(capability.key)

    def _show_capability(self, capability: Capability, *, activate: bool = True) -> None:
        return_capability_key = self._pending_return_capability_key
        self._pending_return_capability_key = None
        widget = self._ensure_capability_widget(capability)
        self.stack.setCurrentWidget(widget)
        self._current_capability_key = capability.key
        if capability.workspace_key:
            self._last_capability_for_workspace[capability.workspace_key] = capability.key
        stage_title = STAGE_TITLES[capability.stage]
        self.project_header.set_activity(stage_title, capability.title)
        self.activity_host.set_activity(capability.title, capability.description)
        self._dispatch_workbench(
            WorkbenchEvent(WorkbenchEventKind.ACTIVITY_MOUNTED, bool(widget.property("ownsPageHeader")))
        )
        if activate and capability.activate is not None:
            with self.page_router.returning_to(return_capability_key):
                capability.activate(widget, self._runtime)

    def _capture_navigation_origin(self) -> None:
        if self._pending_return_capability_key is not None:
            return
        self._pending_return_capability_key = (
            self.page_router.current_return_target or self._current_capability_key or None
        )

    def _ensure_capability_widget(self, capability: Capability) -> QWidget:
        cache_key = capability.cache_key
        if cache_key in self._stack_widgets:
            return self._stack_widgets[cache_key]
        if capability.page_factory is not None:
            widget = capability.page_factory(self._runtime, self.stack)
            self._native_widgets[capability.key] = widget
        else:
            adapter = self._adapters_by_key.get(str(capability.workspace_key))
            if adapter is None:
                raise KeyError(f"No workspace adapter for capability: {capability.key}")
            widget = adapter.create(self.stack, self.context, self.page_router)
            self._workspace_widgets[adapter.key] = widget
        self.stack.addWidget(widget)
        self._stack_widgets[cache_key] = widget
        return widget

    def _return_to_workspace(self, key: str) -> None:
        capability_key = self._last_capability_for_workspace.get(key, key)
        capability = self.catalog.find(capability_key) or self.catalog.find(key) or self.catalog.get("overview")
        row = self._nav_rows.get(capability.key, -1)
        if row >= 0:
            blocked = self.navigation.blockSignals(True)
            self.navigation.setCurrentIndex(row)
            self.navigation.blockSignals(blocked)
        transition = transition_workbench(
            self._workbench_state,
            WorkbenchEvent(WorkbenchEventKind.NAVIGATE, capability.key),
        )
        self._workbench_state = transition.state
        self._show_capability(capability, activate=False)

    def _show_workspace(self, key: str) -> None:
        """Compatibility entry used by older tests and callers."""
        capability = self.catalog.find(key)
        if capability is not None:
            self._show_capability(capability)

    def _toggle_inspector(self) -> None:
        self._dispatch_workbench(WorkbenchEvent(WorkbenchEventKind.INSPECTOR_TOGGLED))

    def _close_inspector(self) -> None:
        self._dispatch_workbench(WorkbenchEvent(WorkbenchEventKind.INSPECTOR_CLOSED))

    def _on_route_depth_changed(self, depth: int) -> None:
        self._dispatch_workbench(WorkbenchEvent(WorkbenchEventKind.ROUTE_DEPTH_CHANGED, depth))

    def _on_tasks_changed(self) -> None:
        self._dispatch_workbench(
            WorkbenchEvent(WorkbenchEventKind.TASKS_CHANGED, self.task_center.active_count)
        )

    def _dispatch_workbench(self, event: WorkbenchEvent) -> None:
        transition = transition_workbench(self._workbench_state, event)
        self._workbench_state = transition.state
        for intent in transition.intents:
            if intent.kind is WorkbenchIntentKind.RESET_ROUTES:
                self.page_router.reset()
            elif intent.kind is WorkbenchIntentKind.SELECT_NAVIGATION:
                row = self._nav_rows.get(str(intent.value), -1)
                if row >= 0 and self.navigation.currentIndex() != row:
                    blocked = self.navigation.blockSignals(True)
                    self.navigation.setCurrentIndex(row)
                    self.navigation.blockSignals(blocked)
            elif intent.kind is WorkbenchIntentKind.PRESENT_ACTIVITY:
                capability = self.catalog.find(str(intent.value))
                if capability is not None:
                    self._show_capability(capability)
            elif intent.kind is WorkbenchIntentKind.UPDATE_ACTIVITY_HEADER:
                self.activity_host.header.setVisible(bool(intent.value))
            elif intent.kind is WorkbenchIntentKind.UPDATE_INSPECTOR:
                opened = bool(intent.value)
                self.inspector.setVisible(opened)
                self.project_header.set_inspector_open(opened)
            elif intent.kind is WorkbenchIntentKind.UPDATE_LAYOUT:
                self._apply_layout(intent.value)
            elif intent.kind is WorkbenchIntentKind.UPDATE_TASK_SUMMARY:
                self.task_status_strip.apply_presentations(self.task_center.presentations)

    def _apply_layout(self, presentation) -> None:
        self.navigation.set_collapse_enabled(self._workbench_state.viewport_width >= 1180)
        self.navigation.set_compact(presentation.navigation_compact)
        self.activity_host.apply_layout(presentation)
        self.inspector.apply_layout(presentation)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            if self._workbench_state.inspector_open:
                self._close_inspector()
                event.accept()
                return
            if self.page_router.depth > 0:
                self.page_router.close_current()
                event.accept()
                return
        super().keyPressEvent(event)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if hasattr(self, "_workbench_state") and hasattr(self, "navigation"):
            self._dispatch_workbench(
                WorkbenchEvent(WorkbenchEventKind.VIEWPORT_RESIZED, event.size().width())
            )

    def show_status(self, message: str) -> None:
        self.statusBar().showMessage(message, 5000)

    def _choose_dataset(self) -> None:
        start = self.context.state.dataset_root or str(TOOLBOX_ROOT)
        path = QFileDialog.getExistingDirectory(self, "选择项目数据集根目录", start)
        if path:
            self.context.set_dataset_root(path)

    def _apply_dataset_text(self) -> None:
        value = self.dataset_edit.text().strip()
        if value:
            self.context.set_dataset_root(value)
        elif self.context.state.dataset_root:
            self.context.update(dataset_root="")

    def _choose_directory(self, field: str) -> None:
        start = getattr(self.context.state, field) or self.context.state.dataset_root or str(TOOLBOX_ROOT)
        path = QFileDialog.getExistingDirectory(self, "选择目录", start)
        if path:
            self.context.update(**{field: path})

    def _on_context_changed(self, state: ProjectState) -> None:
        self.project_header.apply_state(state)
        self.inspector.apply_state(state)
        apply_overview = getattr(self.overview, "apply_project_context", None)
        if callable(apply_overview):
            apply_overview(state)
        for key, workspace in self._workspace_widgets.items():
            adapter = self._adapters_by_key.get(key)
            if adapter is not None:
                adapter.apply_context(workspace, state)
        for widget in self._native_widgets.values():
            apply = getattr(widget, "apply_project_context", None)
            if callable(apply) and widget is not self.overview:
                apply(state)
        self.context_status.setText(
            f"当前项目：{state.project_name or '未命名'} | 数据集：{state.dataset_root or '未选择'}"
        )

    def _on_session_changed(self) -> None:
        self.inspector.apply_artifacts(self.project_session.recent())

    def _on_task_finished(self, task) -> None:
        if getattr(task, "status", None) not in {TaskStatus.SUCCESS, TaskStatus.BUSINESS_NG}:
            return
        if not task.output_path or not Path(task.output_path).exists():
            return
        if any(item.source_task_id == task.task_id for item in self.project_session.artifacts):
            return
        self.project_session.register_artifact(
            kind=ArtifactKind.RUN_OUTPUT,
            name=task.title,
            path=task.output_path,
            source_capability=task.capability_key,
            source_task_id=task.task_id,
        )

    def closeEvent(self, event) -> None:
        self.page_router.reset()
        widgets = (*self._native_widgets.values(), *self._workspace_widgets.values())
        seen: set[int] = set()
        for widget in widgets:
            identity = id(widget)
            if identity in seen:
                continue
            seen.add(identity)
            request_shutdown(widget)
        super().closeEvent(event)


def _toolbox_stylesheet() -> str:
    return build_toolbox_stylesheet()


def main(workspace: str = "hub") -> int:
    ensure_import_paths()
    app = QApplication.instance()
    owns_app = app is None
    if app is None:
        app = QApplication(sys.argv)
    font = QFont(app.font())
    if font.pointSize() <= 0:
        font.setPointSize(10)
    app.setFont(font)
    app.setStyle("Fusion")

    initial_workspace = "overview" if workspace == "hub" else workspace
    window = ToolboxWindow(initial_workspace=initial_workspace)
    window.show()
    if owns_app:
        return int(app.exec())
    return 0
