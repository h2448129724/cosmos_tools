from __future__ import annotations

from pathlib import Path
from typing import Callable

from PySide6.QtCore import QSignalBlocker, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QMouseEvent
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .capabilities import CapabilityRuntime
from .project_context import ProjectState
from .project_session import ArtifactKind, ProjectArtifact
from .ui.primitives import EmptyState, set_tone, set_ui_role


class ProjectOverviewPage(QWidget):
    def __init__(self, runtime: CapabilityRuntime, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.runtime = runtime
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        # Scroll on short windows instead of squeezing the cards' buttons.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        scroll.setWidget(content)
        outer.addWidget(scroll)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        hero = QFrame()
        hero.setObjectName("overviewHero")
        hero_layout = QHBoxLayout(hero)
        hero_layout.setContentsMargins(22, 20, 22, 20)
        hero_text = QVBoxLayout()
        title = QLabel("从原图到标注数据集，沿一条项目路径工作")
        title.setObjectName("overviewHeroTitle")
        intro = QLabel("选择一个项目目标，工作台会带入当前项目的图片、标注和输出目录。")
        intro.setObjectName("overviewHeroText")
        intro.setWordWrap(True)
        hero_text.addWidget(title)
        hero_text.addWidget(intro)
        hero_layout.addLayout(hero_text, 1)
        self.readiness = QPushButton()
        self.readiness.setObjectName("readinessBadge")
        self.readiness.setProperty("buttonRole", "secondary")
        self.readiness.setProperty("compact", True)
        self.readiness.setCursor(Qt.CursorShape.PointingHandCursor)
        self.readiness.setToolTip("打开项目设置")
        self.readiness.clicked.connect(self._toggle_inspector)
        hero_layout.addWidget(self.readiness)
        layout.addWidget(hero)

        section = QLabel("项目流程")
        section.setObjectName("sectionTitle")
        layout.addWidget(section)
        cards = QGridLayout()
        cards.setSpacing(12)
        stages = (
            ("01", "CAB-F 标注流程", "筛选、点边标注、校验与数据集导出", "cabf.workflow"),
            ("02", "图片处理", "浏览、压缩、裁剪和数据整理", "image"),
            ("03", "现场 NG 数据", "从数据库或 Excel 筛选并提取 NG 原图", "data.ng_extract"),
            ("04", "查看产物", "集中查看处理任务和导出记录", "project.artifacts"),
        )
        for index, (number, title_text, description, key) in enumerate(stages):
            card = _ActivityCard(number, title_text, description, lambda target=key: runtime.open_capability(target))
            cards.addWidget(card, index // 2, index % 2)
        layout.addLayout(cards)

        self.summary = QLabel()
        self.summary.setObjectName("overviewSummary")
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.summary)
        layout.addStretch(1)

    def _toggle_inspector(self) -> None:
        try:
            window = getattr(self.runtime, "window", None)
        except RuntimeError:
            return
        toggle = getattr(window, "_toggle_inspector", None)
        if callable(toggle):
            toggle()

    def apply_project_context(self, state: ProjectState) -> None:
        ready = sum(
            bool(value and Path(value).is_dir())
            for value in (state.dataset_root, state.image_dir, state.annotation_dir)
        )
        self.readiness.setText(f"项目就绪度 {ready}/3")
        self.summary.setText(
            f"数据集  {state.dataset_root or '尚未选择'}\n"
            f"图片目录  {state.image_dir or '尚未选择'}\n"
            f"标注集  {state.annotation_dir or '尚未选择'}"
        )


class _ActivityCard(QFrame):
    def __init__(
        self, number: str, title: str, description: str, open_action: Callable[[], None], parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._open_action = open_action
        self.setObjectName("activityCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(8)
        number_label = QLabel(number)
        number_label.setObjectName("activityCardNumber")
        layout.addWidget(number_label)
        title_label = QLabel(title)
        title_label.setObjectName("activityCardTitle")
        layout.addWidget(title_label)
        description_label = QLabel(description)
        description_label.setObjectName("activityCardDescription")
        description_label.setWordWrap(True)
        layout.addWidget(description_label)
        for label in (number_label, title_label, description_label):
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        layout.addStretch(1)
        button = QPushButton("进入 →")
        button.setProperty("buttonRole", "secondary")
        button.setProperty("compact", True)
        button.setAccessibleName(f"进入{title}")
        button.clicked.connect(lambda: self._open_action())
        layout.addWidget(button, alignment=Qt.AlignmentFlag.AlignRight)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            event.accept()
            self._open_action()
            return
        super().mouseReleaseEvent(event)


class ArtifactsActivity(QWidget):
    def __init__(self, runtime: CapabilityRuntime, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.runtime = runtime
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        toolbar = QHBoxLayout()
        toolbar.addStretch(1)
        self.open_button = QPushButton("打开位置")
        self.copy_button = QPushButton("复制路径")
        for button in (self.open_button, self.copy_button):
            button.setProperty("compact", True)
            toolbar.addWidget(button)
        layout.addLayout(toolbar)
        self.state_stack = QStackedWidget()
        self.state_stack.setObjectName("activityStateStack")
        self.empty_state = _EmptyState(
            "暂无项目产物",
            "完成数据处理或数据集导出后，输出目录会集中显示在这里。",
            "进入标注流程",
            lambda: runtime.open_capability("cabf.workflow"),
        )
        self.list = QListWidget()
        self.list.setObjectName("artifactsActivityList")
        self.list.itemDoubleClicked.connect(self._open_artifact)
        self.list.itemSelectionChanged.connect(self._update_actions)
        self.open_button.clicked.connect(lambda: self._open_artifact(self._selected_artifact()))
        self.copy_button.clicked.connect(self._copy_path)
        self.state_stack.addWidget(self.empty_state)
        self.state_stack.addWidget(self.list)
        layout.addWidget(self.state_stack, 1)
        self._update_actions()
        runtime.project_session.changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        self.list.clear()
        artifacts: tuple[ProjectArtifact, ...] = self.runtime.project_session.recent(100)
        if not artifacts:
            self.state_stack.setCurrentWidget(self.empty_state)
            return
        self.state_stack.setCurrentWidget(self.list)
        labels = {
            ArtifactKind.DATASET: "数据集",
            ArtifactKind.ANNOTATIONS: "标注集",
            ArtifactKind.MODEL: "模型",
            ArtifactKind.RUN_OUTPUT: "运行产物",
            ArtifactKind.EXPORT: "导出",
        }
        for artifact in artifacts:
            item = QListWidgetItem(
                f"{artifact.name}\n{labels[artifact.kind]} · {artifact.created_at}\n{artifact.path}"
            )
            item.setData(Qt.ItemDataRole.UserRole, artifact.path)
            item.setToolTip(artifact.path)
            self.list.addItem(item)

    def _selected_artifact(self) -> QListWidgetItem | None:
        selected = self.list.selectedItems()
        return selected[0] if selected else None

    def _update_actions(self) -> None:
        current = self._selected_artifact()
        path_text = str(current.data(Qt.ItemDataRole.UserRole) or "") if current is not None else ""
        self.copy_button.setEnabled(bool(path_text))
        self.open_button.setEnabled(bool(path_text and Path(path_text).exists()))

    def _open_artifact(self, item: QListWidgetItem | None) -> None:
        if item is None:
            return
        path_text = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if not path_text:
            return
        path = Path(path_text)
        if not path.exists():
            self._update_actions()
            return
        location = path.parent if path.is_file() else path
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(location)))

    def _copy_path(self) -> None:
        current = self._selected_artifact()
        if current is not None:
            QApplication.clipboard().setText(current.data(Qt.ItemDataRole.UserRole))


class TaskCenterActivity(QWidget):
    def __init__(self, runtime: CapabilityRuntime, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.runtime = runtime
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.state_stack = QStackedWidget()
        self.state_stack.setObjectName("activityStateStack")
        self.empty_state = _EmptyState(
            "暂无运行任务",
            "启动压缩、NG 提取或导出等任务后，可以在这里查看进度、日志和最终状态。",
            "打开项目概览",
            lambda: runtime.open_capability("overview"),
        )
        self.content = QWidget()
        self.content.setObjectName("taskContent")
        content_layout = QHBoxLayout(self.content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(12)
        self.list = QListWidget()
        self.list.setMinimumWidth(220)
        self.list.currentItemChanged.connect(self._show_log)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        set_ui_role(self.log, "logViewer")
        self.log.setAccessibleName("任务日志")
        log_area = QWidget()
        log_layout = QVBoxLayout(log_area)
        log_layout.setContentsMargins(0, 0, 0, 0)
        log_header = QHBoxLayout()
        self.task_summary = QLabel("选择任务查看日志")
        self.task_summary.setObjectName("cabfMuted")
        self.task_summary.setTextFormat(Qt.TextFormat.PlainText)
        self.task_summary.setWordWrap(True)
        log_header.addWidget(self.task_summary, 1)
        self.status_badge = QLabel()
        set_ui_role(self.status_badge, "statusBadge")
        log_header.addWidget(self.status_badge)
        log_layout.addLayout(log_header)

        self.progress_bar = QProgressBar()
        self.progress_bar.setProperty("compact", True)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setAccessibleName("任务进度")
        log_layout.addWidget(self.progress_bar)

        log_toolbar = QHBoxLayout()
        log_toolbar.addStretch(1)
        self.copy_button = QPushButton("复制日志")
        self.copy_button.clicked.connect(self._copy_logs)
        self.open_button = QPushButton("打开输出")
        self.open_button.clicked.connect(self._open_output)
        self.stop_button = QPushButton("停止任务")
        self.stop_button.setProperty("buttonRole", "secondary")
        self.stop_button.clicked.connect(self._cancel_selected)
        for button in (self.copy_button, self.open_button, self.stop_button):
            button.setProperty("compact", True)
            log_toolbar.addWidget(button)
        log_layout.addLayout(log_toolbar)
        log_layout.addWidget(self.log, 1)
        content_layout.addWidget(self.list, 1)
        content_layout.addWidget(log_area, 3)
        self.state_stack.addWidget(self.empty_state)
        self.state_stack.addWidget(self.content)
        layout.addWidget(self.state_stack)
        runtime.task_center.changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        current = self.list.currentItem()
        selected = current.data(Qt.ItemDataRole.UserRole) if current is not None else None
        tasks = self.runtime.task_center.tasks
        with QSignalBlocker(self.list):
            self.list.clear()
            for task in tasks:
                presentation = self.runtime.task_center.presentation(task.task_id)
                detail = presentation.summary if presentation is not None else task.title
                item = QListWidgetItem(detail)
                item.setData(Qt.ItemDataRole.UserRole, task.task_id)
                self.list.addItem(item)
                if task.task_id == selected:
                    self.list.setCurrentItem(item)
            if tasks and self.list.currentRow() < 0:
                self.list.setCurrentRow(0)
        self.state_stack.setCurrentWidget(self.content if tasks else self.empty_state)
        self._show_log(self.list.currentItem(), None)

    def _show_log(self, current: QListWidgetItem | None, previous: QListWidgetItem | None) -> None:
        task_id = current.data(Qt.ItemDataRole.UserRole) if current is not None else None
        task = self.runtime.task_center.get(task_id) if task_id is not None else None
        presentation = self.runtime.task_center.presentation(task_id) if task is not None else None
        self.task_summary.setText(task.title if task is not None else "选择任务查看日志")
        self.status_badge.setVisible(presentation is not None)
        if presentation is not None:
            self.status_badge.setText(presentation.status_text)
            if self.status_badge.property("tone") != presentation.tone:
                set_tone(self.status_badge, presentation.tone)
        self.progress_bar.setVisible(bool(presentation and presentation.active))
        if presentation and presentation.active:
            progress = presentation.progress
            self.progress_bar.setRange(0, 0 if progress is None else 100)
            self.progress_bar.setToolTip(presentation.progress_text)
            if progress is not None:
                self.progress_bar.setValue(progress)

        self.stop_button.setEnabled(bool(presentation and presentation.cancellable))
        self.stop_button.setText(
            presentation.button_label if presentation and presentation.button_label else "停止任务"
        )
        self.open_button.setEnabled(bool(task and task.output_path and Path(task.output_path).exists()))
        logs = "\n".join(task.logs) if task is not None else ""
        self.copy_button.setEnabled(bool(logs))
        previous_logs = self.log.toPlainText()
        # Keep the text selection and scroll position during progress and log updates.
        if previous is None and previous_logs and logs.startswith(previous_logs + "\n"):
            self.log.appendPlainText(logs[len(previous_logs) + 1:])
        elif previous is not None or logs != previous_logs:
            self.log.setPlainText(logs)

    def _copy_logs(self) -> None:
        QApplication.clipboard().setText(self.log.toPlainText())

    def _open_output(self) -> None:
        current = self.list.currentItem()
        if current is not None:
            task = self.runtime.task_center.get(current.data(Qt.ItemDataRole.UserRole))
            if task is not None and task.output_path and Path(task.output_path).exists():
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(task.output_path).absolute())))

    def _cancel_selected(self) -> None:
        current = self.list.currentItem()
        if current is not None:
            self.runtime.task_center.cancel(str(current.data(Qt.ItemDataRole.UserRole)))


class _EmptyState(EmptyState):
    """Compatibility name for the shared actionable empty state."""

    def __init__(self, title: str, description: str, action_text: str, action, parent=None) -> None:
        super().__init__(title, description, action_text, parent)
        self.action_requested.connect(action)
