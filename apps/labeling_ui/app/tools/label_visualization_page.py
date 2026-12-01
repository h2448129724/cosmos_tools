"""Generic annotation label visualization page."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

import cv2
from cabf import IMAGE_SUFFIXES
from img_tools.core.image_cache import ImagePrefetcher, neighbours
from img_tools.ui.qt_image import bind_cache_to_widget
from img_tools.core.image_io import read_image

from ..annotation.adapters.cabf import CabfAnnotationAdapter
from ..annotation.canvas import AnnotationCanvas
from ..annotation.layer_panel import LayerVisibilityPanel
from .base import BaseToolPage, set_primary
from cosmos_toolbox.ui import ActionBar, PageHeader, PathField, SectionSurface, StatusBanner


@dataclass(frozen=True)
class VisualizationItem:
    image_path: Path
    label_path: Path | None


def collect_visualization_items(image_dir: Path, label_dir: Path | None = None) -> list[VisualizationItem]:
    label_root = label_dir or image_dir
    items: list[VisualizationItem] = []
    for path in sorted(image_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label_path = label_root / f"{path.stem}.json"
        items.append(VisualizationItem(image_path=path, label_path=label_path if label_path.exists() else None))
    return items


class LabelVisualizationPage(BaseToolPage):
    tool_key = "label_visualization"
    tool_title = "标注可视化"
    tool_nav_title = "标注可视化"
    tool_icon = "V"
    tool_summary = "加载图片与同名标注文件，按点、线、ROI、多边形图层查看标签。"
    tool_tags = ("标签", "可视化", "图层")

    def __init__(self, main_window, parent=None):
        super().__init__(main_window, parent)
        self.items: list[VisualizationItem] = []
        self.current_index = -1
        self.adapter = CabfAnnotationAdapter()
        self._images = bind_cache_to_widget(self, ImagePrefetcher(lambda path: read_image(path, cv2.IMREAD_COLOR)))
        self._build_ui()

    def _build_ui(self) -> None:
        self.setProperty("ownsPageHeader", True)
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        root.addWidget(PageHeader("标注可视化", "选择图片目录和标签目录，按图层查看点、线、ROI 和多边形。", "通用工具"))

        splitter = QSplitter(Qt.Horizontal)
        root.addWidget(splitter, 1)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(10)

        form_card = SectionSurface("数据源", "支持图片目录与同名 CAB-F 标签目录。")
        form_layout = form_card.body_layout
        self._image_path_field = PathField("图片目录", browse_text="浏览")
        self._label_path_field = PathField("标签目录", browse_text="浏览")
        self.edit_image_dir = self._image_path_field.line_edit
        self.edit_label_dir = self._label_path_field.line_edit
        self.btn_choose_image = self._image_path_field.browse_button
        self.btn_choose_label = self._label_path_field.browse_button
        form_layout.addWidget(self._image_path_field)
        form_layout.addWidget(self._label_path_field)

        format_row = QHBoxLayout()
        format_label = QLabel("标注格式")
        format_label.setMinimumWidth(72)
        self.combo_format = QComboBox()
        self.combo_format.setAccessibleName("标注格式")
        self.combo_format.setToolTip("选择标注格式；当前支持 CAB-F")
        self.combo_format.addItem("自动识别 / CAB-F", "cabf")
        format_row.addWidget(format_label)
        format_row.addWidget(self.combo_format, 1)
        form_layout.addLayout(format_row)

        button_row = ActionBar()
        button_row.setAccessibleName("可视化加载操作")
        self.btn_load = set_primary(QPushButton("加载"))
        self.btn_load.setAccessibleName("加载可视化样本")
        self.btn_load.setToolTip("按当前路径加载图片与标签")
        button_row.add_widget(self.btn_load)
        form_layout.addWidget(button_row)
        left_layout.addWidget(form_card)

        self.file_list = QListWidget()
        self.file_list.setAccessibleName("可视化样本列表")
        self.file_list.setToolTip("选择图片以查看标注图层")
        self.file_list.setMinimumWidth(220)
        self.file_list.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        left_layout.addWidget(self.file_list, 1)

        self.status_banner = StatusBanner("请选择图片目录和标签目录。")
        self.status_label = self.status_banner.label
        self.status_label.setWordWrap(True)
        left_layout.addWidget(self.status_banner)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)

        self._layer_card = SectionSurface("图层")
        layer_layout = self._layer_card.body_layout
        self.layer_panel = LayerVisibilityPanel()
        layer_layout.addWidget(self.layer_panel)
        self._layer_card.setVisible(False)
        self._layer_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        right_layout.addWidget(self._layer_card)

        self.canvas = AnnotationCanvas()
        self.layer_panel.set_canvas(self.canvas)
        right_layout.addWidget(self.canvas, 1)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([320, 900])

        self.btn_choose_image.clicked.connect(self.choose_image_dir)
        self.btn_choose_label.clicked.connect(self.choose_label_dir)
        self.btn_load.clicked.connect(self.load_from_entries)
        self.file_list.currentRowChanged.connect(self.show_item)

    def _sync_layer_card(self) -> None:
        has_layers = bool(self.layer_panel._checkboxes)
        self._layer_card.setVisible(has_layers)

    def choose_image_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择图片目录", self.edit_image_dir.text().strip())
        if path:
            self.edit_image_dir.setText(path)

    def choose_label_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择标签目录", self.edit_label_dir.text().strip())
        if path:
            self.edit_label_dir.setText(path)

    def apply_project_context(self, state) -> None:
        image_root = str(getattr(state, "image_dir", "") or getattr(state, "dataset_root", "") or "").strip()
        label_root = str(getattr(state, "annotation_dir", "") or "").strip()
        if image_root and not self.edit_image_dir.text().strip() and Path(image_root).is_dir():
            self.edit_image_dir.setText(image_root)
        if label_root and not self.edit_label_dir.text().strip() and Path(label_root).is_dir():
            self.edit_label_dir.setText(label_root)

    def load_from_entries(self) -> None:
        image_text = self.edit_image_dir.text().strip()
        label_text = self.edit_label_dir.text().strip()
        if not image_text:
            QMessageBox.warning(self, "提示", "请先选择图片目录。")
            return
        image_dir = Path(image_text)
        if not image_dir.is_dir():
            self.status_banner.set_status(f"图片目录不存在或不是目录：{image_dir}", "warning")
            QMessageBox.warning(self, "提示", f"图片目录不存在或不是目录：\n{image_dir}")
            return
        label_dir = Path(label_text) if label_text else None
        if label_dir is not None and not label_dir.is_dir():
            self.status_banner.set_status(f"标签目录不存在或不是目录：{label_dir}", "warning")
            QMessageBox.warning(self, "提示", f"标签目录不存在或不是目录：\n{label_dir}")
            return
        try:
            self.load_paths(image_dir, label_dir)
        except Exception as exc:
            self.status_banner.set_status(f"加载失败：{exc}", "danger")
            QMessageBox.warning(self, "加载失败", str(exc))

    def load_paths(self, image_dir: Path, label_dir: Path | None = None) -> None:
        if not image_dir.is_dir():
            raise FileNotFoundError(f"图片目录不存在: {image_dir}")
        if label_dir is not None and not label_dir.is_dir():
            raise FileNotFoundError(f"标签目录不存在: {label_dir}")
        self.edit_image_dir.setText(str(image_dir))
        self.edit_label_dir.setText(str(label_dir or ""))
        self.items = collect_visualization_items(image_dir, label_dir)
        self.file_list.blockSignals(True)
        self.file_list.clear()
        for item in self.items:
            suffix = "" if item.label_path is not None else " [无标签]"
            QListWidgetItem(f"{item.image_path.name}{suffix}", self.file_list)
        self.file_list.blockSignals(False)
        if not self.items:
            self.current_index = -1
            self.canvas.image_bgr = None
            self.canvas.image_qimage = None
            self.canvas.document.layers = []
            self.canvas.update()
            self.layer_panel.rebuild()
            self._sync_layer_card()
            self.status_banner.set_status("未找到可视化图片。", "neutral")
            return
        self.file_list.setCurrentRow(0)
        self.show_item(0)

    def show_item(self, index: int) -> None:
        if index < 0 or index >= len(self.items):
            return
        self.current_index = index
        item = self.items[index]
        image = self._images.get(item.image_path)
        if image is None:
            raise FileNotFoundError(f"无法读取图片: {item.image_path}")
        self._images.prefetch(neighbours([entry.image_path for entry in self.items], index))
        document = self.adapter.load(item.image_path, item.label_path)
        self.canvas.set_document(document)
        self.canvas.set_image(image, image_path=str(item.image_path))
        self.layer_panel.rebuild()
        self._sync_layer_card()
        points = len(document.get_layer("points").shapes) if document.get_layer("points") else 0
        edges = len(document.get_layer("edges").shapes) if document.get_layer("edges") else 0
        roi = len(document.get_layer("roi").shapes) if document.get_layer("roi") else 0
        segments = len(document.get_layer("segments").shapes) if document.get_layer("segments") else 0
        label_state = "有标签" if item.label_path is not None else "无标签"
        self.status_label.setText(
            f"{item.image_path.name} - {label_state}；点 {points} / 线 {edges} / ROI {roi} / 多边形 {segments}"
        )
