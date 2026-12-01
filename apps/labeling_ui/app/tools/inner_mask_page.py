"""Inner-side mask creation tool."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
)

from apps.data_tools.processing.image_io import read_image
from ..preview_widget import ZoomableLabel, cv2_to_qpixmap
from cosmos_toolbox.ui import ActionBar, PageScaffold, PathField, SectionSurface, StatusBanner, StatusTone
from .base import BaseToolPage, set_primary


def _write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix, image)
    if not ok:
        raise RuntimeError(f"cannot write image: {path}")
    data.tofile(str(path))


class InnerMaskPage(BaseToolPage):
    tool_key = "inner_mask"
    tool_title = "内侧 Mask"
    tool_nav_title = "内侧Mask"
    tool_icon = "◒"
    tool_summary = "在图片上绘制内侧区域，导出同尺寸单通道 mask。"
    tool_tags = ("Mask", "内外侧", "多边形")

    def __init__(self, main_window, parent=None):
        super().__init__(main_window, parent)
        self._image_path: Path | None = None
        self._image: np.ndarray | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        scaffold = PageScaffold("内侧 Mask", "绘制内侧多边形并保存为白色内侧、黑色背景的 mask。")
        QVBoxLayout(self).addWidget(scaffold)
        root = scaffold.content_layout

        controls = SectionSurface("输入与输出", "选择图片并设置 mask 保存路径。")
        controls_lay = controls.body_layout

        image_field = PathField("图片", placeholder="选择图片文件", browse_text="选择图片")
        image_field.browse_requested.connect(self._pick_image)
        self._image_entry = image_field.line_edit

        output_field = PathField("输出", placeholder="选择 mask 输出路径", browse_text="保存到")
        output_field.browse_requested.connect(self._pick_output)
        self._output_entry = output_field.line_edit

        path_row = QHBoxLayout()
        path_row.setSpacing(12)
        path_row.addWidget(image_field, 1)
        path_row.addWidget(output_field, 1)
        controls_lay.addLayout(path_row)

        button_row = ActionBar()
        btn_load = QPushButton("加载")
        btn_load.setAccessibleName("加载图片")
        btn_load.clicked.connect(self._load_image)
        button_row.add_widget(btn_load)

        btn_draw = QPushButton("开始绘制内侧")
        btn_draw.setAccessibleName("开始绘制内侧区域")
        btn_draw.clicked.connect(self._start_draw)
        button_row.add_widget(btn_draw)
        btn_undo = QPushButton("撤销上一个")
        btn_undo.setAccessibleName("撤销上一个内侧区域")
        btn_undo.clicked.connect(self._undo_polygon)
        button_row.add_widget(btn_undo)
        btn_clear = QPushButton("清空")
        btn_clear.setAccessibleName("清空内侧区域")
        btn_clear.clicked.connect(self._clear_polygons)
        button_row.add_widget(btn_clear)
        btn_save = QPushButton("保存 Mask")
        btn_save.setAccessibleName("保存内侧 Mask")
        set_primary(btn_save)
        btn_save.clicked.connect(self._save_mask)
        button_row.add_widget(btn_save)
        controls_lay.addWidget(button_row)

        self._status_banner = StatusBanner("请选择图片。")
        self._status = self._status_banner.label
        controls_lay.addWidget(self._status_banner)
        root.addWidget(controls)

        preview_card = SectionSurface("预览与绘制", "左键逐点绘制，双击或点击起点闭合；可连续绘制多个内侧区域。")
        preview_lay = preview_card.body_layout
        self._preview = ZoomableLabel()
        self._preview.setMinimumHeight(360)
        self._preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._preview.setAccessibleName("内侧区域绘制画布")
        self._preview.polygonClosed.connect(self._on_polygon_closed)
        preview_lay.addWidget(self._preview, 1)
        root.addWidget(preview_card, 1)

    def _pick_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择图片",
            self._image_entry.text().strip() or ".",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff)",
        )
        if path:
            self._image_entry.setText(path)
            if not self._output_entry.text().strip():
                image_path = Path(path)
                self._output_entry.setText(str(image_path.with_name(f"{image_path.stem}_inner_mask.png")))

    def _pick_output(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "保存内侧 mask",
            self._output_entry.text().strip() or ".",
            "PNG (*.png);;Bitmap (*.bmp);;TIFF (*.tif *.tiff)",
        )
        if path:
            self._output_entry.setText(path)

    def _load_image(self) -> None:
        path = Path(self._image_entry.text().strip())
        if not path.exists():
            QMessageBox.warning(self, "提示", "图片不存在。")
            return
        try:
            image = read_image(str(path))
        except Exception as exc:
            QMessageBox.critical(self, "加载失败", str(exc))
            return
        if image is None:
            QMessageBox.warning(self, "加载失败", f"无法读取图片：{path}")
            return

        path = path.resolve()
        if path != self._image_path:
            self._preview.clear_polygon()
        self._image_path = path
        self._image = image
        self._preview.set_pixmap(cv2_to_qpixmap(image))
        self._preview.polygon_mode = True
        h, w = image.shape[:2]
        self._status_banner.set_status(f"已加载 {path.name}，尺寸 {w} x {h}。", StatusTone.SUCCESS)

    def _start_draw(self) -> None:
        if self._image is None:
            QMessageBox.warning(self, "提示", "请先加载图片。")
            return
        if not self._preview.polygon_mode:
            self._preview.polygon_mode = True
        self._status_banner.set_status("绘制模式已开启。", StatusTone.INFO)

    def _undo_polygon(self) -> None:
        self._preview.remove_last_polygon()
        self._update_count()

    def _clear_polygons(self) -> None:
        self._preview.clear_polygon()
        self._update_count()

    def _on_polygon_closed(self, _points) -> None:
        self._update_count()

    def _update_count(self) -> None:
        count = len(self._preview._polygons_list)
        self._status_banner.set_status(f"当前内侧区域：{count} 个。", StatusTone.NEUTRAL)

    def _save_mask(self) -> None:
        if self._image is None:
            QMessageBox.warning(self, "提示", "请先加载图片。")
            return
        output_text = self._output_entry.text().strip()
        if not output_text:
            QMessageBox.warning(self, "提示", "请选择输出路径。")
            return
        output = Path(output_text)
        if not output.suffix:
            output = output.with_suffix(".png")
        polygons = self._preview._polygons_list
        if not polygons:
            QMessageBox.warning(self, "提示", "请至少绘制一个内侧区域。")
            return

        h, w = self._image.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        for poly in polygons:
            pts = np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)
            if len(pts) >= 3:
                cv2.fillPoly(mask, [pts], 255)

        try:
            _write_image(output, mask)
        except Exception as exc:
            QMessageBox.critical(self, "保存失败", str(exc))
            return

        self._status_banner.set_status(f"已保存：{output}", StatusTone.SUCCESS)
        if hasattr(self._mw, "show_status"):
            self._mw.show_status("内侧 mask 已保存")
