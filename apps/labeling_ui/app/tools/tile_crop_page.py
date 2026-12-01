"""自动裁剪工具页面。"""

from __future__ import annotations

import os

import cv2
from PySide6.QtWidgets import (
    QFileDialog,
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from apps.data_tools.processing.image_io import read_image
from apps.data_tools.processing.auto_tile_crop import compute_tile_grid, batch_tile_crop
from ..preview_widget import ZoomableLabel, cv2_to_qpixmap
from cosmos_toolbox.ui import ActionBar, PageScaffold, PathField, SectionSurface, StatusBanner
from .base import BaseToolPage, make_log_box, make_log_card, set_primary


class AutoTileCropPage(BaseToolPage):
    tool_key = "auto_tile_crop"
    tool_title = "自动分块"
    tool_nav_title = "自动分块"
    tool_icon = "◈"
    tool_summary = "按固定尺寸自动切块，适合训练样本铺切和大图拆分。"
    tool_tags = ("自动切块", "训练准备", "大图拆分")

    def __init__(self, main_window, parent=None):
        super().__init__(main_window, parent)
        self._build_ui()

    def _build_ui(self):
        scaffold = PageScaffold("自动分块", "按固定尺寸自动切割成多个小块。")
        QVBoxLayout(self).addWidget(scaffold)
        lay = scaffold.content_layout
        settings_card = SectionSurface("输入与输出", "选择目录、切块尺寸和边缘处理方式。")
        settings_lay = settings_card.body_layout
        input_field = PathField("输入目录", placeholder="选择输入目录", browse_text="浏览")
        output_field = PathField("输出目录", placeholder="选择输出目录", browse_text="浏览")
        input_field.browse_requested.connect(lambda: self._pick_dir(input_field.line_edit))
        output_field.browse_requested.connect(lambda: self._pick_dir(output_field.line_edit))
        self._in_entry, self._out_entry = input_field.line_edit, output_field.line_edit
        settings_lay.addWidget(input_field)
        settings_lay.addWidget(output_field)

        size_row = QHBoxLayout()
        size_row.setSpacing(8)
        size_row.addWidget(QLabel("宽度"))
        self._spin_w = QSpinBox()
        self._spin_w.setAccessibleName("切块宽度")
        self._spin_w.setRange(16, 8192)
        self._spin_w.setValue(256)
        self._spin_w.setSuffix(" px")
        size_row.addWidget(self._spin_w)
        size_row.addWidget(QLabel("高度"))
        self._spin_h = QSpinBox()
        self._spin_h.setAccessibleName("切块高度")
        self._spin_h.setRange(16, 8192)
        self._spin_h.setValue(256)
        self._spin_h.setSuffix(" px")
        size_row.addWidget(self._spin_h)
        self._cb_overlap = QCheckBox("允许重叠补边（小图补黑，保持固定切块尺寸）")
        self._cb_overlap.setAccessibleName("允许重叠补边")
        self._cb_overlap.setChecked(True)
        size_row.addWidget(self._cb_overlap)
        size_row.addStretch(1)
        settings_lay.addLayout(size_row)
        lay.addWidget(settings_card)

        work_card = SectionSurface("预览与执行", "先加载首张图片确认切块网格，再执行批量裁剪。")
        card_lay = work_card.body_layout
        preview_row = ActionBar()
        b_preview = QPushButton("加载预览")
        b_preview.clicked.connect(self._preview)
        b_run = QPushButton("执行裁剪")
        set_primary(b_run)
        b_run.clicked.connect(self._run)
        preview_row.add_widget(b_preview)
        preview_row.add_widget(b_run)
        card_lay.addWidget(preview_row)

        self._preview_label = ZoomableLabel()
        self._preview_label.setAccessibleName("自动裁剪预览")
        self._preview_label.setMinimumHeight(240)
        self._preview_label.setMaximumHeight(360)
        card_lay.addWidget(self._preview_label, 1)
        self._info_banner = StatusBanner("")
        self._info_label = self._info_banner.label
        card_lay.addWidget(self._info_banner)
        lay.addWidget(work_card, 1)

        self._log = make_log_box("运行日志...")
        lay.addWidget(make_log_card(self._log))

    def apply_project_context(self, state) -> None:
        if self._in_entry.text().strip():
            return
        for path in (getattr(state, "image_dir", ""), getattr(state, "dataset_root", "")):
            if path and os.path.isdir(path):
                self._in_entry.setText(os.fsdecode(path))
                return

    def _pick_dir(self, entry: QLineEdit):
        d = QFileDialog.getExistingDirectory(self._mw, "选择目录", entry.text() or ".")
        if d:
            entry.setText(d)

    def _preview(self):
        input_dir = self._in_entry.text().strip()
        if not input_dir or not os.path.isdir(input_dir):
            QMessageBox.warning(self._mw, "提示", "请先选择有效的输入目录")
            return
        from apps.data_tools.common.helpers import get_image_files

        files = get_image_files(input_dir)
        if not files:
            QMessageBox.warning(self._mw, "提示", "目录中没有图片文件")
            return
        try:
            img = read_image(files[0])
        except Exception as exc:
            QMessageBox.warning(self._mw, "提示", f"无法读取图片：{files[0]}\n{exc}")
            return
        if img is None:
            QMessageBox.warning(self._mw, "提示", f"无法读取图片：{files[0]}")
            return

        tile_w = self._spin_w.value()
        tile_h = self._spin_h.value()
        h, w = img.shape[:2]
        tiles = compute_tile_grid(w, h, tile_w, tile_h, allow_overlap=self._cb_overlap.isChecked())

        # draw grid on copy
        preview = img.copy()
        for x, y, tw, th, r, c in tiles:
            cv2.rectangle(preview, (x, y), (x + tw, y + th), (0, 255, 0), 2)
            cv2.putText(preview, f"{r},{c}", (x + 4, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        self._preview_label.set_pixmap(cv2_to_qpixmap(preview))
        rows = tiles[-1][4] + 1 if tiles else 0
        cols = max((t[5] for t in tiles), default=0) + 1 if tiles else 0
        self._info_label.setText(
            f"{os.path.basename(files[0])}: {w}×{h} → 预计产出 {len(tiles)} 块 ({rows}行 × {cols}列)"
        )

    def _run(self):
        if self._worker is not None and self._worker.isRunning():
            return
        input_dir = self._in_entry.text().strip()
        output_dir = self._out_entry.text().strip()
        tile_w = self._spin_w.value()
        tile_h = self._spin_h.value()
        if not input_dir or not os.path.isdir(input_dir):
            QMessageBox.warning(self._mw, "提示", "请先选择有效的输入目录")
            return
        if not output_dir:
            QMessageBox.warning(self._mw, "提示", "请先选择输出目录")
            return
        self._log.clear()
        overlap_text = "重叠补边，小图补黑" if self._cb_overlap.isChecked() else "丢弃不足尺寸的边缘块"
        self._log.appendPlainText(f"开始裁剪: {tile_w}×{tile_h}，模式：{overlap_text}")
        self._info_label.setText(f"准备执行：切块尺寸 {tile_w} x {tile_h}，模式：{overlap_text}")
        self.run_background(
            batch_tile_crop,
            input_dir,
            output_dir,
            tile_w,
            tile_h,
            self._cb_overlap.isChecked(),
            on_result=self._on_done,
        )

    def _on_done(self, result):
        if isinstance(result, Exception):
            self._log.appendPlainText(f"错误: {result}")
            self._info_label.setText("裁剪失败，请检查输入目录、输出目录和切块尺寸。")
        else:
            self._log.appendPlainText(f"完成！共生成 {result} 块")
            self._info_label.setText(f"裁剪完成：累计生成 {result} 个切块。")
        self._mw.show_status("自动裁剪完成")
