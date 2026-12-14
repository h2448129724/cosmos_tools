"""Native batch PNG compression page, with cooperative worker lifecycle."""
from __future__ import annotations

import json
import os
import threading
import time
from types import SimpleNamespace

from PySide6.QtCore import QEvent, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QFormLayout, QListView,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSpinBox,
    QTreeView, QVBoxLayout, QWidget,
)

from .ui.primitives import ActionBar, MetricGrid, PageHeader, SectionSurface, StatusBanner
from .ui.theme import StatusTone
from .worker_task_bridge import WorkerTaskBridge
from . import png_compress


class PngWorker(QThread):
    progress = Signal(dict)
    result = Signal(dict)
    error = Signal(str)

    def __init__(self, options, scan_only, parent=None):
        super().__init__(parent)
        self.options, self.scan_only = options, scan_only
        self.control = SimpleNamespace(paused=threading.Event(), stopped=threading.Event())

    def run(self):
        report = dict(count=0, processed=0, failed=0, compressed=0, converted=0, saved=0, potential_saved=0, stopped=False)
        started = time.monotonic()
        processed_bytes = 0
        scan_done = None
        try:
            files = png_compress.scan_with_sizes(self.options['sources'], self.options['recursive'], self.control)
            report.update(count=len(files), bytes=sum(size for _, size in files))
            scan_done = time.monotonic()
            report['scan_seconds'] = round(scan_done - started, 3)
            if not self.scan_only:
                for index, (path, size) in enumerate(files):
                    png_compress.checkpoint(self.control)
                    self.progress.emit(dict(current=index, total=len(files), message=f'处理中：{path}'))
                    try:
                        if self.options.get('mode') == 'jpg':
                            result = png_compress.convert_jpeg(path, quality=self.options['quality'],
                                                              delete_source=self.options['delete_source'], control=self.control)
                        else:
                            result = png_compress.compress_file(path, level=self.options['level'], control=self.control,
                                                               optimize=self.options.get('optimize', True))
                        report['compressed'] += result['status'] == 'compressed'
                        report['converted'] += result['status'] == 'converted'
                        report['potential_saved'] += result.get('potential_saved', 0)
                        report['saved'] += result['saved']
                        processed_bytes += result.get('before', size)
                    except png_compress.Cancelled:
                        raise
                    except Exception as exc:
                        report['failed'] += 1
                        result = dict(path=str(path), error=f'{type(exc).__name__}: {exc}')
                    report['processed'] += 1
                    elapsed = time.monotonic() - scan_done
                    speed = processed_bytes / 1024**2 / elapsed if elapsed else 0
                    self.progress.emit(dict(current=index + 1, total=len(files), source_mib_s=round(speed, 1),
                                            message=json.dumps(result, ensure_ascii=False)))
        except png_compress.Cancelled:
            report['stopped'] = True
        except Exception as exc:
            report['failed'] += 1
            self.error.emit(f'{type(exc).__name__}: {exc}')
        finished = time.monotonic()
        report['elapsed_seconds'] = round(finished - started, 3)
        if not self.scan_only and scan_done is not None and finished > scan_done:
            report['source_mib_s'] = round(processed_bytes / 1024**2 / (finished - scan_done), 1)
        self.result.emit(report)


class _FolderEditor(QPlainTextEdit):
    folders_dropped = Signal(list)

    @staticmethod
    def _folders(mime_data):
        return [
            url.toLocalFile() for url in mime_data.urls()
            if url.isLocalFile() and os.path.isdir(url.toLocalFile())
        ]

    def dragEnterEvent(self, event):
        if not event.mimeData().hasUrls():
            super().dragEnterEvent(event)
        elif self._folders(event.mimeData()):
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event):
        if not event.mimeData().hasUrls():
            super().dropEvent(event)
            return
        folders = self._folders(event.mimeData())
        if folders:
            self.folders_dropped.emit(folders)
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
        else:
            event.ignore()


class PngCompressPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.worker = None
        self._task_bridge = None
        self._project_image_dir = ''
        self.setProperty('ownsPageHeader', True)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setObjectName('pngCompressScroll')
        scroll.setWidgetResizable(True)
        scroll.viewport().setObjectName('pngCompressViewport')
        content = QWidget()
        content.setObjectName('pngCompressContent')
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        scroll.setWidget(content)
        scroll.setStyleSheet(
            '#pngCompressScroll, #pngCompressViewport, #pngCompressContent '
            '{ background: transparent; border: none; }'
        )
        outer.addWidget(scroll)
        header = PageHeader('图片压缩 · PNG / JPG', '批量无损压缩 PNG，或转换为保留原分辨率的 JPG。')
        header.setToolTip('JPG 仅支持 8 位灰度/RGB，不保留 PNG 元数据。请停止其他写入程序；大图需要数 GB 内存，'
                          '暂停或停止需等待当前编码返回。不支持的文件会保留并报告。')
        layout.addWidget(header)

        inputs = SectionSurface('输入文件夹')
        layout.addWidget(inputs)
        self.sources = _FolderEditor()
        self.sources.setAccessibleName('输入文件夹路径')
        self.sources.setPlaceholderText('拖入文件夹，或粘贴路径（每行一个）')
        self.sources.setFixedHeight(76)
        self.sources.folders_dropped.connect(self._append_sources)
        inputs.body_layout.addWidget(self.sources)
        self.add = QPushButton('选择文件夹（可多选）')
        self.add_project_dir = QPushButton('加入项目图片目录')
        self.add_project_dir.setProperty('compact', True)
        self.add_project_dir.setEnabled(False)
        self.add_project_dir.setToolTip('请先在项目设置中配置图片目录')
        self.add_project_dir.clicked.connect(self._append_project_dir)
        clear = QPushButton('清空')
        clear.setProperty('compact', True)
        clear.setAccessibleName('清空输入文件夹')
        clear.clicked.connect(self.sources.clear)
        self.recursive = QCheckBox('包含子文件夹')
        self.recursive.setChecked(True)
        inputs.body_layout.addWidget(ActionBar((self.add, self.add_project_dir, clear, self.recursive)))

        settings = SectionSurface('压缩设置')
        layout.addWidget(settings)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        settings.body_layout.addLayout(form)
        self.mode = QComboBox()
        self.mode.addItem('PNG 无损原地压缩', 'png')
        self.mode.addItem('PNG → JPG 有损压缩（同目录、同名）', 'jpg')
        self.mode.setCurrentIndex(1)
        form.addRow('压缩方式', self.mode)
        self.quality = QSpinBox()
        self.quality.setRange(1, 100)
        self.quality.setValue(95)
        self.quality.setPrefix('JPG 质量（1–100）：')
        self.quality.setMaximumWidth(260)
        self.quality.setToolTip('数值越高通常体积越大；100 仍是有损。默认 95，支持时使用 4:4:4 色度采样。')
        form.addRow(self.quality)
        self.delete_source = QCheckBox('JPG 校验成功且更小后，永久删除对应 PNG（不可恢复）')
        form.addRow(self.delete_source)
        self.optimize = QCheckBox('重新优化 PNG 滤波（推荐；使用现有 OpenCV，解码像素校验）')
        self.optimize.setChecked(True)
        self.level = QComboBox()
        self.level.setMaximumWidth(320)
        for title, value in [('标准无损压缩（推荐）', 6), ('快速无损压缩', 1), ('最大压缩（更慢，不保证明显更小）', 9)]:
            self.level.addItem(title, value)
        form.addRow(self.level)
        form.addRow(self.optimize)

        execution = SectionSurface('执行与汇总')
        layout.addWidget(execution, 1)
        self.scan = QPushButton('扫描')
        self.start = QPushButton('开始原地压缩')
        self.start.setProperty('buttonRole', 'primary')
        self.pause = QPushButton('暂停')
        self.stop = QPushButton('停止')
        execution.body_layout.addWidget(ActionBar((self.scan, self.start, self.pause, self.stop)))
        self.pause.setEnabled(False)
        self.stop.setEnabled(False)
        self.add.clicked.connect(self._add)
        self.scan.clicked.connect(lambda: self._start(True))
        self.start.clicked.connect(lambda: self._start(False))
        self.pause.clicked.connect(self._pause)
        self.stop.clicked.connect(self._stop)
        self._status = StatusBanner('等待扫描或压缩')
        execution.body_layout.addWidget(self._status)
        self.progress = QProgressBar()
        self.progress.setToolTip('平均处理速度按成功处理的原图大小计算，包含编解码、校验和暂停时间，不含扫描。')
        execution.body_layout.addWidget(self.progress)
        self._summary = MetricGrid()
        self._summary.hide()
        execution.body_layout.addWidget(self._summary)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setProperty('uiRole', 'logViewer')
        self.log.setAccessibleName('运行日志')
        self.log.setPlaceholderText('扫描与压缩详情会显示在此处')
        self.log.setMinimumHeight(92)
        self.log.setMaximumBlockCount(2000)
        execution.body_layout.addWidget(self.log, 1)
        self._settings_widgets = (
            self.sources, self.recursive, self.optimize, self.level, self.mode,
            self.quality, self.delete_source, self.add_project_dir, clear, self.add, self.scan, self.start,
        )
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self._mode_changed()

    def _mode_changed(self):
        jpg = self.mode.currentData() == 'jpg'
        self.quality.setVisible(jpg)
        self.delete_source.setVisible(jpg)
        self.level.setVisible(not jpg)
        self.optimize.setVisible(not jpg)
        self.start.setText('开始转换 JPG' if jpg else '开始原地压缩')

    def _add(self):
        dialog = QFileDialog(self, '选择文件夹（Ctrl / Shift 多选，也可多次添加）')
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        dialog.setOption(QFileDialog.Option.ShowDirsOnly, True)
        dialog.setFileMode(QFileDialog.FileMode.Directory)
        for view in dialog.findChildren(QTreeView) + dialog.findChildren(QListView):
            view.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        if dialog.exec():
            self._append_sources(dialog.selectedFiles())
        dialog.deleteLater()

    def _append_sources(self, folders):
        paths = self.sources.toPlainText().splitlines() + list(folders)
        unique = {}
        for raw in paths:
            path = raw.strip().strip('"')
            if path:
                unique.setdefault(os.path.normcase(os.path.normpath(path)), path)
        self.sources.setPlainText('\n'.join(unique.values()))

    def apply_project_context(self, state) -> None:
        root = str(getattr(state, 'image_dir', '') or getattr(state, 'dataset_root', '') or '').strip()
        valid = bool(root and os.path.isdir(root))
        self._project_image_dir = root if valid else ''
        self.add_project_dir.setEnabled(valid and self.worker is None)
        self.add_project_dir.setToolTip(
            f'将项目图片目录加入列表：{root}' if valid else '请先在项目设置中配置图片目录'
        )

    def _append_project_dir(self) -> None:
        if self._project_image_dir and os.path.isdir(self._project_image_dir):
            self._append_sources([self._project_image_dir])

    def _start(self, scan_only):
        if self.worker is not None:
            return
        sources = [line.strip().strip('"') for line in self.sources.toPlainText().splitlines() if line.strip()]
        if not sources:
            QMessageBox.warning(self, '未选择输入', '请添加至少一个文件夹。')
            return
        warning = 'PNG 校验成功且变小后替换原文件，不保留备份。'
        if self.mode.currentData() == 'jpg':
            warning = f'转换为 JPG，质量 {self.quality.value()}，像素有损且不保留 PNG 元数据。\n'
            warning += '校验成功且更小后，永久删除源 PNG，不可恢复！' if self.delete_source.isChecked() else '保留源 PNG，在同目录生成同名 JPG。'
        if not scan_only and QMessageBox.question(self, '确认图片压缩',
                warning + '\n同名 JPG 不覆盖。请停止其他写入程序。是否继续？') != QMessageBox.StandardButton.Yes:
            return
        self.log.clear()
        self._summary.hide()
        self._status.set_status('正在扫描 PNG 文件…', StatusTone.RUNNING)
        self.progress.resetFormat()
        self.progress.setRange(0, 0)
        self.worker = PngWorker(dict(sources=sources, recursive=self.recursive.isChecked(), level=self.level.currentData(),
                                    optimize=self.optimize.isChecked(), mode=self.mode.currentData(), quality=self.quality.value(),
                                    delete_source=self.delete_source.isChecked()), scan_only, self)
        self.worker.progress.connect(self._progress)
        self.worker.result.connect(self._result)
        self.worker.error.connect(self.log.appendPlainText)
        center = getattr(self, 'task_center', None)
        if center:
            if self._task_bridge:
                self._task_bridge.deleteLater()
            self._task_bridge = WorkerTaskBridge(self, center, self.worker, 'PNG 扫描' if scan_only else '图片压缩 / 转换',
                                                  'images.png_compress', '', self._stop)
        self.worker.finished.connect(self._finished)
        for widget in self._settings_widgets:
            widget.setEnabled(False)
        self.pause.setEnabled(True)
        self.stop.setEnabled(True)
        self.worker.start()

    def _progress(self, fact):
        if self.progress.maximum() == 0 and self.worker and not (
            self.worker.control.paused.is_set() or self.worker.control.stopped.is_set()
        ):
            self._status.set_status('正在处理图片…', StatusTone.RUNNING)
        self.progress.setRange(0, fact['total'])
        self.progress.setValue(fact['current'])
        if 'source_mib_s' in fact:
            self.progress.setFormat(f"%v / %m  ·  %p%  ·  平均 {fact['source_mib_s']:.1f} MiB/s")
        self.log.appendPlainText(fact['message'])

    def _result(self, result):
        self._summary.set_metrics((
            ('扫描', str(result['count'])),
            ('已处理', str(result['processed'])),
            ('无损变小', str(result['compressed'])),
            ('生成 JPG', str(result['converted'])),
            ('失败 / 不支持', str(result['failed'])),
            ('节省空间', f"{result['saved'] / 1024**2:.2f} MiB"),
        ))
        self._summary.show()
        if result['stopped']:
            self._status.set_status('任务已停止', StatusTone.WARNING)
        elif result['failed']:
            self._status.set_status('任务结束，部分文件处理失败或不受支持', StatusTone.WARNING)
        else:
            self._status.set_status('任务已完成', StatusTone.SUCCESS)
        self.log.appendPlainText(
            f"扫描 {result['count']} 张，原始总量 {result.get('bytes', 0) / 1024**3:.2f} GiB；"
            f"处理 {result['processed']} 张，无损变小 {result['compressed']} 张，生成 JPG {result['converted']} 张，"
            f"失败/不支持 {result['failed']} 张，节省 {result['saved'] / 1024**2:.2f} MiB。"
            + (' 已停止。' if result['stopped'] else ''))
        self.log.appendPlainText('详细汇总：' + json.dumps(result, ensure_ascii=False))
        if 'elapsed_seconds' in result:
            timing = f"总用时 {result['elapsed_seconds']:.2f} 秒"
            if 'source_mib_s' in result:
                timing += f"，扫描 {result['scan_seconds']:.2f} 秒，平均处理原图 {result['source_mib_s']:.1f} MiB/s"
            self.log.appendPlainText(timing)
        if result['potential_saved']:
            self.log.appendPlainText(f"JPG 相对 PNG 减少 {result['potential_saved'] / 1024**2:.2f} MiB；保留 PNG 时不释放磁盘空间。")

    def _pause(self):
        if self.worker:
            paused = self.worker.control.paused
            if paused.is_set():
                paused.clear()
                self.pause.setText('暂停')
            else:
                paused.set()
                self.pause.setText('继续')
            if not self.worker.control.stopped.is_set():
                if paused.is_set():
                    self._status.set_status('已请求暂停，当前操作结束后生效', StatusTone.WARNING)
                else:
                    self._status.set_status('任务正在运行…', StatusTone.RUNNING)

    def _stop(self):
        if self.worker:
            self.worker.control.stopped.set()
            self.worker.control.paused.clear()
            self.stop.setEnabled(False)
            self._status.set_status('正在安全停止…', StatusTone.WARNING)
            if self._task_bridge:
                self._task_bridge.center.cancel(self._task_bridge.task_id)

    def _finished(self):
        self.worker.deleteLater()
        self.worker = None
        for widget in self._settings_widgets:
            if widget is self.add_project_dir:
                widget.setEnabled(bool(self._project_image_dir))
            else:
                widget.setEnabled(True)
        self.pause.setEnabled(False)
        self.pause.setText('暂停')
        self.stop.setEnabled(False)
        if self.progress.maximum() == 0:
            self.progress.setRange(0, 1)
            self.progress.setValue(1)

    def protect_window_close(self, window):
        window.installEventFilter(self)

    def closeEvent(self, event):
        if self.worker is not None:
            self._stop()
            event.ignore()
            return
        super().closeEvent(event)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Close and self.worker is not None:
            self._stop()
            self.log.appendPlainText('正在安全停止，请任务结束后再次关闭窗口。')
            event.ignore()
            return True
        return super().eventFilter(watched, event)
