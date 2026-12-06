"""图片点位标注、标定拟合与误差检查页面。"""
from __future__ import annotations

from datetime import datetime
from math import hypot, isfinite
from pathlib import Path

import cv2
from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QFileDialog,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from apps.data_tools.processing.image_io import read_image
from apps.point_marking.calibration_analysis import (
    FitParams,
    LeaveOneOutReport,
    ModelScore,
    NextPointHint,
    RegionStats,
    candidate_specs,
    check_point_order,
    compare_mappings,
    compare_models,
    convex_hull,
    describe_shift,
    leave_one_out,
    parse_fit_params_text,
    predict_next_point,
    recommend_model,
    region_stats,
    render_report,
)
from apps.point_marking.calibration_core import (
    CalibrationFitResult,
    Point2D,
    default_poly_spec,
    fit_calibration,
    parse_calibration_input_text,
    parse_poly_spec_text,
    parse_reference_point_text,
    render_calibration_data_py,
    render_fit_params_json,
)
from apps.point_marking.point_core import (
    Point,
    append_point,
    build_snapshot,
    clamp_point,
    describe_points,
    move_point,
    normalize_point,
    parse_export_text,
    remove_point,
    render_export_text,
)
from cosmos_toolbox.ui.primitives import ActionBar, StatusBanner, set_ui_role

from ..preview_widget import cv2_to_qpixmap
from .base import BaseToolPage, make_card, make_page_header, set_primary


# The preview never exceeds this edge; marked coordinates always stay in the
# full-resolution source image.
MAX_DISPLAY_EDGE = 4096

IMAGE_FILTER = "图片文件 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp);;所有文件 (*.*)"
EMPTY_METRICS = "RMSE: — · 中位数: — · 最大误差: —"


class PointMarkCanvas(QWidget):
    """Canvas that reports source coordinates for marking and dragging points."""

    pointPicked = Signal(int, int)
    pointSelected = Signal(int)
    pointMoved = Signal(int, int, int)
    pointMoveFinished = Signal(int, int, int)
    pointRemoved = Signal(int)
    cursorMoved = Signal(int, int)
    zoomChanged = Signal(float)
    imageDropped = Signal(str)

    MIN_ZOOM = 0.05
    MAX_ZOOM = 32.0

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pixmap = QPixmap()
        self._source_size = (0, 0)
        self._display_ratio = 1.0
        self._points: list[Point] = []
        self._selected_index = -1
        self._calibration_result: CalibrationFitResult | None = None
        self._show_calibration_overlay = True
        self._next_hint: tuple[Point2D, str] | None = None
        self._drag_index = -1
        self._drag_origin: tuple[QPointF, Point] | None = None
        self._zoom = 1.0
        self._offset = QPointF()
        self._pan_origin: QPointF | None = None
        self._pan_offset = QPointF()
        self.setMinimumSize(360, 280)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setCursor(Qt.CursorShape.CrossCursor)

    # ------------------------------------------------------------------ state
    @property
    def has_image(self) -> bool:
        return not self._pixmap.isNull()

    @property
    def source_size(self) -> tuple[int, int]:
        return self._source_size

    @property
    def zoom(self) -> float:
        return self._zoom

    def set_image(
        self,
        pixmap: QPixmap,
        *,
        source_size: tuple[int, int],
        display_ratio: float = 1.0,
    ) -> None:
        """Show a preview pixmap while keeping the source image coordinate space."""

        self._pixmap = pixmap
        self._source_size = source_size
        self._display_ratio = display_ratio if display_ratio > 0 else 1.0
        self._points.clear()
        self._selected_index = -1
        self._calibration_result = None
        self._next_hint = None
        self._reset_point_drag()
        self.fit_to_view()
        self.update()

    def set_points(self, points: tuple[Point, ...]) -> None:
        self._points = list(points)
        if self._selected_index >= len(self._points):
            self._selected_index = -1
        if self._drag_index >= len(self._points):
            self._reset_point_drag()
        self.update()

    def set_selected_index(self, index: int) -> None:
        self._selected_index = index
        self.update()

    def set_calibration_overlay(self, result: CalibrationFitResult | None, *, visible: bool = True) -> None:
        self._calibration_result = result
        self._show_calibration_overlay = visible
        self.update()

    def set_next_hint(self, point: Point2D | None, label: str = "") -> None:
        """Mark where the next point is expected (source pixels); None hides the marker."""

        self._next_hint = None if point is None else ((float(point[0]), float(point[1])), label)
        self.update()

    def focus_point(self, index: int, *, min_zoom: float = 1.5) -> None:
        if not self.has_image or not 0 <= index < len(self._points):
            return
        self.focus_source(self._points[index], min_zoom=min_zoom)

    def focus_source(self, point: Point | Point2D, *, min_zoom: float = 1.5) -> None:
        """Center a source pixel in the view, zooming in to at least ``min_zoom``."""

        if not self.has_image:
            return
        self._zoom = max(self._zoom, min(self.MAX_ZOOM, min_zoom))
        center = QPointF(self.width() / 2, self.height() / 2)
        self._offset += center - self._source_to_screen(point)
        self.zoomChanged.emit(self._zoom)
        self.update()

    def fit_to_view(self) -> None:
        if self._pixmap.isNull() or self.width() <= 0 or self.height() <= 0:
            return
        self._zoom = min(
            (self.width() - 24) / self._pixmap.width(),
            (self.height() - 24) / self._pixmap.height(),
            1.0,
        )
        self._zoom = max(self.MIN_ZOOM, self._zoom)
        self._offset = QPointF()
        self.zoomChanged.emit(self._zoom)
        self.update()

    def zoom_by(self, factor: float) -> None:
        """Zoom around the canvas centre."""

        if self._pixmap.isNull():
            return
        self._apply_zoom(self._zoom * factor, self.width() / 2, self.height() / 2)

    def reset_zoom(self) -> None:
        if self._pixmap.isNull():
            return
        self._zoom = 1.0
        self._offset = QPointF()
        self.zoomChanged.emit(self._zoom)
        self.update()

    # --------------------------------------------------------------- geometry
    def _image_top_left(self) -> QPointF:
        return QPointF(
            (self.width() - self._pixmap.width() * self._zoom) / 2 + self._offset.x(),
            (self.height() - self._pixmap.height() * self._zoom) / 2 + self._offset.y(),
        )

    def _screen_to_source(self, position: QPointF) -> Point | None:
        if self._pixmap.isNull():
            return None
        top_left = self._image_top_left()
        display_x = (position.x() - top_left.x()) / self._zoom
        display_y = (position.y() - top_left.y()) / self._zoom
        if not (0 <= display_x < self._pixmap.width() and 0 <= display_y < self._pixmap.height()):
            return None
        return int(round(display_x * self._display_ratio)), int(round(display_y * self._display_ratio))

    def _screen_to_clamped_source(self, position: QPointF) -> Point | None:
        if self._pixmap.isNull():
            return None
        top_left = self._image_top_left()
        scale = self._display_ratio / self._zoom
        x = round((position.x() - top_left.x()) * scale)
        y = round((position.y() - top_left.y()) * scale)
        width, height = self._source_size
        if position.x() >= top_left.x() + self._pixmap.width() * self._zoom:
            x = width - 1
        if position.y() >= top_left.y() + self._pixmap.height() * self._zoom:
            y = height - 1
        return clamp_point((x, y), width, height)

    def _source_to_screen(self, point: Point | Point2D) -> QPointF:
        top_left = self._image_top_left()
        display_x = point[0] / self._display_ratio
        display_y = point[1] / self._display_ratio
        return QPointF(
            top_left.x() + display_x * self._zoom,
            top_left.y() + display_y * self._zoom,
        )

    def _apply_zoom(self, target_zoom: float, anchor_x: float, anchor_y: float) -> None:
        if self._pixmap.isNull():
            return
        zoom = max(self.MIN_ZOOM, min(self.MAX_ZOOM, target_zoom))
        top_left = self._image_top_left()
        display_x = (anchor_x - top_left.x()) / self._zoom
        display_y = (anchor_y - top_left.y()) / self._zoom
        self._zoom = zoom
        self._offset = QPointF(
            (anchor_x - display_x * zoom) - (self.width() - self._pixmap.width() * zoom) / 2,
            (anchor_y - display_y * zoom) - (self.height() - self._pixmap.height() * zoom) / 2,
        )
        self.zoomChanged.emit(self._zoom)
        self.update()

    def _point_at(self, position: QPointF) -> int:
        """Return the index of the marker under the cursor, or -1."""

        best_index = -1
        best_distance = 10.0
        for index, point in enumerate(self._points):
            screen = self._source_to_screen(point)
            distance = (screen.x() - position.x()) ** 2 + (screen.y() - position.y()) ** 2
            if distance <= best_distance * best_distance:
                best_distance = distance**0.5
                best_index = index
        return best_index

    def _update_hover_cursor(self, position: QPointF) -> None:
        if self._point_at(position) >= 0:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.setCursor(Qt.CursorShape.CrossCursor)

    def _reset_point_drag(self) -> None:
        if self._drag_index >= 0:
            self.setCursor(Qt.CursorShape.CrossCursor)
        self._drag_index = -1
        self._drag_origin = None

    def _drag_point_at(self, position: QPointF) -> Point | None:
        # Returning to the press position also restores an off-center grab.
        if self._drag_origin is not None and position == self._drag_origin[0]:
            return self._drag_origin[1]
        return self._screen_to_clamped_source(position)

    def _draw_residual_arrows(self, painter: QPainter, result: CalibrationFitResult) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for index, residual in enumerate(result.residuals):
            if residual.back_projected_px is None:
                continue
            start = self._source_to_screen(self._points[index])
            target = self._source_to_screen(residual.back_projected_px)
            delta = target - start
            distance = hypot(delta.x(), delta.y())
            bold = index in (self._selected_index, result.worst_index)
            color = QColor("#9a3412" if bold else "#475569")
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawEllipse(target, 3 if bold else 2, 3 if bold else 2)
            if distance >= 3:
                direction = delta / distance
                head_length = min(9 if bold else 7, distance)
                base = target - direction * head_length
                side = QPointF(-direction.y(), direction.x()) * (head_length * 0.45)
                painter.setPen(QPen(color, 2 if bold else 1))
                painter.drawLine(start, target)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawPolygon(QPolygonF([target, base + side, base - side]))

    def _draw_next_hint(self, painter: QPainter) -> None:
        if self._next_hint is None:
            return
        point, label = self._next_hint
        screen = self._source_to_screen(point)
        color = QColor("#7c3aed")
        pen = QPen(color, 2, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(screen, 14, 14)
        painter.setPen(QPen(color, 1))
        painter.drawLine(screen + QPointF(-20, 0), screen + QPointF(-8, 0))
        painter.drawLine(screen + QPointF(8, 0), screen + QPointF(20, 0))
        painter.drawLine(screen + QPointF(0, -20), screen + QPointF(0, -8))
        painter.drawLine(screen + QPointF(0, 8), screen + QPointF(0, 20))
        if label:
            anchor = screen + QPointF(18, 18)
            badge = QRectF(painter.fontMetrics().boundingRect(label))
            badge.translate(anchor)
            painter.fillRect(badge.adjusted(-3, -1, 3, 1), QBrush(QColor(255, 255, 255, 220)))
            painter.setPen(color)
            painter.drawText(anchor, label)

    # ----------------------------------------------------------------- events
    def paintEvent(self, event) -> None:  # noqa: N802 - Qt method name
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#eef1f5"))
        if self._pixmap.isNull():
            painter.setPen(QColor("#7b8794"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "打开一张图片开始标点")
            return

        top_left = self._image_top_left()
        target = QRectF(
            top_left.x(),
            top_left.y(),
            self._pixmap.width() * self._zoom,
            self._pixmap.height() * self._zoom,
        )
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self._zoom < 1)
        painter.drawPixmap(target, self._pixmap, QRectF(self._pixmap.rect()))
        painter.setPen(QPen(QColor("#c3cad3"), 1))
        painter.drawRect(target)

        result = self._calibration_result
        if not self._show_calibration_overlay or (
            result is not None and len(result.residuals) != len(self._points)
        ):
            result = None
        worst_indices = ()
        low_error = high_error = 0.0
        if result is not None:
            self._draw_residual_arrows(painter, result)
            if result.max_error_mm > 0:
                worst_indices = result.ranked_indices[:3]
            low_error = max(result.median_error_mm, 1e-9)
            high_error = max(result.rmse_mm * 1.5, result.median_error_mm * 2.0, 1e-6)

        for index, point in enumerate(self._points):
            screen = self._source_to_screen(point)
            worst = index in worst_indices
            error = result.residuals[index].error_mm if result is not None else 0.0
            if index == self._selected_index:
                color = QColor("#d9480f")
            elif result is None:
                color = QColor("#1f6feb")
            elif worst or error >= high_error:
                color = QColor("#dc2626")
            elif error <= low_error:
                color = QColor("#15803d")
            else:
                color = QColor("#d97706")
            painter.setPen(QPen(color, 2))
            painter.setBrush(QColor(color.red(), color.green(), color.blue(), 60))
            painter.drawEllipse(screen, 6, 6)
            painter.drawLine(int(screen.x()) - 10, int(screen.y()), int(screen.x()) + 10, int(screen.y()))
            painter.drawLine(int(screen.x()), int(screen.y()) - 10, int(screen.x()), int(screen.y()) + 10)
            if worst:
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(screen, 10, 10)
                text = f"#{index + 1} ({error:.2f}mm)"
                anchor = screen + QPointF(13, -11)
                badge = QRectF(painter.fontMetrics().boundingRect(text))
                badge.translate(anchor)
                painter.fillRect(badge.adjusted(-3, -1, 3, 1), QColor(255, 255, 255, 220))
                painter.setPen(QColor("#1f2937"))
                painter.drawText(anchor, text)
            else:
                painter.setPen(QPen(color))
                painter.drawText(screen + QPointF(9, -9), str(index + 1))
        self._draw_next_hint(painter)

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt method name
        if self._pixmap.isNull():
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.2 if delta > 0 else 1 / 1.2
        position = event.position()
        self._apply_zoom(self._zoom * factor, position.x(), position.y())

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt method name
        if self._drag_index >= 0 or self._pan_origin is not None:
            return
        if event.button() == Qt.MouseButton.MiddleButton:
            self._pan_origin = event.position()
            self._pan_offset = QPointF(self._offset)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if event.button() == Qt.MouseButton.LeftButton:
            index = self._point_at(event.position())
            if index >= 0:
                self._drag_index = index
                self._drag_origin = event.position(), self._points[index]
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                self.pointSelected.emit(index)
                return
            point = self._screen_to_source(event.position())
            if point is not None:
                self.pointPicked.emit(point[0], point[1])
            return
        if event.button() == Qt.MouseButton.RightButton:
            index = self._point_at(event.position())
            if index >= 0:
                self.pointRemoved.emit(index)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt method name
        if self._drag_index >= 0:
            point = self._drag_point_at(event.position())
            if point is not None:
                self.pointMoved.emit(self._drag_index, *point)
                self.cursorMoved.emit(*point)
            return
        if self._pan_origin is not None:
            self._offset = self._pan_offset + event.position() - self._pan_origin
            self.update()
            return
        self._update_hover_cursor(event.position())
        point = self._screen_to_source(event.position())
        if point is not None:
            self.cursorMoved.emit(point[0], point[1])

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt method name
        if event.button() == Qt.MouseButton.LeftButton and self._drag_origin is not None:
            index = self._drag_index
            _, original = self._drag_origin
            point = self._drag_point_at(event.position())
            self._reset_point_drag()
            if point is not None:
                if point != self._points[index]:
                    self.pointMoved.emit(index, *point)
                    self.cursorMoved.emit(*point)
                if point != original:
                    self.pointMoveFinished.emit(index, *point)
            self._update_hover_cursor(event.position())
        if event.button() == Qt.MouseButton.MiddleButton and self._pan_origin is not None:
            self._pan_origin = None
            self._update_hover_cursor(event.position())

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt method name
        super().resizeEvent(event)
        if self._pixmap.isNull():
            return
        if self._zoom <= 1.0 and self._offset.isNull():
            self.fit_to_view()

    # ------------------------------------------------------------------ drops
    def dragEnterEvent(self, event) -> None:  # noqa: N802 - Qt method name
        if self._local_image_path(event) is not None:
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802 - Qt method name
        path = self._local_image_path(event)
        if path is None:
            return
        event.acceptProposedAction()
        self.imageDropped.emit(path)

    @staticmethod
    def _local_image_path(event) -> str | None:
        mime = event.mimeData()
        if not mime.hasUrls():
            return None
        for url in mime.urls():
            if not url.isLocalFile():
                continue
            path = Path(url.toLocalFile())
            if path.is_file() and path.suffix.lower() in {
                ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp",
            }:
                return str(path)
        return None


class PointMarkPage(BaseToolPage):
    """Mark ordered points, fit a calibration, and inspect residuals."""

    tool_key = "point_mark"
    tool_title = "点位标注与标定拟合"
    tool_nav_title = "点位标注"
    tool_icon = "✛"
    tool_summary = "按顺序标点并导出坐标，拟合多项式标定，用留一检验找出可疑点并导出检验报告。"
    tool_tags = ("标点", "坐标", "导出", "JSON", "标定", "多项式", "残差", "留一", "检验报告")

    def __init__(self, main_window, parent=None):
        super().__init__(main_window, parent)
        self._points: tuple[Point, ...] = ()
        self._history: list[tuple[Point, ...]] = []
        self._points_before_drag: tuple[Point, ...] | None = None
        self._image_path: Path | None = None
        self._project_image_dir: Path | None = None
        self._selected_index = -1
        self._physical_points: tuple[Point2D, ...] = ()
        self._poly_spec = default_poly_spec()
        self._fit_result: CalibrationFitResult | None = None
        self._loo: LeaveOneOutReport | None = None
        self._regions: RegionStats | None = None
        self._next_hint: NextPointHint | None = None
        self._order_warning = ""
        self._model_scores: tuple[ModelScore, ...] = ()
        self._model_advice = ""
        self._shift_text = ""
        self._build_ui()

    def configure_paths(self, image_dir: str = "") -> None:
        """Use the project image directory as the default browsing location."""

        if image_dir:
            self._project_image_dir = Path(image_dir)

    # -------------------------------------------------------------------- UI
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(8)

        layout.addWidget(make_page_header(self.tool_title, self.tool_summary))

        self._open_button = QPushButton("打开图片")
        self._fit_button = QPushButton("适配窗口")
        self._zoom_in_button = QPushButton("放大")
        self._zoom_out_button = QPushButton("缩小")
        self._reset_zoom_button = QPushButton("原始比例")
        self._undo_button = QPushButton("撤销")
        self._delete_button = QPushButton("删除选中")
        self._clear_button = QPushButton("清空")
        self._import_button = QPushButton("导入坐标")
        self._copy_button = QPushButton("复制")
        self._export_button = set_primary(QPushButton("导出坐标 JSON"))

        action_bar = ActionBar(
            [
                self._open_button,
                self._fit_button,
                self._zoom_in_button,
                self._zoom_out_button,
                self._reset_zoom_button,
                self._undo_button,
                self._delete_button,
                self._clear_button,
                self._import_button,
                self._copy_button,
                self._export_button,
            ]
        )
        layout.addWidget(action_bar)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(6)

        canvas_card = make_card()
        canvas_layout = QVBoxLayout(canvas_card)
        canvas_layout.setContentsMargins(10, 10, 10, 10)
        canvas_layout.setSpacing(6)
        self._canvas = PointMarkCanvas()
        canvas_layout.addWidget(self._canvas, 1)
        hint = QLabel("左键空白标点 · 左键拖动已标点 · 滚轮缩放 · 中键平移 · 右键删点")
        hint.setWordWrap(True)
        set_ui_role(hint, "muted")
        canvas_layout.addWidget(hint)
        self._cursor_label = QLabel("")
        set_ui_role(self._cursor_label, "muted")
        canvas_layout.addWidget(self._cursor_label)
        splitter.addWidget(canvas_card)

        splitter.addWidget(self._build_side_panel())
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, 1)

        self._status = QLabel("就绪")
        set_ui_role(self._status, "muted")
        layout.addWidget(self._status)

        self._connect_actions()
        self._refresh()
        self._refresh_calibration()

    def _build_side_panel(self) -> QWidget:
        panel = make_card()
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(12, 12, 12, 12)
        panel_layout.setSpacing(8)

        self._info_label = QLabel("未打开图片")
        self._info_label.setWordWrap(True)
        set_ui_role(self._info_label, "sectionTitle")
        panel_layout.addWidget(self._info_label)

        self._count_label = QLabel("")
        set_ui_role(self._count_label, "muted")
        panel_layout.addWidget(self._count_label)

        self._side_tabs = QTabWidget()
        self._side_tabs.addTab(self._build_points_tab(), "点位与导出")
        self._side_tabs.addTab(self._build_calibration_tab(), "标定拟合")
        panel_layout.addWidget(self._side_tabs, 1)
        return panel

    @staticmethod
    def _make_point_table(headers: list[str]) -> QTableWidget:
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.verticalHeader().setVisible(False)
        return table

    def _build_points_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        self._table = self._make_point_table(["序号", "X", "Y"])
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self._table, 1)

        preview_title = QLabel("导出内容（二层列表）")
        set_ui_role(preview_title, "sectionTitle")
        layout.addWidget(preview_title)

        self._preview = QPlainTextEdit()
        self._preview.setReadOnly(True)
        self._preview.setProperty("uiRole", "logViewer")
        self._preview.setMinimumHeight(100)
        layout.addWidget(self._preview)
        return tab

    def _build_calibration_tab(self) -> QWidget:
        tab = QScrollArea()
        tab.setWidgetResizable(True)
        tab.setFrameShape(QScrollArea.Shape.NoFrame)
        tab.viewport().setAutoFillBackground(False)
        content = QWidget()
        content.setAutoFillBackground(False)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        self._load_cal_data_button = QPushButton("导入标定数据")
        self._load_poly_button = QPushButton("加载多项式")
        self._fit_cal_button = set_primary(QPushButton("拟合标定"))
        self._focus_worst_button = QPushButton("定位最大误差")
        layout.addWidget(ActionBar([
            self._load_cal_data_button,
            self._load_poly_button,
            self._fit_cal_button,
            self._focus_worst_button,
        ]))

        self._cal_data_label = QLabel()
        self._cal_data_label.setTextFormat(Qt.TextFormat.PlainText)
        self._cal_data_label.setWordWrap(True)
        set_ui_role(self._cal_data_label, "muted")
        layout.addWidget(self._cal_data_label)

        self._cal_metrics_label = QLabel(EMPTY_METRICS)
        self._cal_metrics_label.setWordWrap(True)
        set_ui_role(self._cal_metrics_label, "sectionTitle")
        layout.addWidget(self._cal_metrics_label)

        self._cal_warning_banner = StatusBanner(tone="warning")
        self._cal_warning_banner.hide()
        layout.addWidget(self._cal_warning_banner)

        self._show_overlay_checkbox = QCheckBox("显示误差叠加")
        self._show_overlay_checkbox.setChecked(True)
        self._auto_refit_checkbox = QCheckBox("改动后自动重拟合")
        self._auto_refit_checkbox.setChecked(True)
        layout.addWidget(ActionBar([self._show_overlay_checkbox, self._auto_refit_checkbox]))

        self._next_label = QLabel()
        self._next_label.setWordWrap(True)
        set_ui_role(self._next_label, "muted")
        layout.addWidget(self._next_label)
        self._focus_next_button = QPushButton("定位下一个")
        self._follow_next_checkbox = QCheckBox("标点后跳到下一个")
        self._follow_next_checkbox.setChecked(True)
        layout.addWidget(ActionBar([self._focus_next_button, self._follow_next_checkbox]))

        self._error_table = self._make_point_table(["序号", "误差(mm)", "留一(mm)", "像素", "物理(mm)"])
        self._error_table.setMinimumHeight(100)
        header = self._error_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)
        layout.addWidget(self._error_table, 1)

        ref_row = QHBoxLayout()
        ref_label = QLabel("基准点")
        self._ref_point_edit = QLineEdit()
        self._ref_point_edit.setPlaceholderText("可选，如 3369.92, 491.03")
        ref_label.setBuddy(self._ref_point_edit)
        ref_row.addWidget(ref_label)
        ref_row.addWidget(self._ref_point_edit, 1)
        layout.addLayout(ref_row)

        self._compare_models_button = QPushButton("多项式对比")
        self._compare_previous_button = QPushButton("对比旧标定…")
        self._export_report_button = QPushButton("导出检验报告")
        layout.addWidget(ActionBar([
            self._compare_models_button, self._compare_previous_button, self._export_report_button,
        ]))
        self._analysis_view = QPlainTextEdit()
        self._analysis_view.setReadOnly(True)
        self._analysis_view.setProperty("uiRole", "logViewer")
        self._analysis_view.setPlaceholderText("多项式对比、和旧标定的对比结果显示在这里")
        self._analysis_view.setMinimumHeight(90)
        layout.addWidget(self._analysis_view)

        self._export_fit_params_button = QPushButton("导出 fit_params.json")
        self._export_cal_data_button = QPushButton("导出 calibration_data.py")
        layout.addWidget(ActionBar([self._export_fit_params_button, self._export_cal_data_button]))
        tab.setWidget(content)
        return tab

    def _connect_actions(self) -> None:
        self._open_button.clicked.connect(self._open_image)
        self._fit_button.clicked.connect(self._canvas.fit_to_view)
        self._zoom_in_button.clicked.connect(lambda: self._canvas.zoom_by(1.2))
        self._zoom_out_button.clicked.connect(lambda: self._canvas.zoom_by(1 / 1.2))
        self._reset_zoom_button.clicked.connect(self._canvas.reset_zoom)
        self._undo_button.clicked.connect(self._undo)
        self._delete_button.clicked.connect(self._delete_selected)
        self._clear_button.clicked.connect(self._clear_points)
        self._import_button.clicked.connect(self._import_points)
        self._copy_button.clicked.connect(self._copy_export_text)
        self._export_button.clicked.connect(self._export_points)

        self._canvas.pointPicked.connect(self._add_point)
        self._canvas.pointSelected.connect(self._start_point_move)
        self._canvas.pointMoved.connect(self._move_point)
        self._canvas.pointMoveFinished.connect(self._finish_point_move)
        self._canvas.pointRemoved.connect(self._remove_point_at)
        self._canvas.imageDropped.connect(self._load_image)
        self._canvas.cursorMoved.connect(self._show_cursor_position)
        self._canvas.zoomChanged.connect(self._show_zoom)
        self._table.itemSelectionChanged.connect(self._on_selection_changed)
        self._table.cellDoubleClicked.connect(lambda row, _column: self._canvas.focus_point(row))

        self._load_cal_data_button.clicked.connect(self._open_calibration_data)
        self._load_poly_button.clicked.connect(self._open_poly_spec)
        self._fit_cal_button.clicked.connect(self.run_calibration_fit)
        self._focus_worst_button.clicked.connect(self._focus_worst_point)
        self._show_overlay_checkbox.toggled.connect(self._refresh_calibration_overlay)
        self._error_table.itemSelectionChanged.connect(self._on_error_selection_changed)
        self._error_table.cellDoubleClicked.connect(self._focus_error_row)
        self._focus_next_button.clicked.connect(self._focus_next_point)
        self._compare_models_button.clicked.connect(self.run_model_comparison)
        self._compare_previous_button.clicked.connect(self._open_previous_calibration)
        self._export_report_button.clicked.connect(self._export_report)
        self._export_fit_params_button.clicked.connect(self._export_fit_params)
        self._export_cal_data_button.clicked.connect(self._export_calibration_data)

    # ------------------------------------------------------------------ image
    def _open_image(self) -> None:
        start_dir = ""
        if self._image_path is not None:
            start_dir = str(self._image_path.parent)
        elif self._project_image_dir is not None:
            start_dir = str(self._project_image_dir)
        path, _ = QFileDialog.getOpenFileName(self, "选择图片", start_dir, IMAGE_FILTER)
        if path:
            self._load_image(path)

    def _load_image(self, path: str) -> None:
        image = read_image(path, flags=cv2.IMREAD_COLOR)
        if image is None:
            self._status.setText(f"无法读取图片：{path}")
            return
        height, width = image.shape[:2]
        display_ratio = 1.0
        display = image
        longest = max(width, height)
        if longest > MAX_DISPLAY_EDGE:
            display_ratio = longest / MAX_DISPLAY_EDGE
            display = cv2.resize(
                image,
                (max(1, int(width / display_ratio)), max(1, int(height / display_ratio))),
                interpolation=cv2.INTER_AREA,
            )
        pixmap = cv2_to_qpixmap(display)
        if pixmap.isNull():
            self._status.setText(f"无法渲染图片：{path}")
            return
        self._image_path = Path(path)
        self._points = ()
        self._history.clear()
        self._points_before_drag = None
        self._selected_index = -1
        self._canvas.set_image(pixmap, source_size=(width, height), display_ratio=display_ratio)
        self._refresh()
        self._set_fit_result(None)
        self._status.setText(f"已打开 {self._image_path.name}（{width}×{height}）")

    # ----------------------------------------------------------------- points
    def _add_point(self, x: int, y: int) -> None:
        if not self._canvas.has_image:
            return
        width, height = self._canvas.source_size
        point = clamp_point((int(x), int(y)), width, height)
        self._push_history()
        self._points = append_point(self._points, point[0], point[1])
        self._selected_index = len(self._points) - 1
        self._order_warning = self._order_check_message(self._selected_index)
        self._refresh()
        self._calibration_points_changed()
        if self._order_warning:
            self._status.setText(self._order_warning)
        elif self._follow_next_checkbox.isChecked() and self._next_hint is not None:
            self._canvas.focus_source(self._next_hint.predicted_px)

    def _remove_point_at(self, index: int) -> None:
        if not 0 <= index < len(self._points):
            return
        self._push_history()
        self._points = remove_point(self._points, index)
        self._selected_index = -1
        self._refresh()
        self._calibration_points_changed()

    def _start_point_move(self, index: int) -> None:
        self._points_before_drag = self._points
        self._select_point(index)

    def _move_point(self, index: int, x: int, y: int) -> None:
        if self._points_before_drag is None or self._points[index] == (x, y):
            return
        self._points = move_point(self._points, index, x, y)
        self._canvas.set_points(self._points)
        self._table.item(index, 1).setText(str(x))
        self._table.item(index, 2).setText(str(y))
        self._preview.setPlainText(self._export_text())
        self._count_label.setText(describe_points(self._points))

    def _finish_point_move(self, index: int, x: int, y: int) -> None:
        if self._points_before_drag is None:
            return
        self._history.append(self._points_before_drag)
        self._points_before_drag = None
        self._undo_button.setEnabled(True)
        self._order_warning = self._order_check_message(index)
        self._status.setText(self._order_warning or f"已移动第 {index + 1} 个点到 ({x}, {y})")
        self._calibration_points_changed()
        self._refresh_next_hint()

    def _delete_selected(self) -> None:
        if self._selected_index < 0:
            self._status.setText("先在列表或画布中选中一个点")
            return
        self._remove_point_at(self._selected_index)

    def _clear_points(self) -> None:
        if not self._points:
            return
        self._push_history()
        self._points = ()
        self._selected_index = -1
        self._refresh()
        self._status.setText("已清空所有标注点")
        self._calibration_points_changed()

    def _undo(self) -> None:
        if not self._history:
            self._status.setText("没有可撤销的操作")
            return
        self._points = self._history.pop()
        self._points_before_drag = None
        self._order_warning = ""
        self._selected_index = -1
        self._refresh()
        self._status.setText("已撤销上一次标注操作")
        self._calibration_points_changed()

    def _push_history(self) -> None:
        self._points_before_drag = None
        self._order_warning = ""
        self._history.append(self._points)

    def _on_selection_changed(self) -> None:
        rows = self._table.selectionModel().selectedRows()
        self._select_point(rows[0].row() if rows else -1)

    def _select_point(self, index: int) -> None:
        self._selected_index = index
        self._canvas.set_selected_index(index)
        with QSignalBlocker(self._table):
            if index >= 0:
                self._table.selectRow(index)
            else:
                self._table.clearSelection()
        self._sync_error_selection()

    def _sync_error_selection(self) -> None:
        with QSignalBlocker(self._error_table):
            result = self._fit_result
            if result is not None and self._selected_index in result.ranked_indices:
                self._error_table.selectRow(result.ranked_indices.index(self._selected_index))
            else:
                self._error_table.clearSelection()

    def _error_point_index(self, row: int) -> int:
        item = self._error_table.item(row, 0)
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else -1

    def _on_error_selection_changed(self) -> None:
        rows = self._error_table.selectionModel().selectedRows()
        self._select_point(self._error_point_index(rows[0].row()) if rows else -1)

    def _focus_error_row(self, row: int, _column: int) -> None:
        index = self._error_point_index(row)
        if index >= 0:
            self._select_point(index)
            self._canvas.focus_point(index)

    def _focus_worst_point(self) -> None:
        if self._fit_result is not None:
            index = self._fit_result.worst_index
            self._select_point(index)
            self._canvas.focus_point(index)

    # ----------------------------------------------------------------- export
    def _export_points(self) -> None:
        if not self._points:
            QMessageBox.information(self, "导出坐标", "还没有标注任何点。")
            return
        default_name = "points.json"
        start_dir = ""
        if self._image_path is not None:
            start_dir = str(self._image_path.parent)
            default_name = f"{self._image_path.stem}.points.json"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出坐标",
            str(Path(start_dir) / default_name) if start_dir else default_name,
            "JSON 文件 (*.json);;所有文件 (*.*)",
        )
        if not path:
            return
        try:
            Path(path).write_text(self._export_text() + "\n", encoding="utf-8")
        except OSError as exc:
            QMessageBox.warning(self, "导出坐标", f"写入失败：{exc}")
            self._status.setText(f"导出失败：{exc}")
            return
        self._status.setText(f"已导出 {len(self._points)} 个点：{path}")

    def _import_points(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "导入坐标", "", "JSON 文件 (*.json);;所有文件 (*.*)")
        if not path:
            return
        points: tuple[Point, ...] = ()
        try:
            text = Path(path).read_text(encoding="utf-8")
            points, error = parse_export_text(text)
        except UnicodeDecodeError:
            error = "读取失败：坐标文件必须使用 UTF-8 编码。"
        except OSError as exc:
            error = f"读取失败：{exc}"
        except ValueError as exc:
            error = str(exc)
        if error:
            QMessageBox.warning(self, "导入坐标", error)
            self._status.setText(f"导入失败：{error}")
            return
        self._push_history()
        self._points = points
        self._selected_index = -1
        self._refresh()
        self._status.setText(f"已导入 {len(self._points)} 个点：{path}")
        self._calibration_points_changed()

    def _copy_export_text(self) -> None:
        if not self._points:
            QMessageBox.information(self, "复制", "还没有标注任何点。")
            return
        QApplication.clipboard().setText(self._export_text())
        self._status.setText("已复制到剪贴板")

    def _export_text(self) -> str:
        return render_export_text(build_snapshot(self._points).payload)

    # ------------------------------------------------------------- calibration
    def _default_dialog_dir(self) -> str:
        if self._image_path is not None:
            return str(self._image_path.parent)
        if self._project_image_dir is not None:
            return str(self._project_image_dir)
        return ""

    def _open_calibration_data(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "导入标定数据", self._default_dialog_dir(), "标定数据 (*.py *.json);;所有文件 (*.*)",
        )
        if path:
            self.load_calibration_data_file(path)

    def load_calibration_data_file(self, path: str, *, replace_pixels: bool | None = None) -> bool:
        source = Path(path)
        try:
            bundle = parse_calibration_input_text(source.read_text(encoding="utf-8"), filename_hint=source.name)
        except (OSError, ValueError) as exc:
            self._show_calibration_error(f"导入标定数据失败：{exc}")
            return False

        if bundle.points_px is not None:
            if replace_pixels is None:
                replace_pixels = not self._points or QMessageBox.question(
                    self, "导入标定数据",
                    "检测到文件中同时包含像素坐标 listB，是否替换当前画布上的已标点位？",
                ) == QMessageBox.StandardButton.Yes
            if replace_pixels:
                pixels = tuple(normalize_point(x, y) for x, y in bundle.points_px)
                if self._canvas.has_image:
                    pixels = tuple(clamp_point(point, *self._canvas.source_size) for point in pixels)
                if self._points:
                    self._push_history()
                self._points = pixels
                self._selected_index = -1
                self._refresh()
        self._physical_points = bundle.points_mm
        self._side_tabs.setCurrentIndex(1)
        if self._calibration_pairs_ready():
            self.run_calibration_fit(silent_errors=True)
        else:
            message = self._calibration_count_warning()
            self._set_fit_result(None, warning=message)
            self._status.setText(message)
        return True

    def _open_poly_spec(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "加载多项式", self._default_dialog_dir(), "JSON 文件 (*.json);;所有文件 (*.*)",
        )
        if path:
            self.load_poly_spec_file(path)

    def load_poly_spec_file(self, path: str) -> bool:
        source = Path(path)
        try:
            self._poly_spec = parse_poly_spec_text(source.read_text(encoding="utf-8"), label=source.name)
        except (OSError, ValueError) as exc:
            self._show_calibration_error(f"加载多项式失败：{exc}")
            return False
        if self._calibration_pairs_ready():
            self.run_calibration_fit(silent_errors=True)
        else:
            self._calibration_points_changed()
            self._refresh_calibration_summary()
            if not self._cal_warning_banner.label.text():
                self._status.setText(f"已加载多项式：{source.name}")
        return True

    def _calibration_pairs_ready(self) -> bool:
        return bool(self._points) and len(self._points) == len(self._physical_points)

    def _calibration_count_warning(self) -> str:
        return f"点数不匹配：像素点 {len(self._points)} 个，物理点 {len(self._physical_points)} 个。"

    def _calibration_points_changed(self) -> None:
        pairs_ready = self._calibration_pairs_ready()
        if pairs_ready and self._auto_refit_checkbox.isChecked():
            self.run_calibration_fit(silent_errors=True)
        elif self._fit_result is not None or self._physical_points:
            warning = self._calibration_count_warning() if self._points and not pairs_ready else ""
            self._set_fit_result(None, warning=warning)
            if warning:
                self._status.setText(warning)

    def run_calibration_fit(self, *, silent_errors: bool = False) -> bool:
        if not self._physical_points:
            message = "请先导入物理坐标或 calibration_data.py"
        else:
            try:
                result = fit_calibration(self._points, self._physical_points, self._poly_spec)
            except ValueError as exc:
                message = str(exc) if self._calibration_pairs_ready() else self._calibration_count_warning()
            else:
                self._set_fit_result(result, warning=result.expansion_warning)
                self._status.setText(f"已拟合 {len(result.residuals)} 个点 · RMSE {result.rmse_mm:.3f} mm")
                return True
        self._set_fit_result(None, warning=message)
        self._status.setText(message)
        if not silent_errors:
            QMessageBox.warning(self, "标定拟合", message)
        return False

    def _set_fit_result(self, result: CalibrationFitResult | None, *, warning: str = "") -> None:
        self._fit_result = result
        self._loo = None
        self._regions = None
        self._model_scores = ()
        self._model_advice = ""
        self._shift_text = ""
        if result is not None:
            try:
                self._loo = leave_one_out(self._points, self._physical_points, self._poly_spec)
            except ValueError:
                self._loo = None
            else:
                self._regions = region_stats(self._physical_points, self._loo.errors_mm)
        self._refresh_calibration()
        self._set_calibration_warning(self._combined_warning(warning))

    def _combined_warning(self, warning: str) -> str:
        parts = [self._order_warning, warning]
        loo = self._loo
        if loo is not None and loo.suspects:
            listed = "、".join(f"#{index + 1}（{loo.errors_mm[index]:.2f} mm）" for index in loo.suspects)
            parts.append(
                f"留一误差明显偏大（> {loo.suspect_limit_mm:.2f} mm）：{listed}。"
                "请核对：点错针孔、物理坐标抄错，或这一针扎偏了（例如靠边压脚倾斜）"
            )
        return "\n".join(part for part in parts if part)

    def _order_check_message(self, index: int) -> str:
        if not self._physical_points or index >= len(self._physical_points):
            return ""
        check = check_point_order(self._points, self._physical_points, index)
        if check is None or not check.suspicious:
            return ""
        x, y = check.target_mm
        return (
            f"第 {index + 1} 个点离预测位置 {check.distance_mm:.1f} mm（物理点 ({x:.2f}, {y:.2f}) mm），"
            "可能点错了针孔或顺序不对；拖到正确位置或撤销后重标"
        )

    def _refresh_next_hint(self) -> None:
        physical = self._physical_points
        pending = bool(physical) and len(self._points) < len(physical)
        hint = predict_next_point(self._points, physical) if pending else None
        self._next_hint = hint
        self._focus_next_button.setEnabled(hint is not None)
        if hint is not None:
            x, y = hint.target_mm
            self._next_label.setText(
                f"下一个：第 {hint.index + 1} 个物理点 ({x:.2f}, {y:.2f}) mm，图上紫色虚线圈是预测位置"
            )
            self._canvas.set_next_hint(hint.predicted_px, f"下一个 #{hint.index + 1}")
            return
        self._canvas.set_next_hint(None)
        if pending:
            index = len(self._points)
            x, y = physical[index]
            self._next_label.setText(
                f"下一个：第 {index + 1} 个物理点 ({x:.2f}, {y:.2f}) mm；再标几个分散的点后会预测它在图上的位置"
            )
        elif physical and self._points:
            self._next_label.setText("物理点已全部标完")
        else:
            self._next_label.setText("导入物理坐标后，标点时会预测下一个点的位置并检查顺序")

    def _focus_next_point(self) -> None:
        if self._next_hint is not None:
            self._canvas.focus_source(self._next_hint.predicted_px)

    def _refresh_analysis_view(self) -> None:
        sections = []
        if self._model_scores:
            lines = ["多项式对比（留一检验）："]
            for score in self._model_scores:
                if score.error:
                    lines.append(f"  {score.label}：{score.error}")
                else:
                    lines.append(
                        f"  {score.label}：{score.terms} 个系数 · 拟合 {score.fit_rmse_mm:.3f} · "
                        f"留一 {score.loo_rmse_mm:.3f} · 留一最大 {score.loo_max_mm:.3f} mm"
                    )
            lines.append(self._model_advice)
            sections.append("\n".join(lines))
        if self._shift_text:
            sections.append(self._shift_text)
        self._analysis_view.setPlainText("\n\n".join(sections))

    def run_model_comparison(self) -> bool:
        if self._fit_result is None:
            self._show_calibration_error("请先完成标定拟合")
            return False
        specs = (
            self._poly_spec,
            *(spec for spec in candidate_specs(self._points) if spec.label != self._poly_spec.label),
        )
        self._model_scores = compare_models(self._points, self._physical_points, specs)
        self._model_advice = recommend_model(self._model_scores, self._poly_spec.label)
        self._refresh_analysis_view()
        self._status.setText(self._model_advice)
        return True

    def _open_previous_calibration(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择旧标定参数", self._default_dialog_dir(), "JSON 文件 (*.json);;所有文件 (*.*)",
        )
        if path:
            self.compare_previous_calibration_file(path)

    def compare_previous_calibration_file(self, path: str) -> bool:
        result = self._fit_result
        try:
            if result is None:
                raise ValueError("请先完成标定拟合")
            old = parse_fit_params_text(Path(path).read_text(encoding="utf-8"), self._poly_spec)
            new = FitParams(dict(result.x_coefs), dict(result.y_coefs), None)
            xs = [point[0] for point in self._points]
            ys = [point[1] for point in self._points]
            shift = compare_mappings(self._poly_spec, old, self._poly_spec, new, (min(xs), min(ys), max(xs), max(ys)))
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            self._show_calibration_error(f"对比旧标定失败：{exc}")
            return False
        self._shift_text = f"和旧标定 {Path(path).name} 对比（在当前标定点覆盖的像素范围内）：\n{describe_shift(shift)}"
        self._refresh_analysis_view()
        self._status.setText(self._shift_text.splitlines()[-1])
        return True

    def _export_report(self) -> None:
        start_dir = self._default_dialog_dir()
        name = f"{self._image_path.stem}_标定检验报告.md" if self._image_path is not None else "标定检验报告.md"
        default_path = str(Path(start_dir) / name) if start_dir else name
        path, _ = QFileDialog.getSaveFileName(self, "导出检验报告", default_path, "Markdown 文件 (*.md)")
        if path:
            self.export_report_to(path)

    def export_report_to(self, path: str) -> bool:
        result, loo, regions = self._fit_result, self._loo, self._regions
        try:
            if result is None or loo is None or regions is None:
                raise ValueError("请先完成标定拟合（点数要多于多项式系数个数）")
            text = render_report(
                title="标定检验报告",
                created=datetime.now().strftime("%Y-%m-%d %H:%M"),
                image_name=self._image_path.name if self._image_path is not None else "",
                spec_label=self._poly_spec.label,
                expressions=(result.x_expression, result.y_expression),
                loo=loo,
                regions=regions,
                hull=convex_hull(self._physical_points),
                points_mm=self._physical_points,
                points_px=self._points,
                models=self._model_scores,
                model_advice=self._model_advice,
                shift_text=self._shift_text,
                warnings=(result.expansion_warning,),
            )
            Path(path).write_text(text, encoding="utf-8")
        except (OSError, ValueError) as exc:
            self._show_calibration_error(f"导出检验报告失败：{exc}")
            return False
        self._status.setText(f"已导出检验报告：{path}")
        return True

    def _set_calibration_warning(self, message: str) -> None:
        self._cal_warning_banner.set_status(message, "warning")
        self._cal_warning_banner.setVisible(bool(message))

    def _show_calibration_error(self, message: str) -> None:
        self._set_calibration_warning(message)
        self._status.setText(message)

    def _refresh_calibration_summary(self) -> None:
        self._cal_data_label.setText(f"物理点：{len(self._physical_points)} 个 · 多项式：{self._poly_spec.label}")

    def _refresh_calibration_overlay(self) -> None:
        self._canvas.set_calibration_overlay(self._fit_result, visible=self._show_overlay_checkbox.isChecked())

    def _refresh_calibration(self) -> None:
        self._refresh_calibration_summary()
        result = self._fit_result
        self._focus_worst_button.setEnabled(result is not None)
        self._compare_models_button.setEnabled(result is not None)
        self._compare_previous_button.setEnabled(result is not None)
        self._export_report_button.setEnabled(self._loo is not None)
        self._export_fit_params_button.setEnabled(result is not None)
        self._refresh_next_hint()
        self._refresh_analysis_view()
        self._export_cal_data_button.setEnabled(self._calibration_pairs_ready())
        self._refresh_calibration_overlay()
        with QSignalBlocker(self._error_table):
            self._error_table.setRowCount(0)
            if result is None:
                self._cal_metrics_label.setText(EMPTY_METRICS)
                self._cal_metrics_label.setToolTip("")
                return
            metrics = (
                f"RMSE: {result.rmse_mm:.3f} mm · 中位数: {result.median_error_mm:.3f} mm · "
                f"最大误差: {result.max_error_mm:.3f} mm (#{result.worst_index + 1})"
            )
            loo, regions = self._loo, self._regions
            if loo is not None and regions is not None:
                metrics += (
                    f"\n留一检验: RMSE {loo.rmse_mm:.3f} mm · 最大 {loo.max_mm:.3f} mm · "
                    f"靠边 {regions.edge_count} 个 {regions.edge_rmse_mm:.3f} / 中间 {regions.inner_count} 个 "
                    f"{regions.inner_rmse_mm:.3f} mm"
                )
            self._cal_metrics_label.setText(metrics)
            self._cal_metrics_label.setToolTip(f"{result.x_expression}\n{result.y_expression}")
            self._error_table.setRowCount(len(result.ranked_indices))
            for row, index in enumerate(result.ranked_indices):
                residual = result.residuals[index]
                pixel_x, pixel_y = residual.pixel
                mm_x, mm_y = residual.target_mm
                loo_error = loo.errors_mm[index] if loo is not None else float("nan")
                suspect = loo is not None and index in loo.suspects
                loo_text = f"{loo_error:.4f}" if isfinite(loo_error) else "—"
                values = (str(index + 1), f"{residual.error_mm:.4f}", loo_text + (" 请核对" if suspect else ""),
                          f"{pixel_x:g}, {pixel_y:g}", f"{mm_x:.3f}, {mm_y:.3f}")
                for column, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    if column == 0:
                        item.setData(Qt.ItemDataRole.UserRole, index)
                    if suspect and column == 2:
                        item.setForeground(QColor("#dc2626"))
                        item.setToolTip("留一误差明显比其他点大，请核对这个点")
                    self._error_table.setItem(row, column, item)
        self._sync_error_selection()

    def _export_fit_params(self) -> None:
        start_dir = self._default_dialog_dir()
        default_path = str(Path(start_dir) / "fit_params.json") if start_dir else "fit_params.json"
        path, _ = QFileDialog.getSaveFileName(self, "导出拟合参数", default_path, "JSON 文件 (*.json)")
        if path:
            self.export_fit_params_to(path)

    def export_fit_params_to(self, path: str) -> bool:
        try:
            if self._fit_result is None:
                raise ValueError("请先完成标定拟合")
            reference = parse_reference_point_text(self._ref_point_edit.text())
            contents = render_fit_params_json(
                self._fit_result, reference_point=reference, hull_mm=convex_hull(self._physical_points),
            ) + "\n"
            Path(path).write_text(contents, encoding="utf-8")
        except (OSError, ValueError) as exc:
            self._show_calibration_error(f"导出拟合参数失败：{exc}")
            return False
        self._set_calibration_warning(self._combined_warning(self._fit_result.expansion_warning))
        self._status.setText(f"已导出拟合参数：{path}")
        return True

    def _export_calibration_data(self) -> None:
        start_dir = self._default_dialog_dir()
        default_path = str(Path(start_dir) / "calibration_data.py") if start_dir else "calibration_data.py"
        path, _ = QFileDialog.getSaveFileName(self, "导出标定数据", default_path, "Python 文件 (*.py)")
        if path:
            self.export_calibration_data_to(path)

    def export_calibration_data_to(self, path: str) -> bool:
        try:
            if not self._calibration_pairs_ready():
                raise ValueError("导出需要数量相同的非空像素点和物理点")
            Path(path).write_text(render_calibration_data_py(self._physical_points, self._points), encoding="utf-8")
        except (OSError, ValueError) as exc:
            self._show_calibration_error(f"导出标定数据失败：{exc}")
            return False
        self._set_calibration_warning(self._fit_result.expansion_warning if self._fit_result is not None else "")
        self._status.setText(f"已导出标定数据：{path}")
        return True

    # ---------------------------------------------------------------- refresh
    def _refresh(self) -> None:
        self._canvas.set_points(self._points)
        with QSignalBlocker(self._table):
            self._table.setRowCount(len(self._points))
            for row, (x, y) in enumerate(self._points):
                for column, value in enumerate((row + 1, x, y)):
                    item = QTableWidgetItem(str(value))
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    self._table.setItem(row, column, item)
            if self._selected_index >= 0:
                self._table.selectRow(self._selected_index)
            else:
                self._table.clearSelection()
        self._canvas.set_selected_index(self._selected_index)
        self._preview.setPlainText(self._export_text())
        self._count_label.setText(describe_points(self._points))
        self._refresh_next_hint()
        self._undo_button.setEnabled(bool(self._history))
        self._delete_button.setEnabled(bool(self._points))
        self._clear_button.setEnabled(bool(self._points))
        self._copy_button.setEnabled(bool(self._points))
        self._export_button.setEnabled(bool(self._points))
        if self._image_path is not None:
            width, height = self._canvas.source_size
            self._info_label.setText(f"{self._image_path.name}\n{width} × {height}")
        else:
            self._info_label.setText("未打开图片")

    def _show_cursor_position(self, x: int, y: int) -> None:
        self._cursor_label.setText(f"光标位置 ({x}, {y})")

    def _show_zoom(self, zoom: float) -> None:
        if self._image_path is None:
            return
        width, height = self._canvas.source_size
        self._status.setText(f"{self._image_path.name} · {width}×{height} · 缩放 {zoom * 100:.0f}%")

    # --------------------------------------------------------------- teardown
    def shutdown(self) -> None:
        super().shutdown()
        self._points = ()
        self._history.clear()
        self._points_before_drag = None
        self._image_path = None
        self._physical_points = ()
        self._poly_spec = default_poly_spec()
        self._selected_index = -1
        self._order_warning = ""
        self._ref_point_edit.clear()
        self._refresh()
        self._set_fit_result(None)
