"""Simplified CAB-F edge annotation dialog for img_tools."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt, QThread, Signal
from PySide6.QtGui import QColor, QCursor, QFont, QImage, QPainter, QPen, QWheelEvent
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from .autosave import AutoSaveStatusController
from .annotation.editor_shell import AnnotationEditorShell
from cosmos_toolbox.ui.primitives import ActionBar, PathField
from .annotation.adapters.cabf import CabfAnnotationAdapter
from .annotation.commands import (
    AddPoint,
    AnnotationState,
    ClearEdges,
    DeletePoint,
    MovePoint,
    ToggleEdge,
    UndoLastEdge,
    apply_edit,
    has_edge,
    next_point_id,
)
from .annotation.document import AnnotationDocument
from cosmos_toolbox.ui.shortcuts import bind_page_shortcuts
from img_tools.ui.qt_image import bgr_to_qimage
from img_tools.core.image_cache import ImagePrefetcher, neighbours
from img_tools.ui.qt_image import bind_cache_to_widget
from img_tools.core.image_io import read_image
from cabf import (
    IMAGE_SUFFIXES,
    make_empty_master_annotation,
    normalize_edges_for_editor,
    normalize_master_annotation,
    normalize_points_for_editor,
    read_json as load_json,
    write_json as save_json,
)

POINT_COLOR = QColor(80, 255, 80)
SELECTED_POINT_COLOR = QColor(0, 220, 255)
PENDING_POINT_COLOR = QColor(255, 255, 255)
EDGE_COLOR = QColor(255, 180, 0)
DEFAULT_IMAGE_DIR = ""
DEFAULT_LABEL_DIR = ""
DEFAULT_OUTPUT_DIR = ""
MODE_STATUS_STYLES = {
    "edge": ("当前模式：连边", "info"),
    "add": ("当前模式：新增点", "success"),
    "move": ("当前模式：移动点", "warning"),
    "delete": ("当前模式：删点", "danger"),
}


def convert_labelme_json_to_base(json_path: Path, image_path: Path) -> dict:
    data = load_json(json_path)
    annotation, _ = normalize_master_annotation(data, sample_id=image_path.stem, image_path=str(image_path))
    annotation["metadata"] = {
        "source": "labelme_point_folder",
        "origin_json": str(json_path),
        "has_point_json": True,
    }
    return annotation


def normalize_points(points: list[dict]) -> list[dict]:
    return normalize_points_for_editor(points)


def normalize_edges(edges: list[dict]) -> list[dict]:
    return normalize_edges_for_editor(edges)


def build_editor_document_from_state(
    *,
    image_path: Path,
    width: int,
    height: int,
    sample_id: str,
    points: list[dict],
    edges: list[dict],
    origin_json: str | None = None,
) -> AnnotationDocument:
    adapter = CabfAnnotationAdapter()
    document = adapter.new_empty(image_path, width=width, height=height)
    document.metadata["cabf_master"]["sample_id"] = sample_id
    document.metadata["cabf"] = {
        "source": "img_tools_point_edge_editor",
        "origin_json": origin_json,
        "point_count": len(points),
        "edge_count": len(edges),
    }
    point_layer = document.get_layer("points")
    edge_layer = document.get_layer("edges")
    if point_layer is not None:
        point_layer.shapes = [
            adapter.point_shape(
                point_id=int(point["id"]),
                x=float(point["x"]),
                y=float(point["y"]),
                attrs={
                    "score": float(point.get("score", 1.0)),
                    "source": point.get("source", "manual"),
                },
            )
            for point in normalize_points(points)
        ]
    if edge_layer is not None:
        edge_layer.shapes = [
            adapter.edge_shape(
                edge_id=str(edge.get("edge_id") or f"edge_{index + 1:04d}"),
                src=int(edge["src"]),
                dst=int(edge["dst"]),
                attrs={
                    "label": int(edge.get("label", 1)),
                    "source": edge.get("source", "manual"),
                },
            )
            for index, edge in enumerate(normalize_edges(edges))
        ]
    return document


def build_editor_payload_from_state(
    *,
    image_path: Path,
    width: int,
    height: int,
    sample_id: str,
    points: list[dict],
    edges: list[dict],
    origin_json: str | None = None,
) -> dict:
    adapter = CabfAnnotationAdapter()
    document = build_editor_document_from_state(
        image_path=image_path,
        width=width,
        height=height,
        sample_id=sample_id,
        points=points,
        edges=edges,
        origin_json=origin_json,
    )
    return adapter.to_master_dict(document, sample_id=sample_id)


def build_editor_document_from_payload(payload: dict, *, image_path: Path) -> AnnotationDocument:
    return CabfAnnotationAdapter().from_master_dict(
        payload if isinstance(payload, dict) else {},
        image_path=image_path,
        sample_id=image_path.stem,
    )


def extract_editor_state_from_document(document: AnnotationDocument) -> tuple[list[dict], list[dict]]:
    payload = CabfAnnotationAdapter().to_master_dict(document)
    return payload.get("points", []), payload.get("edges", [])


def _normalize_editor_annotation(data: dict, item: FolderItem, image_size: tuple[int, int]) -> dict:
    if not isinstance(data, dict):
        raise ValueError("标注内容不是有效 JSON 对象")
    annotation = make_empty_master_annotation(str(item.image_path), image_size[0], image_size[1], item.stem)
    annotation.update(data)
    normalized, _ = normalize_master_annotation(annotation, sample_id=item.stem, image_path=str(item.image_path))
    if isinstance(annotation.get("shapes"), list):
        return normalized
    return annotation | normalized


def _merge_annotation_for_editor(
    base_data: dict, source_data: dict, item: FolderItem, image_size: tuple[int, int]
) -> dict:
    """Merge source prediction data into an existing output annotation for editing.

    Priority:
    - Keep the existing output annotation as the base, so previously corrected points stay intact.
    - If the base has no points or edges, borrow them from the source prediction file.
    """
    annotation = _normalize_editor_annotation(base_data, item, image_size)
    source = _normalize_editor_annotation(source_data, item, image_size)

    if not annotation.get("points") and source.get("points"):
        annotation["points"] = list(source.get("points", []))
    if not annotation.get("edges") and source.get("edges"):
        annotation["edges"] = list(source.get("edges", []))

    metadata = dict(annotation.get("metadata", {}))
    metadata["merged_source_json"] = str(item.source_json_path) if item.source_json_path is not None else None
    annotation["metadata"] = metadata
    return annotation


@dataclass
class FolderItem:
    image_path: Path
    source_json_path: Optional[Path]

    @property
    def stem(self) -> str:
        return self.image_path.stem


def collect_folder_items(image_folder: Path, label_folder: Optional[Path] = None) -> list[FolderItem]:
    label_map: dict[str, Path] = {}
    if label_folder is not None and label_folder.exists():
        label_map = {path.stem: path for path in sorted(label_folder.glob("*.json"))}

    items: list[FolderItem] = []
    for path in sorted(image_folder.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            source_json = label_map.get(path.stem)
            items.append(FolderItem(image_path=path, source_json_path=source_json))
    return items


class EdgeAnnotationCanvas(QWidget):
    pointSelectionChanged = Signal(object)
    pointCountChanged = Signal(int)
    edgeCountChanged = Signal(int)
    pendingChanged = Signal(object)
    statusMessage = Signal(str)
    annotationModified = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(360, 280)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self.image_bgr: Optional[np.ndarray] = None
        self.image_qimage: Optional[QImage] = None
        self.image_path: str = ""
        self.points: list[dict] = []
        self.edges: list[dict] = []
        self.selected_point_id: Optional[int] = None
        self.pending_start_id: Optional[int] = None
        self.mode: str = "edge"

        self.scale = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._pan_anchor: Optional[QPoint] = None
        self._drag_point_id: Optional[int] = None
        self._overlay_visible = True
        self._visible_layer_keys: set[str] = {"points", "edges"}

    def set_image(self, image_bgr: np.ndarray | None, image_path: str = ""):
        self.image_bgr = image_bgr
        self.image_qimage = bgr_to_qimage(image_bgr) if image_bgr is not None else None
        self.image_path = image_path
        self.points = []
        self.edges = []
        self.selected_point_id = None
        self.pending_start_id = None
        self._pan_anchor = None
        self._drag_point_id = None
        self.fit_view()
        self.pointSelectionChanged.emit(None)
        self.pointCountChanged.emit(0)
        self.edgeCountChanged.emit(0)
        self.pendingChanged.emit(None)
        self.update()

    def set_points(self, points: list[dict]):
        self.points = normalize_points(points)
        self.selected_point_id = None
        self.pending_start_id = None
        self.pointSelectionChanged.emit(None)
        self.pointCountChanged.emit(len(self.points))
        self.pendingChanged.emit(None)
        self.update()

    def set_edges(self, edges: list[dict]):
        self.edges = normalize_edges(edges)
        self.edgeCountChanged.emit(len(self.edges))
        self.update()

    def set_mode(self, mode: str):
        self.mode = mode
        if mode != "edge":
            self.pending_start_id = None
            self.pendingChanged.emit(None)
        cursor_map = {
            "edge": Qt.PointingHandCursor,
            "add": Qt.CrossCursor,
            "move": Qt.OpenHandCursor,
            "delete": Qt.ForbiddenCursor,
        }
        self.setCursor(QCursor(cursor_map.get(mode, Qt.ArrowCursor)))
        self.update()

    def set_overlay_visible(self, visible: bool):
        self._overlay_visible = bool(visible)
        self.update()

    def set_visible_layers(self, layer_keys) -> None:
        self._visible_layer_keys = {str(key) for key in layer_keys}
        self.update()

    def set_layer_visible(self, layer_key: str, visible: bool) -> None:
        key = str(layer_key)
        if visible:
            self._visible_layer_keys.add(key)
        else:
            self._visible_layer_keys.discard(key)
        self.update()

    def is_layer_visible(self, layer_key: str) -> bool:
        return self._overlay_visible and str(layer_key) in self._visible_layer_keys

    def clear_edges(self):
        transition = apply_edit(AnnotationState(edges=self.edges), ClearEdges())
        self.edges = transition.next_state.edges
        self.pending_start_id = None
        self.edgeCountChanged.emit(0)
        self.pendingChanged.emit(None)
        self.annotationModified.emit()
        self.statusMessage.emit("已清空所有连边。")
        self.update()

    def undo_last_edge(self):
        if not self.edges:
            return
        removed = self.edges[-1]
        transition = apply_edit(AnnotationState(edges=self.edges), UndoLastEdge())
        self.edges = transition.next_state.edges
        self.edgeCountChanged.emit(len(self.edges))
        self.annotationModified.emit()
        self.statusMessage.emit(f"已撤销连边 {removed['src']} - {removed['dst']}")
        self.update()

    def _next_point_id(self) -> int:
        return next_point_id(self.points)

    def _remove_point_and_edges(self, point_id: int):
        point_id = int(point_id)
        before_points = len(self.points)
        before_edges = len(self.edges)
        transition = apply_edit(
            AnnotationState(points=self.points, edges=self.edges), DeletePoint(point_id)
        )
        self.points = transition.next_state.points
        self.edges = transition.next_state.edges
        self.selected_point_id = None if self.selected_point_id == point_id else self.selected_point_id
        self.pending_start_id = None if self.pending_start_id == point_id else self.pending_start_id
        self.pointSelectionChanged.emit(None)
        self.pointCountChanged.emit(len(self.points))
        self.edgeCountChanged.emit(len(self.edges))
        self.pendingChanged.emit(self.pending_start_id)
        self.annotationModified.emit()
        self.statusMessage.emit(
            f"已删除点 {point_id}，移除 {before_points - len(self.points)} 个点和 {before_edges - len(self.edges)} 条边。"
        )
        self.update()

    def _add_point(self, image_x: float, image_y: float):
        transition = apply_edit(AnnotationState(points=self.points), AddPoint(image_x, image_y))
        self.points = transition.next_state.points
        point = self.points[-1]
        point_id = int(point["id"])
        self.selected_point_id = point_id
        self.pointSelectionChanged.emit(point)
        self.pointCountChanged.emit(len(self.points))
        self.annotationModified.emit()
        self.statusMessage.emit(f"已新增点 {point_id} ({image_x:.1f}, {image_y:.1f})")
        self.update()

    def fit_view(self):
        if self.image_qimage is None or self.width() <= 0 or self.height() <= 0:
            return
        image_w = self.image_qimage.width()
        image_h = self.image_qimage.height()
        self.scale = min(self.width() / max(image_w, 1), self.height() / max(image_h, 1))
        self.scale = max(self.scale, 0.05)
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.update()

    def change_zoom(self, delta: float):
        new_scale = float(np.clip(self.scale + delta, 0.05, 20.0))
        if abs(new_scale - self.scale) < 1e-6:
            return
        self.scale = new_scale
        self._clamp_pan()
        self.update()

    def _clamp_pan(self):
        if self.image_qimage is None:
            return
        view_w = self.width() / max(self.scale, 1e-6)
        view_h = self.height() / max(self.scale, 1e-6)
        max_pan_x = max(self.image_qimage.width() - view_w, 0.0)
        max_pan_y = max(self.image_qimage.height() - view_h, 0.0)
        self.pan_x = float(np.clip(self.pan_x, 0.0, max_pan_x))
        self.pan_y = float(np.clip(self.pan_y, 0.0, max_pan_y))

    def _canvas_to_image(self, pos: QPoint):
        return (
            self.pan_x + pos.x() / max(self.scale, 1e-6),
            self.pan_y + pos.y() / max(self.scale, 1e-6),
        )

    def _image_to_canvas(self, x: float, y: float):
        return (
            int(round((x - self.pan_x) * self.scale)),
            int(round((y - self.pan_y) * self.scale)),
        )

    def _nearest_point(self, image_x: float, image_y: float, max_screen_dist: float = 14.0):
        if not self.points:
            return None
        pts = np.asarray([[point["x"], point["y"]] for point in self.points], dtype=np.float32)
        click = np.asarray([image_x, image_y], dtype=np.float32)
        distances = np.linalg.norm(pts - click[None, :], axis=1)
        idx = int(np.argmin(distances))
        max_dist = max_screen_dist / max(self.scale, 1e-6)
        if float(distances[idx]) > max_dist:
            return None
        return self.points[idx]

    def _find_point(self, point_id: int) -> Optional[dict]:
        return next((p for p in self.points if int(p["id"]) == int(point_id)), None)

    def _has_edge(self, src: int, dst: int) -> bool:
        return has_edge(self.edges, src, dst)

    def _toggle_edge(self, src: int, dst: int):
        key = tuple(sorted((int(src), int(dst))))
        existed = has_edge(self.edges, *key)
        transition = apply_edit(AnnotationState(edges=self.edges), ToggleEdge(*key))
        self.edges = transition.next_state.edges
        if existed:
            self.edgeCountChanged.emit(len(self.edges))
            self.annotationModified.emit()
            self.statusMessage.emit(f"已删除连边 {key[0]} - {key[1]}")
            self.update()
            return
        self.edgeCountChanged.emit(len(self.edges))
        self.annotationModified.emit()
        self.statusMessage.emit(f"已新增连边 {key[0]} - {key[1]}")
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#111111"))

        if self.image_qimage is None:
            painter.setPen(QColor("#9CA3AF"))
            painter.setFont(QFont("", 14))
            painter.drawText(self.rect(), Qt.AlignCenter, "请先选择数据文件夹")
            return

        self._clamp_pan()
        src_rect = QRect(
            int(self.pan_x),
            int(self.pan_y),
            int(np.ceil(self.width() / max(self.scale, 1e-6))),
            int(np.ceil(self.height() / max(self.scale, 1e-6))),
        )
        painter.drawImage(self.rect(), self.image_qimage, src_rect)

        if not self._overlay_visible:
            return

        # One O(points) index per paint instead of a linear search per edge end.
        points_by_id = {int(point["id"]): point for point in self.points}
        if self.is_layer_visible("edges"):
            painter.setPen(QPen(EDGE_COLOR, 2))
            for edge in self.edges:
                pa = points_by_id.get(int(edge["src"]))
                pb = points_by_id.get(int(edge["dst"]))
                if pa is None or pb is None:
                    continue
                ax, ay = self._image_to_canvas(pa["x"], pa["y"])
                bx, by = self._image_to_canvas(pb["x"], pb["y"])
                painter.drawLine(ax, ay, bx, by)

        if self.is_layer_visible("points") and self.pending_start_id is not None:
            point = points_by_id.get(int(self.pending_start_id))
            if point is not None:
                px, py = self._image_to_canvas(point["x"], point["y"])
                painter.setPen(QPen(PENDING_POINT_COLOR, 2, Qt.DashLine))
                painter.drawEllipse(QPoint(px, py), 10, 10)

        if not self.is_layer_visible("points"):
            return

        font = painter.font()
        font.setPointSize(9)
        painter.setFont(font)
        for point in self.points:
            cx, cy = self._image_to_canvas(point["x"], point["y"])
            point_id = int(point["id"])
            if point_id == self.selected_point_id:
                fill = SELECTED_POINT_COLOR
                radius = 6
            elif point_id == self.pending_start_id:
                fill = PENDING_POINT_COLOR
                radius = 5
            else:
                fill = POINT_COLOR
                radius = 4
            painter.setPen(QPen(QColor(20, 20, 20), 1))
            painter.setBrush(fill)
            painter.drawEllipse(QPoint(cx, cy), radius, radius)
            painter.setPen(QColor("#ffffff"))
            painter.drawText(cx + 6, cy - 6, str(point_id))

    def mousePressEvent(self, event):
        if self.image_qimage is None:
            return
        if event.button() == Qt.RightButton:
            if self.pending_start_id is not None:
                self.pending_start_id = None
                self.selected_point_id = None
                self.pointSelectionChanged.emit(None)
                self.pendingChanged.emit(None)
                self.statusMessage.emit("已取消当前待连边起点。")
                self.update()
                return
            self._pan_anchor = event.pos()
            return
        if event.button() != Qt.LeftButton:
            return

        image_x, image_y = self._canvas_to_image(event.position().toPoint())
        nearest = self._nearest_point(image_x, image_y)

        if self.mode == "add":
            self._add_point(image_x, image_y)
            return

        if nearest is None:
            self.selected_point_id = None
            self.pointSelectionChanged.emit(None)
            self.update()
            return

        point_id = int(nearest["id"])
        self.selected_point_id = point_id
        self.pointSelectionChanged.emit(nearest)

        if self.mode == "delete":
            self._remove_point_and_edges(point_id)
            return

        if self.mode == "move":
            self._drag_point_id = point_id
            self.statusMessage.emit(f"已选择点 {point_id}，拖动可修改位置。")
            self.update()
            return

        if self.pending_start_id is None:
            self.pending_start_id = point_id
            self.pendingChanged.emit(point_id)
            self.statusMessage.emit(f"已选择起点 {point_id}，请再点一个点连边。")
            self.update()
            return

        if point_id == self.pending_start_id:
            self.pending_start_id = None
            self.pendingChanged.emit(None)
            self.statusMessage.emit("已取消当前待连边起点。")
            self.update()
            return

        self._toggle_edge(self.pending_start_id, point_id)
        keep_chaining = bool(event.modifiers() & Qt.ShiftModifier)
        self.pending_start_id = point_id if keep_chaining else None
        self.pendingChanged.emit(self.pending_start_id)
        if keep_chaining:
            self.statusMessage.emit(f"已选择起点 {point_id}，可继续连下一条边。")
        else:
            self.statusMessage.emit("已完成当前连边。")
        self.update()

    def mouseMoveEvent(self, event):
        if self.image_qimage is None:
            return
        if self._drag_point_id is not None and self.mode == "move":
            image_x, image_y = self._canvas_to_image(event.position().toPoint())
            transition = apply_edit(
                AnnotationState(points=self.points, edges=self.edges),
                MovePoint(self._drag_point_id, image_x, image_y),
            )
            if transition.changed:
                self.points = transition.next_state.points
                self.edges = transition.next_state.edges
                point = self._find_point(self._drag_point_id)
                assert point is not None
                self.pointSelectionChanged.emit(point)
                self.annotationModified.emit()
                self.update()
            return
        if self._pan_anchor is not None:
            delta = event.pos() - self._pan_anchor
            self.pan_x -= delta.x() / max(self.scale, 1e-6)
            self.pan_y -= delta.y() / max(self.scale, 1e-6)
            self._pan_anchor = event.pos()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._drag_point_id is not None:
            point = self._find_point(self._drag_point_id)
            if point is not None:
                self.statusMessage.emit(f"已移动点 {self._drag_point_id} 到 ({point['x']:.1f}, {point['y']:.1f})")
            self._drag_point_id = None
        if event.button() == Qt.RightButton:
            self._pan_anchor = None

    def wheelEvent(self, event: QWheelEvent):
        if self.image_qimage is None:
            return
        old_scale = self.scale
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        new_scale = float(np.clip(old_scale * factor, 0.05, 20.0))
        if abs(new_scale - old_scale) < 1e-6:
            return
        image_x, image_y = self._canvas_to_image(event.position().toPoint())
        self.scale = new_scale
        self.pan_x = image_x - event.position().x() / max(self.scale, 1e-6)
        self.pan_y = image_y - event.position().y() / max(self.scale, 1e-6)
        self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.image_qimage is not None:
            self._clamp_pan()


class StitchGraphEditorDialog(QDialog):
    def __init__(self, parent=None, image: Optional[np.ndarray] = None, image_path: str = ""):
        super().__init__(parent)
        self.setWindowTitle("CAB-F 点边一体标注器")
        self.resize(1420, 860)
        self._left_panel_visible = True
        self._left_panel_width = 320

        self.folder_items: list[FolderItem] = []
        self.current_index: int = -1
        self.current_annotation: Optional[dict] = None
        self.current_document: Optional[AnnotationDocument] = None
        self.current_output_path: Optional[Path] = None
        self._load_worker = None
        self._has_unsaved_changes = False
        self._images = bind_cache_to_widget(self, ImagePrefetcher(lambda path: read_image(path, cv2.IMREAD_COLOR)))

        self._build_ui()
        self._connect_signals()

    def _build_ui(self):
        self.editor_shell = AnnotationEditorShell(
            "点边标注",
            "直接修点和修边，默认按当前文件夹顺序处理。",
            parent=self,
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(self.editor_shell)

        self.btn_toggle_sidebar = QPushButton("收起侧栏")
        self.btn_toggle_sidebar.setAccessibleName("切换编辑器侧栏")
        self.btn_toggle_sidebar.setToolTip("显示或隐藏文件、导航和状态侧栏")
        self.btn_toggle_sidebar.clicked.connect(self._toggle_left_panel)
        self.editor_shell.add_action(self.btn_toggle_sidebar)
        self._title_label = self.editor_shell.page_header.title_label
        self._title_desc = self.editor_shell.page_header.description_label
        self.btn_toggle_overlay = QPushButton("隐藏标签")
        self.btn_toggle_overlay.setCheckable(True)
        self.btn_toggle_overlay.setChecked(True)
        self.btn_toggle_overlay.setAccessibleName("显示标签覆盖层")
        self.btn_toggle_overlay.setToolTip("显示或隐藏画布上的标签覆盖层（快捷键 H）")
        self.editor_shell.add_action(self.btn_toggle_overlay)
        self.btn_toggle_points = QPushButton("显示点")
        self.btn_toggle_points.setCheckable(True)
        self.btn_toggle_points.setChecked(True)
        self.btn_toggle_points.setAccessibleName("显示点图层")
        self.btn_toggle_points.setToolTip("显示或隐藏点图层")
        self.editor_shell.add_action(self.btn_toggle_points)
        self.btn_toggle_edges = QPushButton("显示线")
        self.btn_toggle_edges.setCheckable(True)
        self.btn_toggle_edges.setChecked(True)
        self.btn_toggle_edges.setAccessibleName("显示线图层")
        self.btn_toggle_edges.setToolTip("显示或隐藏连线图层")
        self.editor_shell.add_action(self.btn_toggle_edges)

        self.splitter = self.editor_shell.splitter
        self.left_panel = self.editor_shell.left_panel
        # Leave enough room for the vertical scrollbar without forcing the
        # resizable sidebar content into a hidden horizontal overflow.
        self.left_panel.setMinimumWidth(280)
        self.left_panel.setMaximumWidth(360)

        folder_box = QFrame()
        folder_layout = QFormLayout(folder_box)
        src_field = PathField("图片文件夹", browse_text="浏览", clear_button=False)
        label_field = PathField("标签文件夹", browse_text="浏览", clear_button=False)
        output_field = PathField("输出文件夹", browse_text="浏览", clear_button=False)
        for field, default in (
            (src_field, DEFAULT_IMAGE_DIR),
            (label_field, DEFAULT_LABEL_DIR),
            (output_field, DEFAULT_OUTPUT_DIR),
        ):
            field.setText(default)
            field.browse_button.setProperty("compact", True)
            field.browse_button.setToolTip(field.browse_button.accessibleName())
            folder_layout.addRow(field)
        self.edit_src_dir, self.btn_choose_src = src_field.line_edit, src_field.browse_button
        self.edit_label_dir, self.btn_choose_label = label_field.line_edit, label_field.browse_button
        self.edit_output_dir, self.btn_choose_out = output_field.line_edit, output_field.browse_button
        self.check_overwrite_source = QCheckBox("直接覆盖原标签：关")
        self.check_overwrite_source.setAccessibleName("直接覆盖原标签")
        self.check_overwrite_source.setToolTip("保存时直接写回原标签文件；关闭后写入输出文件夹")
        self.check_overwrite_source.setCheckable(True)
        self.check_overwrite_source.toggled.connect(self._on_toggle_overwrite_source)
        folder_layout.addRow("保存方式", self.check_overwrite_source)
        self.editor_shell.add_sidebar_section(folder_box, "数据与保存")

        # Preserve the tab sequence across directory inputs and browse buttons.
        QWidget.setTabOrder(self.edit_src_dir, self.edit_label_dir)
        QWidget.setTabOrder(self.edit_label_dir, self.edit_output_dir)
        QWidget.setTabOrder(self.edit_output_dir, self.check_overwrite_source)

        self.btn_open_folder = QPushButton("加载")
        self.btn_open_folder.setAccessibleName("加载标注数据文件夹")
        self.btn_open_folder.setToolTip("加载当前数据文件夹")
        self.btn_reload_current = QPushButton("刷新当前图")
        self.btn_reload_current.setAccessibleName("刷新当前图像")
        self.editor_shell.add_action(self.btn_open_folder)
        self.editor_shell.add_action(self.btn_reload_current)

        nav_box = QFrame()
        nav_layout = QFormLayout(nav_box)
        self.lbl_current_name = QLabel("-")
        self.lbl_index = QLabel("0 / 0")
        self.lbl_point_count = QLabel("0")
        self.lbl_edge_count = QLabel("0")
        self.lbl_selected = QLabel("-")
        self.lbl_pending = QLabel("-")
        nav_layout.addRow("当前图片", self.lbl_current_name)
        nav_layout.addRow("进度", self.lbl_index)
        nav_layout.addRow("点数", self.lbl_point_count)
        nav_layout.addRow("连边数", self.lbl_edge_count)
        nav_layout.addRow("选中点", self.lbl_selected)
        nav_layout.addRow("待连起点", self.lbl_pending)

        self.btn_prev = QPushButton("上一张")
        self.btn_next = QPushButton("下一张")
        self.btn_save = QPushButton("保存当前")
        self.btn_prev.setAccessibleName("上一张图片")
        self.btn_next.setAccessibleName("下一张图片")
        self.btn_save.setAccessibleName("保存当前标注")
        self.btn_prev.setToolTip("切换到上一张图片（快捷键 A）")
        self.btn_next.setToolTip("切换到下一张图片（快捷键 D）")
        self.btn_save.setToolTip("保存当前标注（快捷键 S）")
        self.editor_shell.add_action(self.btn_prev)
        self.editor_shell.add_action(self.btn_next)
        self.editor_shell.add_action(self.btn_save)

        self.btn_undo_edge = QPushButton("撤销边")
        self.btn_undo_edge.setToolTip("撤销上一条边")
        self.btn_clear_edges = QPushButton("清空边")
        self.editor_shell.add_sidebar(ActionBar((self.btn_undo_edge, self.btn_clear_edges)))

        self.btn_mode_edge = QPushButton("连边")
        self.btn_mode_add = QPushButton("加点")
        self.btn_mode_move = QPushButton("移点")
        self.btn_mode_delete = QPushButton("删点")
        for btn in (self.btn_mode_edge, self.btn_mode_add, self.btn_mode_move, self.btn_mode_delete):
            btn.setCheckable(True)
        self.editor_shell.add_sidebar(ActionBar((self.btn_mode_edge, self.btn_mode_add, self.btn_mode_move, self.btn_mode_delete)))
        self.editor_shell.add_sidebar_section(nav_box, "当前数据")

        self.file_list = QListWidget()
        self.file_list.setMinimumHeight(140)
        self.file_list.setMaximumHeight(220)
        file_section = self.editor_shell.add_sidebar_section(self.file_list, "文件列表")
        file_section.setMinimumHeight(180)

        self.lbl_help = QLabel(
            "快捷说明\n"
            "左键连边 / Shift 连续串边 / 右键取消或平移 / A D 切图 / S 保存 / H 显隐标签 / +/- 缩放"
        )
        self.lbl_help.setWordWrap(True)
        self.lbl_help.setProperty("uiRole", "muted")
        self.editor_shell.add_sidebar(self.lbl_help)

        self.status_label = self.editor_shell.status_banner.label
        self.status_label.setText("请先加载数据文件夹。")
        self.save_status_label = QLabel("未修改")
        self.editor_shell.add_sidebar(self.save_status_label)

        self.canvas = EdgeAnnotationCanvas()
        self.canvas.setAccessibleName("标注画布")
        self.editor_shell.set_canvas(self.canvas)
        self.splitter.setSizes([320, 1100])
        self._set_mode("edge")
        self.save_state = AutoSaveStatusController(self.save_status_label, self.btn_save)

    def _connect_signals(self):
        self._bind_shortcuts()
        self.btn_choose_src.clicked.connect(self.choose_src_dir)
        self.btn_choose_label.clicked.connect(self.choose_label_dir)
        self.btn_choose_out.clicked.connect(self.choose_out_dir)
        self.btn_open_folder.clicked.connect(self.open_folder)
        self.btn_reload_current.clicked.connect(self.reload_current_item)
        self.btn_prev.clicked.connect(lambda: self.jump_to_index(self.current_index - 1))
        self.btn_next.clicked.connect(lambda: self.jump_to_index(self.current_index + 1))
        self.btn_save.clicked.connect(lambda: self.save_current_annotation(silent=False))
        self.btn_undo_edge.clicked.connect(self.canvas.undo_last_edge)
        self.btn_clear_edges.clicked.connect(self.canvas.clear_edges)
        self.btn_mode_edge.clicked.connect(lambda: self._set_mode("edge"))
        self.btn_mode_add.clicked.connect(lambda: self._set_mode("add"))
        self.btn_mode_move.clicked.connect(lambda: self._set_mode("move"))
        self.btn_mode_delete.clicked.connect(lambda: self._set_mode("delete"))
        self.file_list.currentRowChanged.connect(self.jump_to_index)
        self.canvas.pointSelectionChanged.connect(self._on_point_selection_changed)
        self.canvas.pointCountChanged.connect(lambda count: self.lbl_point_count.setText(str(count)))
        self.canvas.edgeCountChanged.connect(lambda count: self.lbl_edge_count.setText(str(count)))
        self.canvas.pendingChanged.connect(self._on_pending_changed)
        self.canvas.statusMessage.connect(self.status_label.setText)
        self.canvas.annotationModified.connect(self._on_annotation_modified)
        self.btn_toggle_overlay.toggled.connect(self._toggle_overlay_visibility)
        self.btn_toggle_points.toggled.connect(lambda checked: self._toggle_layer_visibility("points", checked))
        self.btn_toggle_edges.toggled.connect(lambda checked: self._toggle_layer_visibility("edges", checked))
        self._apply_mode_status_style("edge")

    def _toggle_left_panel(self):
        if self._left_panel_visible:
            self._left_panel_width = max(self.splitter.sizes()[0], 260)
            self.left_panel.hide()
            self.splitter.setSizes([0, 1])
            self.btn_toggle_sidebar.setText("展开侧栏")
            self._left_panel_visible = False
            return

        self.left_panel.show()
        self.splitter.setSizes([self._left_panel_width, max(self.width() - self._left_panel_width, 1)])
        self.btn_toggle_sidebar.setText("收起侧栏")
        self._left_panel_visible = True

    def _toggle_overlay_visibility(self, checked: bool):
        self.canvas.set_overlay_visible(checked)
        self.btn_toggle_overlay.setText("隐藏标签" if checked else "显示标签")
        if checked:
            self._set_status_message("已显示标签内容。")
        else:
            self._set_status_message("已隐藏标签内容，可查看原图。")

    def _toggle_layer_visibility(self, layer_key: str, checked: bool):
        self.canvas.set_layer_visible(layer_key, checked)
        title = {"points": "点", "edges": "线"}.get(layer_key, layer_key)
        self._set_status_message(f"已{'显示' if checked else '隐藏'}{title}图层。")

    def _set_mode(self, mode: str):
        mapping = {
            "edge": self.btn_mode_edge,
            "add": self.btn_mode_add,
            "move": self.btn_mode_move,
            "delete": self.btn_mode_delete,
        }
        for key, button in mapping.items():
            button.blockSignals(True)
            button.setChecked(key == mode)
            button.blockSignals(False)
        self.canvas.set_mode(mode)
        self._apply_mode_status_style(mode)

    def _apply_mode_status_style(self, mode: str):
        text, tone = MODE_STATUS_STYLES.get(mode, ("当前模式已切换", "neutral"))
        self.editor_shell.set_status(text, tone)

    def _set_status_message(self, text: str):
        self.status_label.setText(text)

    def _on_annotation_modified(self):
        self._has_unsaved_changes = True
        self.save_state.mark_dirty("未保存修改")
        self._auto_save_current()

    def _on_toggle_overwrite_source(self, checked: bool):
        self.check_overwrite_source.setText(f"直接覆盖原标签：{'开' if checked else '关'}")
        if checked:
            self.edit_output_dir.setEnabled(False)
            self.btn_choose_out.setEnabled(False)
            self._set_status_message("已开启直接覆盖原标签。新标注将保存到配置的输出或标签文件夹。")
        else:
            self.edit_output_dir.setEnabled(True)
            self.btn_choose_out.setEnabled(True)
            self._apply_mode_status_style(self.canvas.mode)

    def choose_src_dir(self):
        path = QFileDialog.getExistingDirectory(self, "选择图片文件夹", self.edit_src_dir.text().strip())
        if path:
            self.edit_src_dir.setText(path)

    def choose_label_dir(self):
        path = QFileDialog.getExistingDirectory(self, "选择标签文件夹", self.edit_label_dir.text().strip())
        if path:
            self.edit_label_dir.setText(path)

    def choose_out_dir(self):
        path = QFileDialog.getExistingDirectory(self, "选择输出文件夹", self.edit_output_dir.text().strip())
        if path:
            self.edit_output_dir.setText(path)
            self._auto_save_current()

    def configure_paths(
        self,
        *,
        image_dir: str = "",
        label_dir: str = "",
        output_dir: str = "",
        overwrite_source: bool = False,
        auto_open: bool = True,
    ) -> None:
        if image_dir:
            self.edit_src_dir.setText(image_dir)
        if label_dir:
            self.edit_label_dir.setText(label_dir)
        if output_dir:
            self.edit_output_dir.setText(output_dir)
        self.check_overwrite_source.setChecked(overwrite_source)
        if auto_open and image_dir and label_dir and Path(image_dir).is_dir() and Path(label_dir).is_dir():
            self.open_folder()

    def open_folder(self):
        if self._load_worker is not None:
            return
        image_folder = Path(self.edit_src_dir.text().strip())
        label_folder_text = self.edit_label_dir.text().strip()
        label_folder = Path(label_folder_text) if label_folder_text else None
        if not image_folder.exists():
            QMessageBox.warning(self, "提示", "图片文件夹不存在。")
            return
        if label_folder is None or not label_folder.exists():
            QMessageBox.warning(self, "提示", "标签文件夹不存在。")
            return
        self._clear_current_item()
        self.folder_items = collect_folder_items(image_folder, label_folder)
        self.file_list.blockSignals(True)
        self.file_list.clear()
        for item in self.folder_items:
            QListWidgetItem(item.image_path.name, self.file_list)
        self.file_list.blockSignals(False)
        if not self.folder_items:
            self.lbl_index.setText("0 / 0")
            self.status_label.setText("该文件夹下没有图片。")
            return
        self.status_label.setText(f"已加载文件夹，共 {len(self.folder_items)} 张图。")
        self.jump_to_index(0)

    def _build_output_path(self, item: FolderItem) -> Optional[Path]:
        out_dir_text = self.edit_output_dir.text().strip()
        if self.check_overwrite_source.isChecked():
            if item.source_json_path is not None:
                return item.source_json_path
            out_dir_text = out_dir_text or self.edit_label_dir.text().strip()
            if not out_dir_text:
                return item.image_path.with_suffix(".json")
        if not out_dir_text:
            return None
        return Path(out_dir_text) / f"{item.stem}.json"

    def _load_annotation_for_item(
        self, item: FolderItem, output_path: Path | None, image_size: tuple[int, int]
    ) -> dict:
        if output_path is not None and output_path.exists():
            data = load_json(output_path)
            if item.source_json_path is not None and item.source_json_path.exists():
                try:
                    source_data = load_json(item.source_json_path)
                except Exception:
                    source_data = None
                if isinstance(data, dict) and isinstance(source_data, dict):
                    return _merge_annotation_for_editor(data, source_data, item, image_size)

            return _normalize_editor_annotation(data, item, image_size)

        if item.source_json_path is not None and item.source_json_path.exists():
            data = load_json(item.source_json_path)
            if isinstance(data, dict) and "points" not in data and isinstance(data.get("shapes"), list):
                return convert_labelme_json_to_base(item.source_json_path, item.image_path)
            return _normalize_editor_annotation(data, item, image_size)

        return make_empty_master_annotation(str(item.image_path), image_size[0], image_size[1], item.stem)

    def _clear_current_item(self):
        self.current_index = -1
        self.current_document = None
        self.current_annotation = None
        self.current_output_path = None
        self._has_unsaved_changes = False
        self.canvas.set_image(None)
        self.file_list.blockSignals(True)
        self.file_list.setCurrentRow(-1)
        self.file_list.blockSignals(False)
        self.lbl_current_name.setText("-")
        self.lbl_index.setText(f"0 / {len(self.folder_items)}")
        self.save_state.mark_pristine()

    def jump_to_index(self, index: int):
        if not self.folder_items or self._load_worker is not None:
            return
        index = int(np.clip(index, 0, len(self.folder_items) - 1))
        if self.current_index == index and self.current_annotation is not None:
            return
        self.save_current_annotation(silent=True)
        self._clear_current_item()
        item = self.folder_items[index]
        output_path = self._build_output_path(item)
        images = self._images
        load_annotation = self._load_annotation_for_item
        self.status_label.setText("加载中...")
        self._set_loading(True)

        class _LoadWorker(QThread):
            def __init__(self, parent):
                super().__init__(parent)
                self.item = item
                self.index = index
                self.output_path = output_path
                self.result = None
                self.error = ""

            def run(self):
                try:
                    image = images.get(item.image_path)
                    if image is None:
                        raise FileNotFoundError(f"无法读取图片: {item.image_path}")
                    # Reuse the decoded size; images without a label used to be decoded twice.
                    annotation = load_annotation(item, output_path, (image.shape[1], image.shape[0]))
                    document = build_editor_document_from_payload(annotation, image_path=item.image_path)
                    points, edges = extract_editor_state_from_document(document)
                    self.result = image, annotation, document, points, edges
                except Exception as exc:
                    self.error = str(exc)

        worker = _LoadWorker(self)
        worker.finished.connect(self._finish_item_load)
        self._load_worker = worker
        worker.start()

    def _finish_item_load(self):
        worker = self._load_worker
        self._load_worker = None
        worker.deleteLater()
        if worker.result is None:
            self._set_loading(False)
            self.status_label.setText("加载失败")
            QMessageBox.critical(self, "加载失败", worker.error)
            return

        image, annotation, document, points, edges = worker.result
        item, index = worker.item, worker.index
        self.current_index = index
        self.current_annotation = annotation
        self.current_document = document
        self.current_output_path = worker.output_path
        self.file_list.blockSignals(True)
        self.file_list.setCurrentRow(index)
        self.file_list.blockSignals(False)
        self.canvas.set_image(image, image_path=str(item.image_path))
        self._images.prefetch(neighbours([entry.image_path for entry in self.folder_items], index))
        self.canvas.set_points(points)
        self.canvas.set_edges(edges)
        self.lbl_current_name.setText(item.image_path.name)
        self.lbl_index.setText(f"{index + 1} / {len(self.folder_items)}")
        self._apply_mode_status_style(self.canvas.mode)
        self.save_state.mark_pristine("已加载，未修改")
        self._set_loading(False)

    def reload_current_item(self):
        if self.current_index < 0 or not self.folder_items:
            return
        current = self.current_index
        self._clear_current_item()
        self.jump_to_index(current)

    def _on_point_selection_changed(self, point):
        if point is None:
            self.lbl_selected.setText("-")
            return
        self.lbl_selected.setText(f"{point['id']} ({point['x']:.1f}, {point['y']:.1f})")

    def _on_pending_changed(self, point_id):
        self.lbl_pending.setText("-" if point_id is None else str(point_id))

    def _build_current_annotation_payload(self) -> Optional[dict]:
        if self.current_annotation is None or not 0 <= self.current_index < len(self.folder_items):
            return None
        item = self.folder_items[self.current_index]
        image = self.canvas.image_bgr
        if image is None:
            return None
        graph_payload = build_editor_payload_from_state(
            image_path=item.image_path,
            width=int(image.shape[1]),
            height=int(image.shape[0]),
            sample_id=item.stem,
            points=self.canvas.points,
            edges=self.canvas.edges,
            origin_json=str(item.source_json_path) if item.source_json_path is not None else None,
        )
        payload = graph_payload | self.current_annotation
        payload["points"] = graph_payload["points"]
        payload["edges"] = graph_payload["edges"]
        metadata = graph_payload["metadata"] | payload["metadata"]
        metadata["point_count"] = len(payload["points"])
        metadata["edge_count"] = len(payload["edges"])
        payload["metadata"] = metadata
        return payload

    def save_current_annotation(self, silent: bool = True):
        if self.current_index < 0 or self.current_annotation is None:
            return False
        output_path = self._build_output_path(self.folder_items[self.current_index])
        if output_path is None:
            self.save_state.mark_dirty("未保存：请先选择输出目录")
            if not silent:
                QMessageBox.warning(self, "提示", "请先选择输出文件夹。")
            return False
        payload = self._build_current_annotation_payload()
        if payload is None:
            return False
        self.save_state.mark_saving(auto=silent)
        try:
            save_json(output_path, payload)
        except Exception as exc:
            self.save_state.mark_error(f"保存失败：{exc}")
            if not silent:
                QMessageBox.critical(self, "保存失败", str(exc))
            return False
        self.current_annotation = payload
        self.current_document = build_editor_document_from_payload(
            payload,
            image_path=self.folder_items[self.current_index].image_path,
        )
        self.current_output_path = output_path
        self._has_unsaved_changes = False
        self.save_state.mark_saved(output_path, auto=silent)
        if not silent:
            self._set_status_message(f"已保存: {output_path}")
        return True

    def _auto_save_current(self):
        if self.check_overwrite_source.isChecked() or self.edit_output_dir.text().strip():
            self.save_current_annotation(silent=True)

    def _zoom_by(self, delta: float) -> None:
        self.canvas.change_zoom(delta)
        self.status_label.setText(f"当前缩放: {self.canvas.scale:.2f}x")

    def _bind_shortcuts(self) -> None:
        bind_page_shortcuts(self, {
            Qt.Key_A: lambda: self.jump_to_index(self.current_index - 1),
            Qt.Key_D: lambda: self.jump_to_index(self.current_index + 1),
            Qt.Key_S: lambda: self.save_current_annotation(silent=False),
            Qt.Key_H: self.btn_toggle_overlay.toggle,
            Qt.Key_Plus: lambda: self._zoom_by(+0.5),
            Qt.Key_Equal: lambda: self._zoom_by(+0.5),
            Qt.Key_Minus: lambda: self._zoom_by(-0.5),
        })

    def _set_loading(self, loading: bool) -> None:
        """Disable input while an image loads, then hand focus back.

        Disabling the editor drops keyboard focus; without restoring it the
        next A/D would land on the main window and do nothing.
        """
        if loading:
            focused = QApplication.focusWidget()
            self._focus_before_load = focused if focused is not None and self.isAncestorOf(focused) else None
            self.setEnabled(False)
            return
        self.setEnabled(True)
        target = getattr(self, "_focus_before_load", None) or self.canvas
        target.setFocus(Qt.FocusReason.OtherFocusReason)

    def shutdown(self) -> None:
        worker = getattr(self, "_load_worker", None)
        if worker is None or not worker.isRunning():
            return
        worker.requestInterruption()
        worker.wait()
