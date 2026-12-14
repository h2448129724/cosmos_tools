from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path
from .core import MAX_POINTS

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

COLUMNS = (
    ("address", "地址"),
    ("name", "名称"),
    ("kind", "类型"),
    ("order", "字序"),
    ("words", "字符串字数"),
    ("group", "分组"),
    ("note", "备注"),
)
_LABELS = {zh: key for key, zh in COLUMNS}
_KEYS = {key for key, _zh in COLUMNS}
_REQ, _WIDTHS = ("地址", "类型"), (30, 18, 14, 12, 18, 16, 36)
_CAP = 128
_BAD = {"f", "e", "str"}


def _path(path: Path) -> Path:
    path = Path(path)
    if path.suffix.lower() != ".xlsx":
        raise ValueError("仅支持 .xlsx 文件")
    return path


def _norm(raw, row: int, col, required: bool = False) -> str:
    where = f"第{row}行「{col}」" if isinstance(col, str) else f"第{row}行第{col}列"
    if hasattr(raw, "data_type"):
        if raw.data_type in _BAD:
            raise ValueError(f"{where}：含有公式或错误值")
        raw = "" if raw.value is None else raw.value
        if type(raw) in (int, float):
            raw = str(raw)
    if not isinstance(raw, str):
        raise ValueError(f"{where}：必须为文本")
    if len(raw) > _CAP:
        raise ValueError(f"{where}：超过128个字符")
    text = raw.strip()
    if required and not text:
        raise ValueError(f"{where}：不能为空")
    return text


def export_rows(path: Path, rows: Sequence[dict[str, str]]) -> None:
    path = _path(path)
    if len(rows) > MAX_POINTS:
        raise ValueError(f"数据行不能超过 {MAX_POINTS} 行")
    wb = Workbook()
    tmp = tempfile.NamedTemporaryFile(suffix=".xlsx", dir=path.parent, delete=False)
    tmp.close()
    try:
        ws = wb.active
        ws.title = "PLC 点表"
        font = Font(bold=True, color="FFFFFF", size=12)
        fill = PatternFill("solid", fgColor="1F4E79")
        align = Alignment(horizontal="center", vertical="center")
        for i, (_k, zh) in enumerate(COLUMNS, 1):
            cell = ws.cell(1, i, zh)
            cell.font, cell.fill, cell.alignment = font, fill, align
            ws.column_dimensions[get_column_letter(i)].width = _WIDTHS[i - 1]
        for n, row in enumerate(rows, 2):
            bad = next((k for k in row if k not in _KEYS), None) if isinstance(row, dict) else ""
            if not isinstance(row, dict) or bad is not None:
                raise ValueError(f"第{n}行：" + (f"含有未知字段「{bad}」" if bad else "格式无效"))
            for c, (key, zh) in enumerate(COLUMNS, 1):
                cell = ws.cell(n, c)
                cell.value = _norm(row.get(key, ""), n, zh, zh in _REQ)
                cell.data_type = "s"
                cell.number_format = "@"
        end = get_column_letter(len(COLUMNS))
        ws.freeze_panes, ws.row_dimensions[1].height = "A2", 22
        ws.auto_filter.ref = f"A1:{end}{len(rows) + 1}"
        wb.save(tmp.name)
        Path(tmp.name).replace(path)
    finally:
        wb.close()
        Path(tmp.name).unlink(missing_ok=True)


def import_rows(path: Path) -> list[dict[str, str]]:
    wb = load_workbook(_path(path), read_only=True, data_only=False, keep_links=False)
    try:
        ws = wb.active
        if ws is None or not hasattr(ws, "reset_dimensions"):
            raise ValueError("缺少活动工作表")
        ws.reset_dimensions()
        # Do not rely on the dimension metadata supplied by third-party spreadsheets.
        header = {}
        result = []
        for r, cells in enumerate(ws.iter_rows(), 1):
            if r > MAX_POINTS + 1 or len(cells) > 32:
                raise ValueError(f"点表最多 {MAX_POINTS} 行数据，32 列")
            fields = {}
            for c, cell in enumerate(cells, 1):
                value = _norm(cell, r, c)
                if not value:
                    continue
                if r == 1:
                    if value not in _LABELS or value in header.values():
                        raise ValueError(f"第 {c} 列表头重复或无法识别「{value}」")
                    header[c] = value
                elif c not in header:
                    raise ValueError(f"第 {c} 列缺少表头")
                else:
                    fields[_LABELS[header[c]]] = value
            if r == 1:
                if not all(name in header.values() for name in _REQ):
                    raise ValueError("首行应包含「地址」和「类型」")
            elif fields:
                if not fields.get("address") or not fields.get("kind"):
                    raise ValueError(f"第 {r} 行缺少地址或类型")
                result.append({key: fields.get(key, "") for key, _ in COLUMNS})
        if not result:
            raise ValueError("点表没有有效数据")
        return result
    finally:
        wb.close()
