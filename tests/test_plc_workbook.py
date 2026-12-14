import pytest
from openpyxl import Workbook, load_workbook

from apps.plc_debug.core import watch_list
from apps.plc_debug.simulator import demo_points
from apps.plc_debug.workbook import export_rows, import_rows


def test_excel_round_trip_preserves_text_without_grants(tmp_path):
    path = tmp_path / "点表.xlsx"
    rows = [p.row() for p in demo_points()]
    rows[0]["note"] = "=1+1"
    export_rows(path, rows)
    assert import_rows(path) == rows
    wb = load_workbook(path)
    assert wb.active["G2"].data_type == "s"
    wb.close()
    before = path.read_bytes()
    with pytest.raises(ValueError):
        export_rows(path, [dict(address="D1", kind="INT16", write="yes")])
    assert path.read_bytes() == before


def test_optional_headers_and_reordered_columns(tmp_path):
    path = tmp_path / "demo.xlsx"
    wb = Workbook()
    wb.active.append(["类型", "字符串字数", "地址"])
    wb.active.append(["UTF8", 6, "D100"])
    wb.save(path)
    wb.close()
    (point,) = watch_list("xd3", import_rows(path))
    assert point.size == 6 and point.address.start == 100


@pytest.mark.parametrize(
    "header,field",
    [
        (["类型", "地址"], "=1+1"),
        (["地址", "类型", "类型"], "D2"),
        (["地址", "类型", "写入"], "D2"),
        (["地址", "类型"], None),
        (["地址", "类型"], "x" * 129),
    ],
)
def test_malformed_sheet_rejected(tmp_path, header, field):
    path = tmp_path / "bad.xlsx"
    wb = Workbook()
    wb.active.append(header)
    wb.active.append([field, "INT16"])
    wb.save(path)
    wb.close()
    with pytest.raises(ValueError):
        import_rows(path)
