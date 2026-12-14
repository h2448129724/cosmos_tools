import json
import pytest

from apps.plc_debug.core import (
    Device,
    make_point,
    consecutive,
    parse_address,
    plan_write,
    poll_plan,
    watch_list,
    write_allowed,
)
from apps.plc_debug.simulator import demo_points
from apps.plc_debug.storage import Profile, save_profile, load_profile, WriteJournal


@pytest.mark.parametrize(
    "native,area,offset",
    [
        ("M12", "C", 12),
        ("x10", "C", 20488),
        ("Y77", "C", 24639),
        ("D00007", "HR", 7),
        ("HM0", "C", 49408),
        ("HD1", "HR", 41089),
        ("SM0", "C", 36864),
        ("SD10", "HR", 28682),
        ("ID5", "HR", 20485),
        ("QD0", "HR", 24576),
    ],
)
def test_mapping(native, area, offset):
    for model in ("xd3", "xd5"):
        a = parse_address(model, native)
        assert (a.area, a.start) == (area, offset)
        assert parse_address(model, a.text) == a


def test_bounds_and_native_io():
    for key in ("X8", "Y100", "X10000", "D-1", "40001", "D20480", "HR10", "D1.1"):
        with pytest.raises(ValueError):
            parse_address("xd5", key)
    for key in ("D8000", "M8000", "HD1000", "HM960", "SD2048"):
        with pytest.raises(ValueError):
            parse_address("xd3", key)
        parse_address("xd5", key)
    for key in ("HR0", "IR1", "C65535", "DI0"):
        assert parse_address("modbus", key).text == key
    for key in ("40001", "M100", "HR65536"):
        with pytest.raises(ValueError):
            parse_address("modbus", key)
    with pytest.raises(ValueError):
        make_point("xd3", dict(address="D7999", kind="FLOAT32"))
    points = consecutive(make_point("xd3", dict(address="X7", kind="BOOL")), 3)
    assert [p.address.text for p in points] == ["X7", "X10", "X11"]
    assert not any(write_allowed(p, points) for p in points)


def test_no_ambiguous_tags_or_broadcasts():
    for host, unit in [("", 1), ("0.0.0.0", 1), ("255.255.255.255", 1), ("127.0.0.1", 0), ("::1", 2)]:
        with pytest.raises(ValueError):
            Device("xd3", host, unit=unit)
    with pytest.raises(ValueError, match="重复"):
        watch_list("xd5", [dict(address=key, kind="BOOL") for key in ("M001", "m1")])
    for address, kind in [("M3", "UINT16"), ("D1", "BOOL"), ("X0", "ASCII")]:
        with pytest.raises(ValueError):
            make_point("xd5", dict(address=address, kind=kind))


def test_coalesce_in_order_without_gaps_or_tearing():
    pts = consecutive(make_point("xd5", dict(address="D0", kind="UINT32")), 64)
    assert pts[1].address.text == "D2"
    assert pts[0].order == "CDAB"
    mixed = (pts[-1], *pts[:-1], make_point("xd5", dict(address="D130", kind="UINT16")))
    blocks = poll_plan(mixed)
    assert [(b.start, b.count) for b in blocks] == [(0, 124), (124, 4), (130, 1)]
    assert blocks[1].indices == (63, 0)
    assert len(poll_plan(demo_points())) == 4
    boundary = watch_list("xd5", [dict(address=key, kind="BOOL") for key in ("M20479", "X0")])
    assert len(poll_plan(boundary)) == 2


def test_write_eligibility_and_typed_plan():
    device = Device("xd5", "127.0.0.1")
    p = make_point("xd5", dict(address="D0", kind="FLOAT32"))
    overlap = make_point("xd5", dict(address="D1", kind="UINT16"))
    assert not write_allowed(p, (p, overlap))
    assert not write_allowed(overlap, (p, overlap))
    for key, kind in (("Y1", "BOOL"), ("HD0", "INT16"), ("SD0", "UINT16"), ("QD1", "INT16")):
        read_only = make_point("xd5", dict(address=key, kind=kind))
        with pytest.raises(ValueError):
            plan_write(device, (read_only,), read_only, (0,), "1")
    with pytest.raises(ValueError):
        plan_write(device, (p,), p, (0, 0), "0")
    plan = plan_write(device, (p,), p, (0, 0), "1.0")
    assert plan.after == (0, 0x3F80)
    assert "127.0.0.1:502" in plan.summary and "HR0" in plan.summary


def test_preset_and_journal_survive_restart(tmp_path):
    path = tmp_path / "台架.json"
    points = demo_points()
    profile = Profile(Device("xd5", "127.0.0.1", 1502, 2), points)
    save_profile(path, profile)
    assert load_profile(path) == profile
    raw = json.loads(path.read_text())
    assert not any("write" in field for row in raw["points"] for field in row)
    raw["points"][0]["address"] = "M99999"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        load_profile(path)
    journal = WriteJournal(tmp_path / "writes.sqlite")
    key = journal.begin(plan_write(profile.device, points, points[-1], (0,), "ON"))
    assert "结果未知" in journal.recent()[0]
    journal.complete(key, "回读一致", (1,))
    assert "回读一致" in WriteJournal(journal.path).recent()[0]
