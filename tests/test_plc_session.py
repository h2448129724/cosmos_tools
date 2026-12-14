from dataclasses import replace
from threading import Event
from time import monotonic

import pytest

from apps.plc_debug.core import Device, make_point, plan_write
from apps.plc_debug.modbus_tcp import DeviceError, ModbusTcp
from apps.plc_debug.session import Read, Write, read_batch, write_verified
from apps.plc_debug.storage import WriteJournal
from plc_peer import Peer


@pytest.fixture
def bench():
    with Peer() as peer:
        trace = []
        client = ModbusTcp("127.0.0.1", peer.port, 7, timeout=0.5, trace=lambda d, b: trace.append((d, b)))
        client.connect()
        try:
            yield peer, client, trace
        finally:
            client.close()


def test_fragmented_frames_and_exact_writes(bench):
    peer, client, trace = bench
    peer.fragment = True
    assert client.read("C", 3, 9) == (0, 0, 0, 0, 1, 0, 0, 1, 0)
    assert client.read("DI", 10, 1) == (1,)
    assert client.read("HR", 10, 2) == (0x1234, 0x89AB)
    assert client.read("IR", 11, 1) == (0x89AB,)
    client.write("C", 11, (1,))
    client.write("HR", 10, (99,))
    client.write("HR", 0, (0x1234, 0xABCD))
    assert peer.requests == [
        bytes.fromhex(raw)
        for raw in (
            "07 01 0003 0009",
            "07 02 000a 0001",
            "07 03 000a 0002",
            "07 04 000b 0001",
            "07 05 000b ff00",
            "07 06 000a 0063",
            "07 10 0000 0002 04 1234 abcd",
        )
    ]
    assert trace[0] == ("TX", bytes.fromhex("0000 0000 0006 07 01 0003 0009"))
    assert trace[1] == ("RX", bytes.fromhex("0000 0000 0005 07 01 02 9000"))
    assert trace[-1] == ("RX", bytes.fromhex("0006 0000 0006 07 10 0000 0002"))
    assert len(trace) == 14


def test_illegal_requests_never_hit_wire(bench):
    peer, client, _ = bench
    for args in (("DI", 0, 2001), ("HR", 0, 126), ("HR", 65535, 2), ("C", 0, 0)):
        with pytest.raises(ValueError):
            client.read(*args)
    for args in (("DI", 0, (1,)), ("IR", 0, (1,)), ("C", 0, (1, 0)), ("HR", 0, (-1,)), ("HR", 0, (1,) * 124)):
        with pytest.raises(ValueError):
            client.write(*args)
    assert not peer.requests


@pytest.mark.parametrize("byte", [0, 3, 4, 6, 7, 8])
def test_invalid_response_closes_socket(bench, byte):
    peer, client, _ = bench
    peer.transform = lambda raw: raw[:byte] + bytes([raw[byte] ^ 1]) + raw[byte + 1 :]
    with pytest.raises(OSError):
        client.read("HR", 10, 1)
    with pytest.raises(OSError, match="未连接"):
        client.read("HR", 10, 1)
    assert len(peer.requests) == 1


def test_protocol_exception_isolated_to_bad_block(bench):
    peer, client, _ = bench
    peer.transform = lambda raw: raw[:4] + bytes.fromhex("0003 07 83 02") if len(peer.requests) == 1 else raw
    pts = tuple(make_point("xd5", dict(address=k, kind="UINT16")) for k in ("D10", "D110", "D11"))
    batch = read_batch(client, Read(pts), Event())
    assert batch.blocks == 2
    assert batch.samples[1].value == "12"
    assert all("0x02" in batch.samples[i].error for i in (0, 2))
    assert peer.connections == 1
    peer.transform = lambda raw: raw[:4] + bytes.fromhex("0003 07 83 06")
    with pytest.raises(DeviceError) as exc:
        client.read("HR", 0, 2)
    assert exc.value.code == 6


@pytest.mark.parametrize(
    "mode", ["ok", "changed", "mismatch", "timeout", "rejected", "lost", "echo", "expired", "other_device", "stopped"]
)
def test_preflight_and_verified_write_once(bench, tmp_path, mode):
    peer, client, _ = bench
    device = Device("xd5", "127.0.0.1", peer.port, 7)
    p = make_point("xd5", dict(address="D110", kind="UINT16"))
    plan = plan_write(device, (p,), p, (12,), "34")
    stop = Event()
    if mode == "changed":
        peer.registers[110] = 16
    if mode == "other_device":
        device = Device("xd5", "127.0.0.1", peer.port, 8)
    if mode == "stopped":
        stop.set()

    def adapt(raw):
        if raw[7] == 6:
            if mode == "timeout":
                return b""
            if mode == "rejected":
                return raw[:4] + bytes.fromhex("0003 07 86 03")
            if mode == "echo":
                return raw[:-1] + b"\x00"
            if mode == "mismatch":
                peer.registers[110] = 55
        if mode == "lost" and len(peer.requests) == 3:
            return None
        return raw

    peer.transform = adapt
    journal = WriteJournal(tmp_path / "history.sqlite")
    cmd = Write(plan, (p,), frozenset({p}), monotonic() + (-1 if mode == "expired" else 3))
    result = write_verified(client, device, cmd, journal, stop)
    assert result.success == (mode == "ok")
    assert result.lost == (mode in ("timeout", "echo", "lost"))
    assert result.needs_review == (mode in ("mismatch", "timeout", "echo", "lost"))
    if mode in ("expired", "other_device", "stopped"):
        assert peer.requests == []
        return
    assert sum(q[1] == 6 for q in peer.requests) == (0 if mode == "changed" else 1)
    assert result.message in journal.recent()[0]
    if mode == "ok":
        assert result.sample.raw == (34,) and len(peer.requests) == 3
    if mode == "mismatch":
        assert "不一致" in result.message
    if mode in ("lost", "timeout", "echo"):
        assert "结果未知" in result.message
    if mode == "rejected":
        assert "设备拒绝" in result.message


def test_worker_revalidates_grant_layout_and_record_before_any_request(bench, tmp_path):
    peer, client, _ = bench
    device = Device("xd5", "127.0.0.1", peer.port, 7)
    p = make_point("xd5", dict(address="D110", kind="UINT16"))
    plan = plan_write(device, (p,), p, (12,), "34")
    cmd = Write(plan, (p,), frozenset({p}), monotonic() + 5)
    altered = replace(p, address=replace(p.address, start=108))
    journal = WriteJournal(tmp_path / "journal.sqlite")
    for request in (
        replace(cmd, grants=frozenset()),
        replace(cmd, points=()),
        replace(cmd, plan=replace(plan, after=(34, 35))),
        replace(cmd, plan=replace(plan, point=altered), grants=frozenset({altered}), points=(altered,)),
    ):
        assert not write_verified(client, device, request, journal, Event()).success
    assert journal.recent() == []
    result = write_verified(client, device, cmd, WriteJournal(tmp_path), Event())
    assert not result.success and "无法保存" in result.message
    assert not peer.requests


def test_cancellation_during_preflight_prevents_send(bench, tmp_path):
    peer, client, _ = bench
    stop = Event()
    peer.transform = lambda raw: stop.set() or raw
    device = Device("xd5", "127.0.0.1", peer.port, 7)
    p = make_point("xd5", dict(address="D110", kind="UINT16"))
    plan = plan_write(device, (p,), p, (12,), "34")
    cmd = Write(plan, (p,), frozenset({p}), monotonic() + 5)
    result = write_verified(client, device, cmd, WriteJournal(tmp_path / "journal.sqlite"), stop)
    assert not result.success and "未写入" in result.message
    assert [q[1] for q in peer.requests] == [3]
