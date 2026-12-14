"""One serial I/O owner per device. The UI schedules reads and never touches the socket."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from queue import Queue, Empty
import sqlite3
from threading import Event
from time import monotonic
from typing import Protocol

from PySide6.QtCore import QThread, Signal

from .core import Device, Point, WritePlan, plan_write, poll_plan
from .modbus_tcp import DeviceError, ModbusTcp
from .simulator import Simulator
from .storage import WriteJournal


class Driver(Protocol):
    def connect(self) -> None: ...
    def close(self) -> None: ...
    def read(self, area: str, start: int, count: int) -> tuple[int, ...]: ...
    def write(self, area: str, start: int, values: tuple[int, ...]) -> None: ...


@dataclass(frozen=True, slots=True)
class Sample:
    raw: tuple[int, ...]
    value: str
    timestamp: str
    received: float
    error: str = ""


@dataclass(frozen=True, slots=True)
class Read:
    points: tuple[Point, ...]
    browse: bool = False
    trace: bool = False


@dataclass(frozen=True, slots=True)
class Write:
    plan: WritePlan
    points: tuple[Point, ...]
    grants: frozenset[Point]
    expires: float
    trace: bool = False


@dataclass(frozen=True, slots=True)
class Batch:
    request: Read
    samples: tuple[Sample, ...]
    blocks: int
    elapsed_ms: float


@dataclass(frozen=True, slots=True)
class Receipt:
    message: str
    success: bool = False
    sample: Sample | None = None
    lost: bool = False
    needs_review: bool = False


def _sample(point: Point, raw: tuple[int, ...], error: str = "") -> Sample:
    value = ""
    if not error:
        try:
            value = point.value(raw)
        except ValueError as exc:
            error = str(exc)
    return Sample(raw, value, datetime.now().isoformat(sep=" ", timespec="milliseconds"), monotonic(), error)


def read_batch(driver: Driver, request: Read, stop: Event) -> Batch | None:
    started = monotonic()
    points = request.points
    samples = {}
    blocks = poll_plan(points)
    for block in blocks:
        if stop.is_set():
            return None
        try:
            values = driver.read(block.area, block.start, block.count)
        except DeviceError as exc:
            for i in block.indices:
                samples[i] = _sample(points[i], (), str(exc))
            continue
        for i in block.indices:
            point = points[i]
            offset = point.address.start - block.start
            samples[i] = _sample(point, values[offset : offset + point.size])
    return Batch(request, tuple(samples[i] for i in range(len(points))), len(blocks), (monotonic() - started) * 1000)


def _write_once(driver: Driver, request: Write, stop: Event) -> Receipt:
    plan = request.plan
    p, a = plan.point, plan.point.address
    stage = "写前复读"
    try:
        raw = driver.read(a.area, a.start, p.size)
        if raw != plan.before:
            return Receipt("当前值已变，未写入。请重新核对", sample=_sample(p, raw))
        if stop.is_set() or monotonic() >= request.expires:
            return Receipt("授权已过期或连接已取消，未写入")
        stage = "写入"
        driver.write(a.area, a.start, plan.after)
        stage = "写后回读"
        actual = driver.read(a.area, a.start, p.size)
    except (DeviceError, OSError) as exc:
        if stage == "写前复读":
            return Receipt(f"{stage}失败，未写入。{exc}", lost=isinstance(exc, OSError))
        if stage == "写入" and isinstance(exc, DeviceError) and exc.code in (1, 2, 3, 6):
            return Receipt(f"设备拒绝写入，未重发。{exc}")
        return Receipt(
            f"{stage}失败，结果未知，请复核，未重发。{exc}", lost=isinstance(exc, OSError), needs_review=True
        )
    sample = _sample(p, actual)
    if actual != plan.after:
        return Receipt(
            f"已收到写响应，但回读不一致，实测 {sample.value!r} {sample.error}".strip(),
            sample=sample,
            needs_review=True,
        )
    return Receipt(f"{a.text} 已写入，回读一致 · {sample.value!r}", True, sample)


def write_verified(driver: Driver, device: Device, request: Write, journal: WriteJournal, stop: Event) -> Receipt:
    """Keep the authorization bound to this device, point, typed value and deadline."""
    plan, point = request.plan, request.plan.point
    if stop.is_set() or monotonic() >= request.expires:
        return Receipt("写入已取消或过期")
    if device != plan.device or point not in request.grants:
        return Receipt("设备或调试点许可与确认内容不符，未写入")
    try:
        # Check address translation, overlap, type, width and encoded data at the I/O boundary.
        expected = plan_write(device, request.points, point, plan.before, point.value(plan.after))
    except ValueError as exc:
        return Receipt(f"写入内容无效，未写入。{exc}")
    if expected != plan:
        return Receipt("设备或点表与确认内容不符，未写入")
    try:
        key = journal.begin(plan)
    except (OSError, sqlite3.Error) as exc:
        return Receipt(f"无法保存写入记录，未写入。{exc}")
    result = _write_once(driver, request, stop)
    try:
        journal.complete(key, result.message, result.sample.raw if result.sample else None)
    except (OSError, sqlite3.Error) as exc:
        return Receipt(f"{result.message}。记录更新失败，{exc}", False, result.sample, result.lost, needs_review=True)
    return result


class Session(QThread):
    connected = Signal()
    completed = Signal(object, object)  # Batch | Receipt, bounded packet trace
    failed = Signal(str, object)

    def __init__(self, device: Device, journal_path: Path, parent=None):
        super().__init__(parent)
        self.device = device
        self.journal = WriteJournal(journal_path)
        self._commands: Queue[Read | Write | None] = Queue(maxsize=1)
        self._stop = Event()
        self._frames = deque(maxlen=100)
        self.error = ""

    def submit(self, request: Read | Write) -> None:
        # The controller allows a single outstanding command, including the in-flight one.
        self._commands.put_nowait(request)

    def stop(self) -> None:
        self._stop.set()
        try:
            self._commands.get_nowait()
        except Empty:
            pass
        self._commands.put_nowait(None)

    def _trace(self, direction: str, frame: bytes) -> None:
        if self._tracing:
            stamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
            self._frames.append(f"{stamp} {direction}  {frame.hex(' ').upper()}")

    def run(self) -> None:
        d = self.device
        driver: Driver = Simulator() if d.simulated else ModbusTcp(d.host, d.port, d.unit, trace=self._trace)
        try:
            driver.connect()
            self.connected.emit()
            while not self._stop.is_set():
                request = self._commands.get()
                if request is None or self._stop.is_set():
                    break
                self._tracing = request.trace
                self._frames.clear()
                if isinstance(request, Read):
                    batch = read_batch(driver, request, self._stop)
                    if batch is not None:
                        self.completed.emit(batch, tuple(self._frames))
                else:
                    receipt = write_verified(driver, d, request, self.journal, self._stop)
                    self.completed.emit(receipt, tuple(self._frames))
                    if receipt.lost:
                        self.error = receipt.message
                        break
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
            self.failed.emit(self.error, tuple(self._frames))
        finally:
            driver.close()
