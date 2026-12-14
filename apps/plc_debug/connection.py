"""Qt session lifecycle, read-only reconnects and task-center reporting."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QObject, QTimer, Signal, Slot

from cosmos_toolbox.task_center import TaskCenter, TaskStatus
from .core import Device
from .session import Session, Read, Write, Receipt


class Connection(QObject):
    state_changed = Signal(str, str)  # status text, semantic tone
    message = Signal(str)
    reply = Signal(object, object)
    packets = Signal(object)
    ready = Signal()

    def __init__(self, journal_path: Path, center: TaskCenter | None, parent):
        super().__init__(parent)
        self.path = journal_path
        self.center = center
        self.device: Device | None = None
        self.worker: Session | None = None
        self.pending: Read | Write | None = None
        self._deferred: Read | None = None
        self.online = False
        self.retry = QTimer(self)
        self.retry.setSingleShot(True)
        self.retry.timeout.connect(self._start)
        self.auto_retry = False
        self.stopping = False
        self._retries = 0
        self._task_id = ""

    def start(self, device: Device, retry: bool) -> None:
        if self.device:
            return
        self.device = device
        self.stopping = False
        self.auto_retry = retry and not device.simulated
        self._retries = 0
        self._task_id = "plc-" + uuid4().hex[:12]
        if self.center:
            self.center.start(self._task_id, "PLC 监视 · " + device.label, "field.plc", cancel=self.stop)
        self._start()

    def _start(self):
        if self.device is None or self.stopping:
            return
        worker = Session(self.device, self.path, self)
        self.worker = worker
        worker.connected.connect(self._connected)
        worker.completed.connect(self._completed)
        worker.failed.connect(self._failed)
        worker.finished.connect(self._finished)
        self.state_changed.emit("连接中", "running")
        self._log("正在连接 " + self.device.label)
        worker.start()

    def _log(self, text: str):
        self.message.emit(text)
        if self.center:
            self.center.log(self._task_id, text)

    @Slot()
    def _connected(self):
        if self.stopping or self.sender() is not self.worker:
            return
        self.online = True
        self.state_changed.emit("模拟在线" if self.device.simulated else "TCP 已连接", "success")
        self._log("连接已建立，写入已锁定")
        self.ready.emit()

    def submit(self, request: Read | Write, *, manual: bool = False) -> bool:
        if not self.online or self.worker is None or not self.worker.isRunning():
            return False
        if self.pending is not None:
            # A manual read gets the next slot ahead of periodic polling. Never queue writes.
            if manual and isinstance(request, Read) and self._deferred is None:
                self._deferred = request
                return True
            return False
        self.pending = request
        self.worker.submit(request)
        return True

    @Slot(object, object)
    def _completed(self, result, frames):
        if self.sender() is not self.worker:
            return
        request = self.pending
        self.pending = None
        if isinstance(result, Receipt):
            self._log(result.message)
            if result.lost:
                self.online = False
        elif not self.stopping:
            self._retries = 0
        if frames:
            self.packets.emit(frames)
        if not self.stopping or isinstance(result, Receipt):
            self.reply.emit(request, result)
        if self._deferred is not None:
            request, self._deferred = self._deferred, None
            self.submit(request)

    @Slot(str, object)
    def _failed(self, error, frames):
        if self.sender() is self.worker and not self.stopping:
            self.online = False
            if frames:
                self.packets.emit(frames)
            self._log(error)

    @Slot()
    def _finished(self):
        worker = self.worker
        if worker is None or worker is not self.sender():
            return
        self._release(worker)
        if worker.error and self.auto_retry and not self.stopping and self._retries < 3:
            delay = 2**self._retries
            self._retries += 1
            self.state_changed.emit(f"已断线 · {delay} 秒后重连", "warning")
            self.retry.start(delay * 1000)
            return
        self._end(worker.error)

    def _release(self, worker):
        self.online = False
        self.pending = None
        self._deferred = None
        self.worker = None
        worker.deleteLater()

    def _end(self, error=""):
        failed = bool(error and not self.stopping)
        self.device = None
        self.stopping = False
        self.state_changed.emit("连接异常" if failed else "未连接", "danger" if failed else "neutral")
        self._log(f"会话结束，{error}" if failed else "已断开连接")
        if self.center:
            self.center.finish(self._task_id, TaskStatus.FAILED if failed else TaskStatus.STOPPED)

    @Slot()
    def stop(self):
        if self.device is None or self.stopping:
            return
        self.stopping = True
        self.retry.stop()
        self.online = False
        if self.worker is None:
            self._end()
            return
        self.worker.stop()
        self.state_changed.emit("正在断开", "neutral")

    def shutdown(self):
        self.stop()
        worker = self.worker
        if worker is not None:
            worker.wait()
            self._release(worker)
            self._end()
