"""Synchronous Modbus TCP client. One request in flight, no implicit retry."""

from __future__ import annotations

import socket
import struct
import time

from .core import Device

_EXC = {
    1: "非法功能",
    2: "非法数据地址",
    3: "非法数据值",
    4: "从站设备故障",
    5: "确认",
    6: "从站设备忙",
    8: "存储奇偶性差错",
    10: "网关路径不可用",
    11: "网关目标设备响应失败",
}
_READ = {"C": (1, True, 2000), "DI": (2, True, 2000), "HR": (3, False, 125), "IR": (4, False, 125)}


class DeviceError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(f"Modbus 异常 0x{code:02X} · {message}")
        self.code = code
        self.message = message


def _span(start: int, count: int) -> None:
    if type(start) is not int or not 0 <= start <= 65535 or start + count - 1 > 65535:
        raise ValueError("地址超出范围")


class ModbusTcp:
    def __init__(self, host: str, port: int, unit: int, timeout: float = 1.5, trace=None):
        self.host = Device("modbus", host, port, unit).host
        if type(timeout) not in (int, float) or not 0 < timeout < float("inf"):
            raise ValueError("超时必须为正数")
        if trace is not None and not callable(trace):
            raise ValueError("trace 必须可调用")
        self.port, self.unit, self.timeout, self.trace = port, unit, float(timeout), trace
        self._sock, self._tid = None, 0

    def connect(self) -> None:
        if self._sock is not None:
            return
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(self.timeout)
            sock.connect((self.host, self.port))
        except OSError as exc:
            sock.close()
            raise OSError(f"连接失败，{exc}") from exc
        self._sock = sock

    def close(self) -> None:
        sock, self._sock = self._sock, None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    def read(self, area: str, start: int, count: int) -> tuple[int, ...]:
        spec = _READ.get(area)
        if spec is None:
            raise ValueError("区域无效")
        fc, bits, limit = spec
        if type(count) is not int or not 1 <= count <= limit:
            raise ValueError("数量超出范围")
        _span(start, count)
        payload = self._exchange(struct.pack(">BHH", fc, start, count))
        if bits:
            return tuple((payload[i >> 3] >> (i & 7)) & 1 for i in range(count))
        return struct.unpack(f">{count}H", payload)

    def write(self, area: str, start: int, values: tuple[int, ...]) -> None:
        if type(values) is not tuple:
            raise ValueError("写入参数无效")
        n = len(values)
        if area == "C":
            if n != 1:
                raise ValueError("线圈仅支持单点写入")
            if type(values[0]) is not int or values[0] not in (0, 1):
                raise ValueError("线圈值必须为 0 或 1")
            _span(start, 1)
            pdu = struct.pack(">BHH", 5, start, 0xFF00 if values[0] else 0)
        elif area == "HR":
            if not 1 <= n <= 123:
                raise ValueError("数量超出范围")
            if any(type(v) is not int or v < 0 or v > 65535 for v in values):
                raise ValueError("寄存器值超出范围")
            _span(start, n)
            if n == 1:
                pdu = struct.pack(">BHH", 6, start, values[0])
            else:
                blob = struct.pack(f">{n}H", *values)
                pdu = struct.pack(">BHHB", 16, start, n, n * 2) + blob
        else:
            raise ValueError("不支持该区域写入")
        self._exchange(pdu)

    def _exchange(self, pdu: bytes) -> bytes:
        sock = self._sock
        if sock is None:
            raise OSError("未连接")
        tid = self._tid
        self._tid = (tid + 1) & 0xFFFF
        adu = struct.pack(">HHHB", tid, 0, len(pdu) + 1, self.unit) + pdu
        deadline = time.monotonic() + self.timeout
        if self.trace is not None:
            self.trace("TX", adu)
        try:
            self._io(sock, deadline, lambda: sock.sendall(adu))
            resp = self._recv_frame(sock, deadline)
        except OSError:
            self.close()
            raise
        if self.trace is not None:
            self.trace("RX", resp)
        try:
            return self._parse(resp, tid, pdu)
        except OSError:
            self.close()
            raise

    def _io(self, sock: socket.socket, deadline: float, fn):
        left = deadline - time.monotonic()
        if left <= 0:
            raise OSError("响应超时")
        sock.settimeout(left)
        try:
            return fn()
        except TimeoutError:
            raise OSError("响应超时") from None
        except OSError as exc:
            raise OSError(f"传输失败，{exc}") from exc

    def _recv_exact(self, sock: socket.socket, n: int, deadline: float) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self._io(sock, deadline, lambda: sock.recv(n - len(buf)))
            if not chunk:
                raise OSError("连接已关闭")
            buf += chunk
        return bytes(buf)

    def _recv_frame(self, sock: socket.socket, deadline: float) -> bytes:
        hdr = self._recv_exact(sock, 6, deadline)
        length = struct.unpack_from(">H", hdr, 4)[0]
        if not 2 <= length <= 254:
            raise OSError("长度字段无效")
        return hdr + self._recv_exact(sock, length, deadline)

    def _parse(self, adu: bytes, tid: int, pdu: bytes) -> bytes:
        if len(adu) < 8:
            raise OSError("响应帧不完整")
        rtid, proto, length, unit, fc = struct.unpack(">HHHBB", adu[:8])
        rest = adu[8:]
        if rtid != tid:
            raise OSError("事务标识不匹配")
        if proto != 0:
            raise OSError("协议标识错误")
        if length != len(adu) - 6:
            raise OSError("长度字段无效")
        if unit != self.unit:
            raise OSError("站号不匹配")
        req = pdu[0]
        if fc == (req | 0x80):
            if len(rest) != 1:
                raise OSError("异常响应无效")
            raise DeviceError(rest[0], _EXC.get(rest[0], f"未知设备异常 {rest[0]}"))
        if fc != req:
            raise OSError("功能码不匹配")
        if req in (1, 2, 3, 4):
            count = struct.unpack_from(">H", pdu, 3)[0]
            expect = (count + 7) // 8 if req < 3 else count * 2
            if len(rest) != expect + 1 or rest[0] != expect:
                raise OSError("字节数不匹配")
            return rest[1:]
        echo = pdu[1:] if req in (5, 6) else pdu[1:5]
        if req in (5, 6, 16) and rest == echo:
            return rest
        raise OSError("写入回显不一致")
