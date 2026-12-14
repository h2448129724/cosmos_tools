"""Pure functions for typed values in consecutive 16-bit Modbus registers."""

import math
import re
import struct

KINDS = ("BOOL", "INT16", "UINT16", "INT32", "UINT32", "FLOAT32", "FLOAT64", "ASCII", "UTF8")
ORDERS = ("ABCD", "BADC", "CDAB", "DCBA")

__all__ = ["KINDS", "ORDERS", "width", "encode", "decode"]

_WIDTH = {
    "BOOL": 1,
    "INT16": 1,
    "UINT16": 1,
    "INT32": 2,
    "UINT32": 2,
    "FLOAT32": 2,
    "FLOAT64": 4,
}

_INT_LIMITS = {
    "INT16": (-32768, 32767),
    "UINT16": (0, 65535),
    "INT32": (-2147483648, 2147483647),
    "UINT32": (0, 4294967295),
}

_BOOL_ON = ("1", "on", "true")
_BOOL_OFF = ("0", "off", "false")


def width(kind: str, words: int = 1) -> int:
    if kind not in KINDS:
        raise ValueError(
            f"未知数据类型 {kind!r}，可选 BOOL、INT16、UINT16、INT32、UINT32、FLOAT32、FLOAT64、ASCII、UTF8"
        )
    if kind in ("ASCII", "UTF8"):
        if isinstance(words, bool) or not isinstance(words, int) or not 1 <= words <= 60:
            raise ValueError(f"ASCII/UTF8 寄存器数量必须是 1 到 60 的整数，收到 {words!r}")
        return words
    return _WIDTH[kind]


def encode(text: str, kind: str, order: str = "ABCD", words: int = 1) -> tuple[int, ...]:
    count = width(kind, words)
    _check_order(order)
    if not isinstance(text, str):
        raise ValueError(f"输入文本必须是字符串，收到 {type(text).__name__}")
    if kind == "BOOL":
        return (_parse_bool(text),)
    return _reorder(_logical_words(text, kind, count), order)


def decode(raw: tuple[int, ...], kind: str, order: str = "ABCD", words: int = 1) -> str:
    count = width(kind, words)
    _check_order(order)
    regs = _check_raw(raw, count)
    if kind == "BOOL":
        value = regs[0]
        if value not in (0, 1):
            raise ValueError(f"布尔寄存器只能为 0 或 1，收到 {value}")
        return "ON" if value else "OFF"
    logical = _reorder(regs, order)
    if kind in _INT_LIMITS:
        return _decode_int(logical, kind)
    if kind in ("FLOAT32", "FLOAT64"):
        return _decode_float(logical, kind)
    return _decode_text(logical, kind)


def _check_order(order: str) -> None:
    if order not in ORDERS:
        raise ValueError(f"未知字节序 {order!r}，可选 ABCD、BADC、CDAB、DCBA")


def _check_raw(raw: object, count: int) -> tuple[int, ...]:
    if not isinstance(raw, tuple):
        raise ValueError(f"原始数据必须是长度为 {count} 的整数元组")
    if len(raw) != count:
        raise ValueError(f"寄存器数量必须为 {count}，实际为 {len(raw)}")
    for index, value in enumerate(raw, start=1):
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 65535:
            raise ValueError(f"第 {index} 个寄存器必须是 0 到 65535 的整数，收到 {value!r}")
    return raw


def _reorder(regs: tuple[int, ...], order: str) -> tuple[int, ...]:
    # ABCD is big-endian. BADC swaps bytes in each register.
    # CDAB reverses the register sequence. DCBA does both. Each order is its own inverse.
    if order in ("BADC", "DCBA"):
        regs = tuple((((value & 0xFF) << 8) | (value >> 8)) for value in regs)
    if order in ("CDAB", "DCBA"):
        regs = regs[::-1]
    return regs


def _logical_words(text: str, kind: str, count: int) -> tuple[int, ...]:
    if kind in _INT_LIMITS:
        data = _encode_int(text, kind)
    elif kind in ("FLOAT32", "FLOAT64"):
        data = _encode_float(text, kind)
    else:
        data = _encode_text(text, kind, count * 2)
    return tuple((data[i] << 8) | data[i + 1] for i in range(0, len(data), 2))


def _bytes_from_words(regs: tuple[int, ...]) -> bytes:
    return b"".join(value.to_bytes(2, "big") for value in regs)


def _parse_bool(text: str) -> int:
    key = text.strip().lower()
    if key in _BOOL_ON:
        return 1
    if key in _BOOL_OFF:
        return 0
    raise ValueError(f"布尔值只能是 on、off、true、false、0 或 1，收到 {text!r}")


def _parse_int(text: str) -> int:
    body = text.strip()
    if not re.fullmatch(r"[+-]?(?:0[xX][0-9a-fA-F]+|0[bB][01]+|[0-9]+)", body):
        raise ValueError(f"无法解析整数 {text!r}，请输入十进制、0x 十六进制或 0b 二进制")
    return int(body, 0 if body.lstrip("+-").lower().startswith(("0x", "0b")) else 10)


def _encode_int(text: str, kind: str) -> bytes:
    value = _parse_int(text)
    low, high = _INT_LIMITS[kind]
    if value < low or value > high:
        raise ValueError(f"{kind} 的值 {value} 超出范围 {low}..{high}")
    return value.to_bytes(_WIDTH[kind] * 2, "big", signed=not kind.startswith("U"))


def _decode_int(regs: tuple[int, ...], kind: str) -> str:
    value = int.from_bytes(_bytes_from_words(regs), "big", signed=not kind.startswith("U"))
    return str(value)


def _encode_float(text: str, kind: str) -> bytes:
    body = text.strip()
    if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", body):
        raise ValueError(f"无法解析浮点数 {text!r}")
    value = float(body)
    if not math.isfinite(value):
        raise ValueError(f"浮点数必须是有限值，收到 {text!r}")
    fmt = ">f" if kind == "FLOAT32" else ">d"
    try:
        packed = struct.pack(fmt, value)
    except OverflowError as exc:
        raise ValueError(f"浮点数 {text!r} 超出 {kind} 可表示范围") from exc
    stored = struct.unpack(fmt, packed)[0]
    if not math.isfinite(stored):
        raise ValueError(f"浮点数 {text!r} 超出 {kind} 可表示范围")
    if stored == 0 and re.search(r"[1-9]", body.lower().partition("e")[0]):
        raise ValueError(f"浮点数 {text!r} 太小，转换为 {kind} 会变成零")
    return packed


def _decode_float(regs: tuple[int, ...], kind: str) -> str:
    fmt = ">f" if kind == "FLOAT32" else ">d"
    value = struct.unpack(fmt, _bytes_from_words(regs))[0]
    if not math.isfinite(value):
        raise ValueError("寄存器中的浮点数不是有限值")
    return format(value, ".9g") if kind == "FLOAT32" else repr(value)


def _encode_text(text: str, kind: str, nbytes: int) -> bytes:
    encoding = "ascii" if kind == "ASCII" else "utf-8"
    try:
        data = text.encode(encoding)
    except UnicodeEncodeError:
        label = "ASCII" if kind == "ASCII" else "UTF-8"
        raise ValueError(f"字符串无法按 {label} 编码") from None
    if b"\x00" in data:
        raise ValueError("字符串包含嵌入的空字符 NUL")
    if len(data) > nbytes:
        raise ValueError(f"字符串占 {len(data)} 字节，超过 {nbytes} 字节上限")
    return data.ljust(nbytes, b"\x00")


def _decode_text(regs: tuple[int, ...], kind: str) -> str:
    data = _bytes_from_words(regs)
    head, _nul, tail = data.partition(b"\x00")
    if tail.strip(b"\x00"):
        raise ValueError("字符串在空字符 NUL 之后仍有内容")
    encoding = "ascii" if kind == "ASCII" else "utf-8"
    try:
        return head.decode(encoding)
    except UnicodeDecodeError:
        label = "ASCII" if kind == "ASCII" else "UTF-8"
        raise ValueError(f"寄存器内容不是合法的 {label}") from None
