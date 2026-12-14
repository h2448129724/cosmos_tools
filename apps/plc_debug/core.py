"""Pure Modbus address translation, watch-list planning and guarded write intents."""

from __future__ import annotations

from dataclasses import dataclass, replace
from ipaddress import IPv4Address
import re
from typing import Mapping, Sequence

from .codec import decode, encode, width, KINDS, ORDERS


MODELS = {
    "xd5": "信捷 XD5E / XL5E",
    "xd3": "信捷 XD3E / XL3E",
    "modbus": "通用 Modbus TCP",
}
MAX_POINTS = 512
STRING_KINDS = ("ASCII", "UTF8")
BIT_AREAS = ("C", "DI")
# area, zero-based PDU offset, XD3E count, XD5E count. X/Y here are base CPU I/O only.
# Xinje Ethernet communication manual §3-2-2. X-NET uses a different address table.
_XINJE = {
    "M": ("C", 0, 8000, 20480),
    "D": ("HR", 0, 8000, 20480),
    "X": ("C", 20480, 64, 64),
    "Y": ("C", 24576, 64, 64),
    "HM": ("C", 49408, 960, 6144),
    "HD": ("HR", 41088, 1000, 6144),
    "SM": ("C", 36864, 2048, 4096),
    "SD": ("HR", 28672, 2048, 4096),
    "ID": ("HR", 20480, 100, 100),
    "QD": ("HR", 24576, 100, 100),
}
_GENERIC = ("C", "DI", "HR", "IR")


@dataclass(frozen=True, slots=True)
class Device:
    model: str
    host: str = ""
    port: int = 502
    unit: int = 1
    simulated: bool = False

    def __post_init__(self) -> None:
        if self.model not in MODELS or type(self.simulated) is not bool:
            raise ValueError("请选择支持的设备型号")
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("端口应为 1–65535")
        if type(self.unit) is not int or not 1 <= self.unit <= 255:
            raise ValueError("站号应为 1–255，不允许广播")
        if not self.simulated:
            try:
                ip = IPv4Address(self.host)
            except ValueError as exc:
                raise ValueError("请填写设备的 IPv4 地址") from exc
            if str(ip) != self.host or ip.is_multicast or ip.is_unspecified or int(ip) == 0xFFFFFFFF:
                raise ValueError("请填写单台设备的 IPv4 地址")

    @property
    def label(self) -> str:
        if self.simulated:
            return f"离线模拟 · {MODELS[self.model]}"
        return f"{MODELS[self.model]} · {self.host}:{self.port} · 站号 {self.unit}"


@dataclass(frozen=True, slots=True)
class Address:
    prefix: str
    number: int
    area: str
    start: int
    capacity: int

    @property
    def text(self) -> str:
        return self.offset(0)

    @property
    def bit(self) -> bool:
        return self.area in BIT_AREAS

    @property
    def writable(self) -> bool:
        # No physical I/O, system or retentive areas in native Xinje mode.
        return self.prefix in ("M", "D", "C", "HR")

    def offset(self, units: int) -> str:
        number = self.number + units
        return self.prefix + (format(number, "o") if self.prefix in ("X", "Y") else str(number))


def parse_address(model: str, address: str) -> Address:
    """Generic Modbus requires an area and an explicit zero-based decimal offset."""
    if model not in MODELS:
        raise ValueError("未知的 PLC 地址规则")
    match = re.fullmatch(r"([A-Z]{1,2})([0-9]{1,5})", address.strip().upper())
    if match is None:
        raise ValueError("请输入区域和偏移，如 HR0（通用）或 D100（信捷）")
    prefix, digits = match.groups()
    if model == "modbus":
        if prefix not in _GENERIC:
            raise ValueError("通用地址只支持 C、DI、HR、IR 加零基十进制偏移")
        area, base, count = prefix, 0, 65536
    else:
        if prefix not in _XINJE:
            raise ValueError("信捷地址支持 M、D、X、Y、HM、HD、SM、SD、ID、QD")
        area, base, small, large = _XINJE[prefix]
        count = small if model == "xd3" else large
    try:
        number = int(digits, 8 if prefix in ("X", "Y") else 10)
    except ValueError as exc:
        raise ValueError("信捷本体 X、Y 使用八进制，只能输入 0–7") from exc
    if number >= count:
        last = format(count - 1, "o") if prefix in ("X", "Y") else str(count - 1)
        raise ValueError(f"{MODELS[model]} 支持的范围是 {prefix}0–{prefix}{last}")
    return Address(prefix, number, area, base + number, count - number)


def default_order(model: str, kind: str) -> str:
    # Xinje stores double words low register first. Strings have their own word layout.
    return "CDAB" if model != "modbus" and kind in ("INT32", "UINT32", "FLOAT32", "FLOAT64") else "ABCD"


@dataclass(frozen=True, slots=True)
class Point:
    address: Address
    kind: str
    name: str
    order: str
    words: int
    group: str = ""
    note: str = ""

    @property
    def size(self) -> int:
        return width(self.kind, self.words)

    def value(self, raw: tuple[int, ...]) -> str:
        return decode(raw, self.kind, self.order, self.words)

    def row(self) -> dict[str, str]:
        return dict(
            address=self.address.text,
            name=self.name,
            kind=self.kind,
            order=self.order,
            words=str(self.words) if self.kind in STRING_KINDS else "",
            group=self.group,
            note=self.note,
        )


def make_point(model: str, row: Mapping[str, str]) -> Point:
    if not isinstance(row, Mapping) or not all(isinstance(v, str) and len(v) <= 128 for v in row.values()):
        raise ValueError("点表字段应为不超过 128 个字符的文本")
    addr = parse_address(model, row.get("address", ""))
    kind = row.get("kind", "").strip().upper()
    if kind not in KINDS:
        raise ValueError(f"无效的数据类型 {kind!r}")
    if addr.bit != (kind == "BOOL"):
        raise ValueError("位地址必须使用 BOOL，字地址请选择数值或字符串")
    order = row.get("order", "").strip().upper() or default_order(model, kind)
    if order not in ORDERS:
        raise ValueError(f"无效的字序 {order!r}")
    words = 1
    if kind in STRING_KINDS:
        value = row.get("words", "").strip()
        if not value.isascii() or not value.isdigit() or not 1 <= int(value) <= 60:
            raise ValueError("字符串长度必须为 1–60 个寄存器")
        words = int(value)
    point = Point(
        addr, kind, row.get("name", "").strip(), order, words, row.get("group", "").strip(), row.get("note", "").strip()
    )
    if point.size > addr.capacity:
        raise ValueError(f"{addr.text} 的 {point.size} 个字超出地址区域")
    return point


def watch_list(model: str, rows: Sequence[Mapping[str, str]]) -> tuple[Point, ...]:
    """Build the complete new list before the shell replaces any current point."""
    if len(rows) > MAX_POINTS:
        raise ValueError(f"每台设备最多监视 {MAX_POINTS} 个点位")
    seen = set()
    points = []
    for i, row in enumerate(rows, 1):
        try:
            point = make_point(model, row)
            if point.address.text in seen:
                raise ValueError(f"地址 {point.address.text} 重复")
        except ValueError as exc:
            raise ValueError(f"第 {i} 个点位无效，{exc}") from exc
        seen.add(point.address.text)
        points.append(point)
    return tuple(points)


def consecutive(point: Point, count: int) -> tuple[Point, ...]:
    """Advance by the full width of each value, including strings and floats."""
    a = point.address
    if not 1 <= count <= MAX_POINTS or point.size * count > a.capacity:
        raise ValueError("连续点位的数量或末地址超出范围")
    result = []
    for i in range(count):
        n = i * point.size
        addr = replace(a, number=a.number + n, start=a.start + n, capacity=a.capacity - n)
        name = f"{point.name} {i + 1}" if count > 1 and point.name else point.name
        result.append(replace(point, address=addr, name=name))
    return tuple(result)


@dataclass(frozen=True, slots=True)
class Block:
    area: str
    start: int
    count: int
    indices: tuple[int, ...]


def poll_plan(points: Sequence[Point]) -> tuple[Block, ...]:
    """Merge adjacent ranges but never read gaps or split one typed value across requests."""
    blocks: list[Block] = []
    for i in sorted(range(len(points)), key=lambda j: (points[j].address.area, points[j].address.start)):
        point = points[i]
        a = point.address
        limit = 2000 if a.bit else 125
        if blocks and blocks[-1].area == a.area and points[blocks[-1].indices[0]].address.prefix == a.prefix:
            block = blocks[-1]
            count = max(block.count, a.start + point.size - block.start)
            if a.start <= block.start + block.count and count <= limit:
                blocks[-1] = replace(block, count=count, indices=(*block.indices, i))
                continue
        blocks.append(Block(a.area, a.start, point.size, (i,)))
    return tuple(blocks)


def write_allowed(point: Point, points: Sequence[Point]) -> bool:
    a = point.address
    if not a.writable or point not in points:
        return False
    return not any(
        other != point
        and other.address.area == a.area
        and other.address.start < a.start + point.size
        and a.start < other.address.start + other.size
        for other in points
    )


@dataclass(frozen=True, slots=True)
class WritePlan:
    device: Device
    point: Point
    before: tuple[int, ...]
    after: tuple[int, ...]

    @property
    def summary(self) -> str:
        p, a = self.point, self.point.address
        return (
            f"{self.device.label}\n{a.text} ({a.area}{a.start}) · {p.kind} · {p.order} · {p.name!r}\n"
            f"{p.value(self.before)!r} → {p.value(self.after)!r}\n"
            f"原始值 {raw_text(self.before)} → {raw_text(self.after)}"
        )


def raw_text(raw: tuple[int, ...], binary: bool = False) -> str:
    return " ".join(format(v, "016b" if binary else "04X") for v in raw)


def plan_write(device: Device, points: Sequence[Point], point: Point, before: tuple[int, ...], text: str) -> WritePlan:
    if not write_allowed(point, points) or point != make_point(device.model, point.row()):
        raise ValueError("该点只读、已变更或与其他点位重叠")
    point.value(before)
    after = encode(text, point.kind, point.order, point.words)
    if after == before:
        raise ValueError("编码后的待写值与当前值相同")
    return WritePlan(device, point, before, after)
