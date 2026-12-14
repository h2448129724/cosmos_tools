"""An in-memory bench for trying the watch list without opening a socket."""

from __future__ import annotations

from time import monotonic

from .core import Point, watch_list


def demo_points() -> tuple[Point, ...]:
    return watch_list(
        "xd5",
        [
            dict(address="M10", name="通讯心跳", kind="BOOL", group="握手"),
            dict(address="M11", name="拍照请求", kind="BOOL", group="握手"),
            dict(address="D100", name="检测计数", kind="UINT32", group="检测"),
            dict(address="D102", name="检测结果码", kind="INT16", group="检测"),
            dict(address="D110", name="测试编号", kind="UINT16", group="调试"),
            dict(address="M20", name="回环测试位", kind="BOOL", group="调试"),
        ],
    )


class Simulator:
    def __init__(self):
        self._memory = {("HR", 110): 12}
        self._start = monotonic()

    def connect(self) -> None:
        self._start = monotonic()

    def close(self) -> None:
        pass

    def read(self, area: str, start: int, count: int) -> tuple[int, ...]:
        seconds = int(monotonic() - self._start)
        counter = 1268 + seconds // 4
        dynamic = {
            ("C", 10): seconds % 2,
            ("C", 11): int(seconds % 4 == 1),
            ("HR", 100): counter & 0xFFFF,
            ("HR", 101): counter >> 16,
            ("HR", 102): 2 if counter % 7 == 0 else 1,
        }
        return tuple(self._memory.get((area, i), dynamic.get((area, i), 0)) for i in range(start, start + count))

    def write(self, area: str, start: int, values: tuple[int, ...]) -> None:
        for i, value in enumerate(values):
            self._memory[area, start + i] = value
