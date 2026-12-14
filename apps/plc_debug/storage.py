"""Local connection presets, watch lists and write receipts. No write grants are persisted."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile

from .core import Device, Point, WritePlan, raw_text, watch_list


@dataclass(frozen=True, slots=True)
class Profile:
    device: Device
    points: tuple[Point, ...]
    interval_ms: int = 500


def load_profile(path: Path) -> Profile:
    if path.stat().st_size > 2_000_000:
        raise ValueError("配置文件过大")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("无法识别的 PLC 配置版本")
    try:
        device = Device(data["model"], data["host"], data["port"], data["unit"], data["simulated"])
        if device.simulated and device != Device("xd5", simulated=True):
            raise ValueError("模拟配置不能指定网络设备")
        rows = data["points"]
        interval = data["interval_ms"]
        if type(interval) is not int or not 100 <= interval <= 60000 or not isinstance(rows, list):
            raise ValueError("采样周期或点表不正确")
        return Profile(device, watch_list(device.model, rows), interval)
    except (KeyError, TypeError) as exc:
        raise ValueError("设备配置字段不完整或格式错误") from exc


def save_profile(path: Path, profile: Profile) -> None:
    device = profile.device
    data = dict(
        version=1,
        model=device.model,
        host=device.host,
        port=device.port,
        unit=device.unit,
        simulated=device.simulated,
        interval_ms=profile.interval_ms,
        points=[p.row() for p in profile.points],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with tmp:
            json.dump(data, tmp, indent=2, ensure_ascii=False)
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _stamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


class WriteJournal:
    """A pending record survives a crash between sending and verifying a command."""

    def __init__(self, path: Path):
        self.path = path

    def begin(self, plan: WritePlan) -> int:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=0.5)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS writes (
                id INTEGER PRIMARY KEY, created TEXT, request TEXT, completed TEXT, result TEXT)""")
            row = db.execute("INSERT INTO writes(created, request) VALUES (?, ?)", (_stamp(), plan.summary))
            return row.lastrowid

    def complete(self, key: int, message: str, raw: tuple[int, ...] | None) -> None:
        result = message if raw is None else f"{message} · 实际 {raw_text(raw)}"
        with closing(sqlite3.connect(self.path, timeout=0.5)) as db, db:
            db.execute("UPDATE writes SET completed=?, result=? WHERE id=?", (_stamp(), result, key))

    def recent(self) -> list[str]:
        if not self.path.is_file():
            return []
        with closing(sqlite3.connect(self.path, timeout=0.5)) as db:
            rows = db.execute("SELECT created,request,result FROM writes ORDER BY id DESC LIMIT 200")
            return [
                f"{created}  {request}\n{result or '结果未知，请重新读取设备'}" for created, request, result in rows
            ]
