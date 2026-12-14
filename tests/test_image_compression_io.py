import os
import struct
import zlib

import pytest
from PIL import Image

import cosmos_toolbox.png_compress as mod

_SIG = b"\x89PNG\r\n\x1a\n"


def _chunk(tag, data, *, bad=False):
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    if bad:
        crc ^= 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def _png(path, *, level=0, bad_idat=False, before=None, after=None, size=4):
    raw = b"".join(b"\x00" + bytes(v for x in range(size) for v in ((x + y) & 255, 30, 90)) for y in range(size))
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    blob = _SIG + _chunk(b"IHDR", ihdr)
    if before:
        blob += _chunk(*before)
    blob += _chunk(b"IDAT", zlib.compress(raw, level), bad=bad_idat)
    if after:
        blob += _chunk(*after)
    blob += _chunk(b"IEND", b"")
    path.write_bytes(blob)


def _parts(data):
    i, out = 8, []
    while i < len(data):
        n = struct.unpack(">I", data[i : i + 4])[0]
        out.append((data[i + 4 : i + 8], data[i : i + 12 + n]))
        i += 12 + n
    return out


def _pixels(path):
    with Image.open(path) as im:
        return im.convert("RGB").tobytes()


def test_jpeg_larger_skips_temp(tmp_path, monkeypatch):
    path = tmp_path / "tiny.png"
    Image.new("RGB", (4, 4), (1, 2, 3)).save(path, format="PNG", compress_level=9)
    raw = path.read_bytes()

    def _no_temp(*_a, **_k):
        raise AssertionError("mkstemp")

    monkeypatch.setattr(mod.tempfile, "mkstemp", _no_temp)
    result = mod.convert_jpeg(path, delete_source=True)
    assert result["status"] == "unchanged"
    assert path.read_bytes() == raw
    assert list(tmp_path.iterdir()) == [path]


def test_optimize_keeps_non_idat(tmp_path):
    path = tmp_path / "opt.png"
    before, after = (b"tEXt", b"C\x00z"), (b"teSt", b"Q")
    _png(path, level=0, before=before, after=after, size=48)
    original, pixels = path.read_bytes(), _pixels(path)
    result = mod.compress_file(path, optimize=True)
    updated = path.read_bytes()
    assert result["status"] == "compressed" and updated != original
    assert [c for t, c in _parts(updated) if t != b"IDAT"] == [c for t, c in _parts(original) if t != b"IDAT"]
    assert _pixels(path) == pixels


def test_bad_idat_crc_rejected(tmp_path):
    path = tmp_path / "bad.png"
    _png(path, bad_idat=True)
    raw = path.read_bytes()
    for call in (
        lambda: mod.convert_jpeg(path, delete_source=True),
        lambda: mod.compress_file(path, optimize=True),
    ):
        with pytest.raises(ValueError, match="CRC"):
            call()
        assert path.read_bytes() == raw
    assert list(tmp_path.iterdir()) == [path]


def test_fsync_corruption_not_published(tmp_path, monkeypatch):
    real = mod.os.fsync

    def _corrupt(fd):
        real(fd)
        pos = os.lseek(fd, 0, os.SEEK_CUR)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, b"BAD!")
        os.lseek(fd, pos, os.SEEK_SET)
        real(fd)

    monkeypatch.setattr(mod.os, "fsync", _corrupt)
    path = tmp_path / "flat.png"
    Image.new("RGB", (48, 48), (8, 16, 24)).save(path, compress_level=0)
    raw = path.read_bytes()
    for call in (
        lambda: mod.convert_jpeg(path, delete_source=True),
        lambda: mod.compress_file(path, optimize=True),
    ):
        with pytest.raises(ValueError, match="解码失败|不是有效 PNG"):
            call()
        assert path.read_bytes() == raw
        assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("mode", ["jpeg", "png", "stream"])
def test_one_input_pass_and_one_independent_readback(tmp_path, monkeypatch, mode):
    from pathlib import Path
    from threading import Event
    from types import SimpleNamespace

    import numpy as np

    source = tmp_path / "现场样图.png"
    Image.new("RGB", (512, 384), (11, 37, 53)).save(source, compress_level=0)
    before = source.stat().st_size
    reads = {}
    opened = []
    control = SimpleNamespace(paused=Event(), stopped=Event())

    class Reader:
        def __init__(self, path, *args, **kwargs):
            self.path = Path(path)
            opened.append(self.path)
            self.stream = open(path, *args, **kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.stream.close()

        def peek(self, size):
            return self.stream.peek(size)

        def read(self, *args):
            data = self.stream.read(*args)
            reads[self.path] = reads.get(self.path, 0) + len(data)
            return data

    monkeypatch.setattr(mod, "open", Reader, raising=False)
    monkeypatch.setattr(np, "fromfile", lambda *a, **kw: pytest.fail("unexpected second file read"))
    monkeypatch.setattr(mod, "PARALLEL_BYTES", 1)
    if mode == "jpeg":
        result = mod.convert_jpeg(source, control=control)
    else:
        result = mod.compress_file(source, optimize=mode == "png", control=control)
    assert result["saved"] > 0 or result["status"] == "converted"
    assert len(opened) == 2 and opened[0] == source and opened[1].suffix == ".tmp"
    assert reads == {source: before, opened[1]: result["after"]}


def test_large_buffer_validation_is_mandatory(tmp_path, monkeypatch):
    path = tmp_path / "extra-stream.png"
    _png(path, size=32)
    chunks = _parts(path.read_bytes())
    # Preserve CRC and a valid first zlib stream. A decoder alone can accept this.
    path.write_bytes(_SIG + chunks[0][1] + _chunk(b"IDAT", chunks[1][1][8:-4] + zlib.compress(b"extra")) + chunks[2][1])
    original = path.read_bytes()
    monkeypatch.setattr(mod, "PARALLEL_BYTES", 1)
    import numpy as np

    monkeypatch.setattr(mod, "_decode", lambda data: np.zeros((32, 32, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="额外压缩流"):
        mod.convert_jpeg(path, delete_source=True)
    assert list(tmp_path.iterdir()) == [path] and path.read_bytes() == original


def test_no_gain_png_never_creates_temporary_file(tmp_path, monkeypatch):
    path = tmp_path / "tight.png"
    Image.new("RGB", (64, 64)).save(path, compress_level=9)
    original = path.read_bytes()
    monkeypatch.setattr(mod.tempfile, "mkstemp", lambda **kw: pytest.fail("unnecessary write"))
    assert mod.compress_file(path, optimize=True)["status"] == "unchanged"
    assert path.read_bytes() == original


def test_scan_uses_directory_sizes_and_visits_overlapping_roots_once(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    child = root / "child"
    child.mkdir()
    (child / "a.PNG").write_bytes(b"image")
    (root / "b.png").write_bytes(b"second")
    (root / "ignored.jpg").write_bytes(b"jpg")
    scanned = []
    scandir = os.scandir

    def track(path):
        scanned.append(path)
        return scandir(path)

    monkeypatch.setattr(mod.os, "scandir", track)
    expected = sorted([(child / "a.PNG", 5), (root / "b.png", 6)])
    assert mod.scan_with_sizes([child, root, child, root]) == expected
    assert scanned == [root, child]
    assert mod.scan_with_sizes([root, child], recursive=False) == expected


@pytest.mark.parametrize("mode", ["jpeg", "png"])
@pytest.mark.parametrize("failure", ["stop", "changed"])
def test_stop_or_source_change_during_flush_preserves_original(tmp_path, monkeypatch, mode, failure):
    from threading import Event
    from types import SimpleNamespace

    source = tmp_path / "source.png"
    _png(source, size=128)
    original = source.read_bytes()
    real_fsync = mod.os.fsync
    control = SimpleNamespace(paused=Event(), stopped=Event())

    def interrupt(fd):
        real_fsync(fd)
        if failure == "stop":
            control.stopped.set()
        else:
            stat = source.stat()
            os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))

    monkeypatch.setattr(mod.os, "fsync", interrupt)
    with pytest.raises(mod.Cancelled if failure == "stop" else RuntimeError):
        if mode == "jpeg":
            mod.convert_jpeg(source, control=control, delete_source=True)
        else:
            mod.compress_file(source, optimize=True, control=control)
    assert source.read_bytes() == original and list(tmp_path.iterdir()) == [source]


def test_palette_auto_fallback_does_not_buffer_the_entire_source(tmp_path, monkeypatch):
    path = tmp_path / "indexed.png"
    image = Image.new("P", (256, 256), 1)
    image.putpalette([0, 0, 0, 240, 30, 40])
    image.save(path, compress_level=0)
    monkeypatch.setattr(mod, "_read_all", lambda *args: pytest.fail("palette image should stream"))
    assert mod.compress_file(path, optimize=True)["status"] == "compressed"


def test_recursive_scan_skips_directory_links_and_can_be_stopped(tmp_path):
    from threading import Event
    from types import SimpleNamespace

    root = tmp_path / "input"
    root.mkdir()
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "skip.png").touch()
    control = SimpleNamespace(paused=Event(), stopped=Event())
    control.stopped.set()
    with pytest.raises(mod.Cancelled):
        mod.scan_with_sizes([root], control=control)
    try:
        (root / "link").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Cannot create directory symlinks on this filesystem")
    assert mod.scan_with_sizes([root]) == []
