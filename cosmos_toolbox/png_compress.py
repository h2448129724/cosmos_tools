"""PNG compression shell: preserve decoded pixels and every non-IDAT chunk.

The low-memory path uses only zlib; optional refiltering uses existing OpenCV.
Unsupported animation, unknown critical chunks and malformed files are refused.
"""
from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import shutil
import struct
import tempfile
import time
import zlib

SIGNATURE = b'\x89PNG\r\n\x1a\n'
BLOCK = 1024 * 1024
PARALLEL_BYTES = 4 * BLOCK


class Cancelled(Exception):
    pass


def checkpoint(control):
    if control is None:
        return
    while control.paused.is_set():
        if control.stopped.wait(.1):
            raise Cancelled()
    if control.stopped.is_set():
        raise Cancelled()


def scan_with_sizes(folders, recursive=True, control=None):
    """Scan each directory once and retain the size supplied by the directory entry."""
    roots = set()
    for folder in folders:
        checkpoint(control)
        root = Path(folder).resolve(strict=True)
        if not root.is_dir():
            raise ValueError(f'不是文件夹：{root}')
        roots.add(root)
    pending = [root for root in roots if not recursive or roots.isdisjoint(root.parents)]
    found = {}
    while pending:
        checkpoint(control)
        directory = pending.pop()
        try:
            scan = os.scandir(directory)
        except FileNotFoundError:
            continue
        with scan:
            for entry in scan:
                checkpoint(control)
                try:
                    if entry.is_dir(follow_symlinks=False):
                        if recursive and not entry.is_junction() and not entry.is_symlink():
                            pending.append(Path(entry.path))
                    elif entry.name.lower().endswith('.png') and entry.is_file(follow_symlinks=False):
                        path = Path(entry.path)
                        if path.suffix.lower() == '.png':
                            found[entry.path.casefold()] = (path, entry.stat(follow_symlinks=False).st_size)
                except FileNotFoundError:
                    continue
    return sorted(found.values())


def scan_folders(folders, recursive=True, control=None):
    return [path for path, _ in scan_with_sizes(folders, recursive, control)]


def _chunk(output, kind, data):
    output.write(struct.pack('>I4s', len(data), kind))
    output.write(data)
    output.write(struct.pack('>I', zlib.crc32(data, zlib.crc32(kind))))


def _header_info(header):
    width, height, depth, color, comp, filt, interlace = struct.unpack('>IIBBBBB', header)
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color)
    allowed = {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8), 4: (8, 16), 6: (8, 16)}
    if not width or not height or depth not in allowed.get(color, ()) or comp or filt or interlace:
        raise ValueError('不支持的 PNG 头部或交错 PNG，原文件保留')
    return (width, height, depth, color), height * (1 + (width * channels * depth + 7) // 8)


def _chunks(stream, control):
    """Validate the envelope and CRC of every chunk before passing it on."""
    if stream.read(8) != SIGNATURE:
        raise ValueError('不是有效 PNG')
    first = True
    seen_idat = ended_idat = False
    while True:
        checkpoint(control)
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError('PNG 不完整')
        size, kind = struct.unpack('>I4s', prefix)
        if size > 64 * BLOCK:
            raise ValueError('暂不支持超过 64 MiB 的单个 PNG chunk')
        data = stream.read(size)
        crc = stream.read(4)
        if len(data) != size or len(crc) != 4 or struct.unpack('>I', crc)[0] != zlib.crc32(data, zlib.crc32(kind)):
            raise ValueError('PNG chunk CRC 校验失败')
        if first:
            if kind != b'IHDR' or size != 13:
                raise ValueError('缺少 PNG IHDR')
            first = False
        elif kind == b'IHDR':
            raise ValueError('重复 IHDR')
        if kind in (b'acTL', b'fcTL', b'fdAT'):
            raise ValueError('暂不支持动画 PNG，原文件保留')
        if not kind[0] & 32 and kind not in (b'IHDR', b'PLTE', b'IDAT', b'IEND'):
            raise ValueError('未知 PNG 关键 chunk')
        if kind == b'IDAT':
            if ended_idat:
                raise ValueError('IDAT 不连续')
            seen_idat = True
        elif seen_idat:
            ended_idat = True
        if kind == b'IEND' and (size or not seen_idat or stream.read(1)):
            raise ValueError('PNG 结束结构异常')
        yield kind, prefix, data, crc
        if kind == b'IEND':
            return


def _inflate(decoder, data, control):
    # Bound both the decompressed block and zlib's copies of unconsumed_tail.
    view = memoryview(data)
    for start in range(0, len(view), BLOCK):
        pending = view[start:start + BLOCK]
        while pending:
            checkpoint(control)
            raw = decoder.decompress(pending, BLOCK)
            if decoder.unused_data:
                raise ValueError('IDAT 含额外压缩流')
            yield raw
            pending = decoder.unconsumed_tail


def _check_stream(decoder, raw_size, expected):
    if not decoder.eof:
        raise ValueError('IDAT 压缩流不完整')
    if raw_size != expected:
        raise ValueError('PNG 像素流长度不匹配')


def _transcode(stream, output=None, level=6, control=None):
    """Low-memory path, including palette and low-bit-depth inputs."""
    pixels, metadata = hashlib.sha256(), hashlib.sha256()
    decoder = zlib.decompressobj()
    encoder = zlib.compressobj(level) if output else None
    raw_size = 0
    in_idat = False
    if output:
        output.write(SIGNATURE)
    for kind, prefix, data, crc in _chunks(stream, control):
        if kind == b'IHDR':
            info, expected = _header_info(data)
        if kind == b'IDAT':
            in_idat = True
            for raw in _inflate(decoder, data, control):
                raw_size += len(raw)
                if raw_size > expected:
                    raise ValueError('PNG 像素流长度不匹配')
                pixels.update(raw)
                if encoder and (packed := encoder.compress(raw)):
                    _chunk(output, b'IDAT', packed)
            continue
        if in_idat:
            _check_stream(decoder, raw_size, expected)
            if encoder:
                _chunk(output, b'IDAT', encoder.flush())
            in_idat = False
        for piece in (prefix, data, crc):
            metadata.update(piece)
            if output:
                output.write(piece)
    return pixels.digest(), metadata.digest(), info


def _validate_idat(data, start, end, expected, control):
    """Revisit only the already CRC-checked memory range, never the file."""
    view = memoryview(data)
    decoder = zlib.decompressobj()
    raw_size = 0
    while start < end:
        size = struct.unpack_from('>I', view, start)[0]
        for raw in _inflate(decoder, view[start + 8:start + 8 + size], control):
            raw_size += len(raw)
            if raw_size > expected:
                raise ValueError('PNG 像素流长度不匹配')
        start += size + 12
    _check_stream(decoder, raw_size, expected)


def _verified_decode(source, control, *, jpeg=False, parts=None):
    """Check structure first, then overlap two CPU-only passes on large immutable buffers."""
    first = last = None
    metadata = hashlib.sha256()
    with io.BytesIO(source) as stream:
        for kind, prefix, data, crc in _chunks(stream, control):
            if kind == b'IHDR':
                info, expected = _header_info(data)
                if jpeg and (info[2] != 8 or info[3] not in (0, 2)):
                    raise ValueError('JPG 转换仅支持 8 位灰度/RGB PNG；不自动降低位深或丢弃透明度')
            if kind == b'IDAT':
                last = stream.tell()
                if first is None:
                    first = last - len(data) - 12
            elif not jpeg:
                for piece in (prefix, data, crc):
                    metadata.update(piece)
                    if parts is not None:
                        parts[int(first is not None)].extend(piece)
    decode = _decode if jpeg else _decoded_hash
    if len(source) >= PARALLEL_BYTES:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=1) as pool:
            validation = pool.submit(_validate_idat, source, first, last, expected, control)
            result = decode(source)
            validation.result()
    else:
        _validate_idat(source, first, last, expected, control)
        result = decode(source)
    checkpoint(control)
    if jpeg:
        return result, info
    image, digest = result
    return image, (digest, metadata.digest(), info)


def _read_all(stream, control):
    """Read sequentially once. Share the immutable bytes between the PNG parser and OpenCV."""
    checkpoint(control)
    if control is None:
        return stream.read()
    with io.BytesIO() as data:
        while block := stream.read(4 * BLOCK):
            data.write(block)
            checkpoint(control)
        return data.getvalue()


def _read_encoded(path, control):
    with open(path, 'rb') as stream:
        return _read_all(stream, control)


def _decode(data):
    import cv2
    import numpy as np

    if not data:
        raise ValueError('图片解码失败')
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError('图片解码失败')
    return image


def _decoded_hash(data):
    image = _decode(data)
    return image, (image.shape, image.dtype.str, hashlib.sha256(image).digest())


def _refilter(image, header, level, control):
    """Use the encoded IDAT range, keeping the original chunks on either side."""
    import cv2

    checkpoint(control)
    ok, packed = cv2.imencode('.png', image, [cv2.IMWRITE_PNG_COMPRESSION, level])
    if not ok:
        raise ValueError('PNG 编码失败')
    checkpoint(control)
    encoded = memoryview(packed)
    if encoded[16:29] != header:
        raise ValueError('编码器改变了 PNG 色彩类型或位深')
    position = 8
    first = None
    while position < len(encoded):
        checkpoint(control)
        count, kind = struct.unpack_from('>I4s', encoded, position)
        if kind == b'IDAT':
            if first is None:
                first = position
        elif first is not None:
            return encoded[first:position]
        position += count + 12
    raise ValueError('PNG 编码缺少完整 IDAT')


def _check_source(path, before):
    current = path.lstat()
    if (not os.path.samestat(current, before) or current.st_nlink > 1
            or current.st_size != before.st_size or current.st_mtime_ns != before.st_mtime_ns):
        raise RuntimeError('处理期间原文件已改变，不发布结果')


def _can_refilter(data):
    # Only route the input here. _transcode still validates the entire PNG before decoding.
    return len(data) >= 29 and data[24] >= 8 and data[25] in (0, 2, 6)


def compress_file(path, *, level=6, control=None, optimize=False):
    """Stage beside source, verify, replace only if smaller. No backup retained."""
    path = Path(path)
    if path.is_symlink() or path.suffix.lower() != '.png':
        raise ValueError('只支持普通 PNG 文件')
    before = path.stat()
    if before.st_nlink > 1:
        raise ValueError('不处理具有硬链接的文件')
    if level not in (1, 6, 9):
        raise ValueError('压缩级别必须为 1、6 或 9')
    if shutil.disk_usage(path.parent).free < before.st_size + 16 * BLOCK:
        raise OSError('剩余空间不足以安全生成临时文件')
    started = time.monotonic()
    temporary = None
    try:
        checkpoint(control)
        with open(path, 'rb', buffering=BLOCK) as stream:
            # peek() uses the same buffered stream. Palette inputs stay on the low-memory path.
            refilter = optimize and _can_refilter(stream.peek(29))
            if refilter:
                parts = (bytearray(SIGNATURE), bytearray())
                source = _read_all(stream, control)
                image, expected = _verified_decode(source, control, parts=parts)
                header = source[16:29]
                del source
                idat = _refilter(image, header, level, control)
                del image
                if len(parts[0]) + len(idat) + len(parts[1]) >= before.st_size:
                    checkpoint(control)
                    _check_source(path, before)
                    return dict(path=str(path), status='unchanged', before=before.st_size, after=before.st_size,
                                saved=0, seconds=round(time.monotonic() - started, 3), image=expected[2])

            fd, name = tempfile.mkstemp(prefix='.cosmos-png-', suffix='.tmp', dir=path.parent)
            temporary = Path(name)
            with os.fdopen(fd, 'wb', buffering=BLOCK) as output:
                if refilter:
                    checkpoint(control)
                    output.writelines((parts[0], idat, parts[1]))
                    del idat, parts
                else:
                    expected = _transcode(stream, output, level, control)
                output.flush()
                os.fsync(output.fileno())

        # Verify what reached the file, never the encoder's in-memory output.
        if refilter:
            decoded, actual = _verified_decode(_read_encoded(temporary, control), control)
            del decoded
            if actual[0] != expected[0]:
                raise ValueError('重新编码后逐像素校验失败')
        else:
            with open(temporary, 'rb', buffering=BLOCK) as stream:
                actual = _transcode(stream, control=control)
        if actual != expected:
            raise ValueError('压缩后的像素流或 PNG 元数据校验失败')
        checkpoint(control)
        _check_source(path, before)
        after = temporary.stat().st_size
        replaced = after < before.st_size
        if replaced:
            shutil.copystat(path, temporary)
            os.replace(temporary, path)
        return dict(path=str(path), status='compressed' if replaced else 'unchanged',
                    before=before.st_size, after=after if replaced else before.st_size,
                    saved=before.st_size - after if replaced else 0,
                    seconds=round(time.monotonic() - started, 3), image=expected[2])
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _publish_jpeg(temporary, target):
    # Windows rename refuses an existing destination (including on SMB).
    # POSIX rename would overwrite, so use exclusive hard-link publication there.
    if os.name == 'nt':
        os.rename(temporary, target)
    else:
        os.link(temporary, target)
        temporary.unlink()


def convert_jpeg(path, *, quality=95, delete_source=False, control=None):
    """Publish a verified JPEG without overwriting existing files, then optionally delete PNG."""
    import cv2
    import numpy as np

    path = Path(path)
    if path.suffix.lower() != '.png' or path.is_symlink():
        raise ValueError('只支持普通 PNG 文件')
    if not 1 <= quality <= 100:
        raise ValueError('JPG 质量必须为 1–100')
    before = path.stat()
    if before.st_nlink > 1:
        raise ValueError('不处理具有硬链接的文件')
    target = path.with_suffix('.jpg')
    if target.exists() or target.is_symlink():
        raise FileExistsError(f'目标已存在，不覆盖也不删除原图：{target}')
    if shutil.disk_usage(path.parent).free < before.st_size + 16 * BLOCK:
        raise OSError('剩余空间不足以安全转换')
    started = time.monotonic()
    image, _ = _verified_decode(_read_encoded(path, control), control, jpeg=True)
    if image.dtype != np.uint8 or (image.ndim == 3 and image.shape[2] != 3):
        raise ValueError('图片含透明通道或不支持的像素格式')
    shape = image.shape
    checkpoint(control)
    params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    if hasattr(cv2, 'IMWRITE_JPEG_SAMPLING_FACTOR'):
        params += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    ok, packed = cv2.imencode('.jpg', image, params)
    del image
    if not ok:
        raise ValueError('JPG 编码失败')
    checkpoint(control)
    if packed.nbytes >= before.st_size:
        _check_source(path, before)
        return dict(path=str(path), status='unchanged', before=before.st_size, after=before.st_size,
                    saved=0, potential_saved=0, source_deleted=False)
    fd, name = tempfile.mkstemp(prefix='.cosmos-jpg-', suffix='.tmp', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'wb') as output:
            output.write(memoryview(packed))
            output.flush()
            os.fsync(output.fileno())
        del packed
        decoded = _decode(_read_encoded(temporary, control))
        if decoded.shape != shape or decoded.dtype != np.uint8:
            raise ValueError('JPG 解码或尺寸校验失败')
        del decoded
        checkpoint(control)
        _check_source(path, before)
        after = temporary.stat().st_size
        if after >= before.st_size:
            return dict(path=str(path), status='unchanged', before=before.st_size, after=before.st_size,
                        saved=0, potential_saved=0, source_deleted=False)
        shutil.copystat(path, temporary)
        _publish_jpeg(temporary, target)
        deleted = False
        if delete_source:
            checkpoint(control)
            try:
                _check_source(path, before)
            except RuntimeError as exc:
                raise RuntimeError(f'PNG 已变化，已保留 PNG 和 JPG：{target}') from exc
            path.unlink()
            deleted = True
        return dict(path=str(path), output=str(target), status='converted', quality=quality,
                    before=before.st_size, after=after, potential_saved=before.st_size-after,
                    saved=before.st_size-after if deleted else 0, source_deleted=deleted,
                    seconds=round(time.monotonic()-started, 3), metadata_preserved=False)
    finally:
        temporary.unlink(missing_ok=True)
