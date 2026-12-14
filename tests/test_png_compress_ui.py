import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6.QtWidgets import QApplication
from cosmos_toolbox.png_compress_ui import PngCompressPage, PngWorker


def test_page_and_scan(tmp_path):
    app = QApplication.instance() or QApplication([])
    page = PngCompressPage()
    page.resize(960, 640)
    page.show()
    app.processEvents()
    assert page.level.currentData() == 6
    assert page.recursive.isChecked()
    assert not page.stop.isEnabled()
    assert page.mode.currentData() == 'jpg'
    assert page.quality.value() == 95
    assert not page.delete_source.isChecked()
    assert not page.optimize.isVisible()
    assert page.quality.isVisible()
    page.mode.setCurrentIndex(0)
    assert page.start.geometry().height() > 10
    results = []
    worker = PngWorker(dict(sources=[str(tmp_path)], recursive=True, level=6), True)
    worker.result.connect(results.append)
    worker.run()
    assert results[0]['count'] == 0
    assert results[0]['failed'] == 0
    page.close()


def test_multiple_folders_and_quality(tmp_path):
    app = QApplication.instance() or QApplication([])
    page = PngCompressPage()
    app.processEvents()
    first, second = str(tmp_path / 'first'), str(tmp_path / 'second')
    page._append_sources([first])
    page._append_sources([first, second])
    assert page.sources.toPlainText().splitlines() == [first, second]
    for quality in (1, 70, 80, 85, 90, 95, 100):
        page.quality.setValue(quality)
        assert page.quality.value() == quality
    page.close()


def test_jpg_worker_uses_selected_quality_and_all_folders(tmp_path, monkeypatch):
    from cosmos_toolbox import png_compress
    folders = [tmp_path / 'one', tmp_path / 'two']
    for folder in folders:
        folder.mkdir()
        (folder / 'sample.png').write_bytes(b'fixture')
    calls = []
    def convert(path, **options):
        calls.append((path, options))
        return dict(status='converted', saved=0, potential_saved=1)
    monkeypatch.setattr(png_compress, 'convert_jpeg', convert)
    worker = PngWorker(dict(sources=[str(folder) for folder in folders], recursive=True,
                            mode='jpg', quality=85, delete_source=False), False)
    worker.run()
    assert len(calls) == 2
    assert all(options['quality'] == 85 and options['delete_source'] is False for _, options in calls)


def test_worker_continues_after_bad_file(tmp_path):
    (tmp_path / 'bad.png').write_bytes(b'bad')
    worker = PngWorker(dict(sources=[str(tmp_path)], recursive=True, level=6), False)
    results = []
    worker.result.connect(results.append)
    worker.run()
    assert results[0]['failed'] == 1
    assert results[0]['processed'] == 1


def test_batch_speed_excludes_failed_files_and_scan_time(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from cosmos_toolbox import png_compress_ui as ui

    app = QApplication.instance() or QApplication([])
    page = PngCompressPage()
    worker = PngWorker(dict(sources=[str(tmp_path)], recursive=True, level=6), False)
    files = [(tmp_path / 'a.png', 8 * 1024**2), (tmp_path / 'b.png', 32 * 1024**2)]
    times = iter([0, 5, 6, 7, 7])
    monkeypatch.setattr(ui, 'time', SimpleNamespace(monotonic=lambda: next(times)))
    monkeypatch.setattr(ui.png_compress, 'scan_with_sizes', lambda *args: files)

    def compress(path, **options):
        if path == files[1][0]:
            raise ValueError('bad PNG')
        return dict(status='compressed', saved=1)

    monkeypatch.setattr(ui.png_compress, 'compress_file', compress)
    reports = []
    worker.result.connect(reports.append)
    worker.progress.connect(page._progress)
    worker.result.connect(page._result)
    worker.run()
    app.processEvents()
    result = reports[0]
    assert (result['scan_seconds'], result['elapsed_seconds'], result['source_mib_s']) == (5, 7, 4)
    assert result['failed'] == 1 and result['compressed'] == 1
    assert '4.0 MiB/s' in page.progress.format() and '总用时 7.00 秒' in page.log.toPlainText()
    page.close()
