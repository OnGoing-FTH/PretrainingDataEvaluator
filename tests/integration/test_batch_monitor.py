import sys

from scripts import batch_monitor


def test_stage_logs_child_output(tmp_path):
    log = tmp_path / 'run.log'
    result = batch_monitor.run_stage([sys.executable, '-u', '-c',
                                     'import sys; print("progress"); print("detail", file=sys.stderr); sys.exit(7)'],
                                     tmp_path, log, 0)
    assert '7' in result
    text = log.read_text()
    assert all(value in text for value in ('progress', 'detail', 'Exit 7', 'elapsed='))


def test_low_memory_terminates_stage(tmp_path, monkeypatch):
    log = tmp_path / 'run.log'
    samples = iter([(None, None, 4096 * 1024, 0), (1024, 2048, 2048 * 1024, 1024)])
    monkeypatch.setattr(batch_monitor, '_sample', lambda pid: next(samples))
    result = batch_monitor.run_stage([sys.executable, '-u', '-c', 'import time; time.sleep(30)'],
                                     tmp_path, log, 3072)
    assert '已触发保护' in result
    assert 'MemAvailable=2048MiB' in log.read_text()
