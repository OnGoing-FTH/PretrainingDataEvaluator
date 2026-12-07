import json
from pathlib import Path

from scripts import run_batch


def test_batch_isolates_same_name_inputs_and_continues_after_failure(tmp_path, monkeypatch):
    datasets = [tmp_path / parent / '同名 数据' for parent in ('first', 'second')]
    for dataset in datasets:
        dataset.mkdir(parents=True)
    missing = tmp_path / 'missing'
    output_root = tmp_path / 'runs'
    calls = []

    def fake_run(command, cwd, log_path, min_available_mib):
        stage = Path(command[2]).stem
        flags = dict(zip(command[3::2], command[4::2], strict=True))
        snapshot = json.loads((log_path.parents[1] / 'summary.json').read_text())
        assert any(row['status'] == 'running' and row['stage'] == stage.removeprefix('run_') for row in snapshot)
        assert log_path.is_file() and min_available_mib == 3072
        calls.append((stage, flags))
        assert cwd == run_batch.ROOT
        if stage == 'run_stage1' and flags['--input-dir'] == str(datasets[0]):
            return '执行失败（退出码 7）'
        if stage == 'run_guidance':
            report = Path(flags['--report-dir'])
            report.mkdir(parents=True)
            (report / 'index.html').write_text('guidance', encoding='utf-8')

    monkeypatch.setattr(run_batch, 'run_stage', fake_run)
    weights = tmp_path / 'best.pt'
    weights.write_bytes(b'weights')
    options = ['--output-root', str(output_root), '--top-n', '42', '--weights', str(weights)]
    assert run_batch.main([str(datasets[0]), str(missing), str(datasets[1]), *options]) == 1
    batch = next(output_root.iterdir())
    failed, absent, passed = json.loads((batch / 'summary.json').read_text(encoding='utf-8'))
    assert 'stage1' in failed['error'] and '7' in failed['error']
    assert absent['status'] == 'failed' and absent['report'] is None
    assert passed['status'] == 'ok' and (batch / passed['report']).is_file()
    assert failed['output_dir'] != passed['output_dir']
    assert passed['report'] in (batch / 'index.html').read_text(encoding='utf-8')
    assert [stage for stage, _ in calls] == [
        'run_stage0', 'run_stage1', 'run_stage0', 'run_stage1', 'run_stage2', 'run_guidance',
    ]
    one, two, guidance = [flags for _, flags in calls[-3:]]
    assert one['--artifact-dir'] == two['--stage1-artifact-dir']
    assert two['--report-dir'] == guidance['--stage2-report-dir']
    assert Path(one['--artifact-dir']).parent == Path(guidance['--artifact-root'])
    assert all(flags['--top-n'] == '42' for _, flags in calls)
    assert all(flags.get('--weights') == str(weights) for stage, flags in calls if stage in ('run_stage1', 'run_stage2'))

    assert run_batch.main([str(datasets[1]), *options]) == 0
    assert len(list(output_root.iterdir())) == 2 and (batch / passed['report']).is_file()
