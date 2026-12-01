import json
from pathlib import Path
from subprocess import CalledProcessError

from scripts import run_batch


def test_batch_isolates_same_name_inputs_and_continues_after_failure(tmp_path, monkeypatch):
    datasets = [tmp_path / parent / '同名 数据' for parent in ('first', 'second')]
    for dataset in datasets:
        dataset.mkdir(parents=True)
    missing = tmp_path / 'missing'
    output_root = tmp_path / 'runs'
    calls = []

    def fake_run(command, *, cwd, check):
        stage = Path(command[1]).stem
        flags = dict(zip(command[2::2], command[3::2], strict=True))
        calls.append((stage, flags))
        assert cwd == run_batch.ROOT and check
        if stage == 'run_stage1' and flags['--input-dir'] == str(datasets[0]):
            raise CalledProcessError(7, command)
        if stage == 'run_guidance':
            report = Path(flags['--report-dir'])
            report.mkdir(parents=True)
            (report / 'index.html').write_text('guidance', encoding='utf-8')

    monkeypatch.setattr(run_batch.subprocess, 'run', fake_run)
    options = ['--output-root', str(output_root), '--top-n', '42']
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

    assert run_batch.main([str(datasets[1]), *options]) == 0
    assert len(list(output_root.iterdir())) == 2 and (batch / passed['report']).is_file()
