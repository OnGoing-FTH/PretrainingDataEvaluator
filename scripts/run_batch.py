#!/usr/bin/env python3
"""按数据目录独立执行 Stage 0–2 和 Guidance。"""
from __future__ import annotations

import argparse
import html
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

if __package__:
    from .batch_monitor import run_stage
else:
    from batch_monitor import run_stage

ROOT = Path(__file__).resolve().parents[1]


def _commands(dataset: Path, output: Path, top_n: int, weights: Path | None = None):
    artifacts, reports = output / 'artifacts', output / 'reports'
    for stage in ('stage0', 'stage1', 'stage2'):
        args = ['--input-dir', dataset, '--artifact-dir', artifacts / stage,
                '--report-dir', reports / stage, '--top-n', top_n]
        if weights and stage in ('stage1', 'stage2'):
            args.extend(['--weights', weights])
        if stage == 'stage2':
            args.extend(['--stage1-artifact-dir', artifacts / 'stage1'])
        yield stage, args
    yield 'guidance', ['--artifact-root', artifacts, '--stage2-report-dir', reports / 'stage2',
                       '--report-dir', reports / 'guidance', '--top-n', top_n]


def _write_summary(run_dir: Path, results: list[dict]) -> None:
    def publish(name, text):
        pending = run_dir / (name + '.tmp')
        pending.write_text(text, encoding='utf-8')
        pending.replace(run_dir / name)

    publish('summary.json', json.dumps(results, ensure_ascii=False, indent=2))
    rows = []
    for result in results:
        status = html.escape(result['error'] or result['stage'] or '等待运行')
        if result['status'] == 'running':
            status = '最后记录：' + status + '（未记录结束）'
        if result['report']:
            status = f'<a href="{html.escape(result["report"], quote=True)}">打开图集</a>'
        if result['log']:
            status += f' · <a href="{html.escape(result["log"], quote=True)}">运行日志</a>'
        rows.append(f'<tr><td>{html.escape(result["input_dir"])}</td><td>{status}</td></tr>')
    publish('index.html',
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>批量审查报告</title>'
        '<style>body{font:18px system-ui;margin:2rem}th,td{padding:.6rem;text-align:left;border-bottom:1px solid #ccc}</style>'
        '<h1>批量审查报告</h1><table><thead><tr><th>数据目录</th><th>结果</th></tr></thead><tbody>'
        + ''.join(rows) + '</tbody></table></html>')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', type=Path, help='包含原图和标注的数据目录，可传多个')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'outputs' / 'runs')
    parser.add_argument('--top-n', type=int, default=100, help='各阶段和图集的展示上限（1–300）')
    parser.add_argument('--min-available-mib', type=int, default=3072, help='Linux 可用内存保护线（MiB，0 关闭）')
    parser.add_argument('--weights', type=Path, default=None, help='Stage 1/2 使用的本地 DINOv2 backbone 权重')
    args = parser.parse_args(argv)
    if args.min_available_mib < 0:
        parser.error('--min-available-mib 不可为负数')
    if args.weights and not args.weights.expanduser().is_file():
        parser.error(f'权重文件不存在：{args.weights}')
    if not 1 <= args.top_n <= 300:
        parser.error('--top-n 必须在 1–300 之间')

    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now().strftime('%Y%m%d-%H%M%S-')
    run_dir = Path(tempfile.mkdtemp(prefix=prefix, dir=output_root))
    results = []
    for i, supplied in enumerate(args.datasets, 1):
        dataset = supplied.expanduser().resolve()
        # 目录名仅供显示和定位；序号区分同名输入。
        slug = ''.join(c if c.isalnum() or c in '-_' else '_' for c in dataset.name)[:48] or 'dataset'
        results.append(dict(input_dir=str(dataset), output_dir=f'{i:02d}-{slug}', status='pending',
                            report=None, error=None, stage=None, log=None))
    _write_summary(run_dir, results)
    print(f'批次报告：{run_dir / "index.html"}', flush=True)
    for i, result in enumerate(results, 1):
        dataset = Path(result['input_dir'])
        output = run_dir / result['output_dir']
        if not dataset.is_dir():
            result['error'] = '输入目录不存在或不是目录'
        else:
            output.mkdir()
            log = output / 'run.log'
            log.touch()
            result.update(status='running', log=log.relative_to(run_dir).as_posix())
            for stage, stage_args in _commands(dataset, output, args.top_n, args.weights.expanduser().resolve() if args.weights else None):
                result['stage'] = stage
                _write_summary(run_dir, results)
                print(f'[{i}/{len(args.datasets)}] {dataset} → {stage}', flush=True)
                command = [sys.executable, '-u', str(ROOT / 'scripts' / f'run_{stage}.py'), *map(str, stage_args)]
                try:
                    error = run_stage(command, ROOT, log, args.min_available_mib)
                except OSError as exc:
                    error = f'无法启动或写日志：{exc}'
                except KeyboardInterrupt:
                    result.update(status='interrupted', error=f'{stage} 已中断')
                    _write_summary(run_dir, results)
                    return 130
                if error:
                    result['error'] = f'{stage}：{error}'
                    break
            else:
                report = output / 'reports' / 'guidance' / 'index.html'
                if report.is_file():
                    result.update(status='ok', report=report.relative_to(run_dir).as_posix())
                else:
                    result['error'] = '未找到 Guidance 报告入口'
        if result['error']:
            result['status'] = 'failed'
            print(f'{dataset}: {result["error"]}', file=sys.stderr, flush=True)
        _write_summary(run_dir, results)

    succeeded = sum(result['status'] == 'ok' for result in results)
    print(f'批次完成：成功 {succeeded}，失败 {len(results) - succeeded}。')
    print(f'批次报告：{run_dir / "index.html"}')
    return int(succeeded != len(results))


if __name__ == '__main__':
    raise SystemExit(main())
