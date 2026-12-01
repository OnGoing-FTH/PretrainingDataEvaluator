#!/usr/bin/env python3
"""按数据目录独立执行 Stage 0–2 和 Guidance。"""
from __future__ import annotations

import argparse
import html
import json
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _commands(dataset: Path, output: Path, top_n: int):
    artifacts, reports = output / 'artifacts', output / 'reports'
    for stage in ('stage0', 'stage1', 'stage2'):
        args = ['--input-dir', dataset, '--artifact-dir', artifacts / stage,
                '--report-dir', reports / stage, '--top-n', top_n]
        if stage == 'stage2':
            args.extend(['--stage1-artifact-dir', artifacts / 'stage1'])
        yield stage, args
    yield 'guidance', ['--artifact-root', artifacts, '--stage2-report-dir', reports / 'stage2',
                       '--report-dir', reports / 'guidance', '--top-n', top_n]


def _write_summary(run_dir: Path, results: list[dict]) -> None:
    (run_dir / 'summary.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    rows = []
    for result in results:
        status = '<a href="{}">打开图集</a>'.format(html.escape(result['report'], quote=True)) if result['report'] else html.escape(result['error'])
        rows.append(f'<tr><td>{html.escape(result["input_dir"])}</td><td>{status}</td></tr>')
    (run_dir / 'index.html').write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>批量审查报告</title>'
        '<style>body{font:18px system-ui;margin:2rem}th,td{padding:.6rem;text-align:left;border-bottom:1px solid #ccc}</style>'
        '<h1>批量审查报告</h1><table><thead><tr><th>数据目录</th><th>结果</th></tr></thead><tbody>'
        + ''.join(rows) + '</tbody></table></html>', encoding='utf-8')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', type=Path, help='包含原图和标注的数据目录，可传多个')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'outputs' / 'runs')
    parser.add_argument('--top-n', type=int, default=100, help='各阶段和图集的展示上限（1–300）')
    args = parser.parse_args(argv)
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
        output = run_dir / f'{i:02d}-{slug}'
        result = dict(input_dir=str(dataset), output_dir=output.name, status='failed', report=None, error=None)
        if not dataset.is_dir():
            result['error'] = '输入目录不存在或不是目录'
        else:
            for stage, stage_args in _commands(dataset, output, args.top_n):
                print(f'[{i}/{len(args.datasets)}] {dataset} → {stage}', flush=True)
                command = [sys.executable, str(ROOT / 'scripts' / f'run_{stage}.py'), *map(str, stage_args)]
                try:
                    subprocess.run(command, cwd=ROOT, check=True)
                except subprocess.CalledProcessError as exc:
                    result['error'] = f'{stage} 执行失败（退出码 {exc.returncode}）'
                    break
                except OSError as exc:
                    result['error'] = f'{stage} 无法启动：{exc}'
                    break
            else:
                report = output / 'reports' / 'guidance' / 'index.html'
                if report.is_file():
                    result.update(status='ok', report=report.relative_to(run_dir).as_posix())
                else:
                    result['error'] = '未找到 Guidance 报告入口'
        results.append(result)
        if result['error']:
            print(f'{dataset}: {result["error"]}', file=sys.stderr, flush=True)
        _write_summary(run_dir, results)

    succeeded = sum(result['status'] == 'ok' for result in results)
    print(f'批次完成：成功 {succeeded}，失败 {len(results) - succeeded}。')
    print(f'批次报告：{run_dir / "index.html"}')
    return int(succeeded != len(results))


if __name__ == '__main__':
    raise SystemExit(main())
