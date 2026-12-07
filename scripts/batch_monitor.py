"""将阶段输出直接落盘，周期性记录 Linux/WSL 内存并执行软保护。"""
import subprocess
import time
from datetime import datetime
from pathlib import Path


def _fields(path):
    try:
        return {key: int(parts[0]) for line in Path(path).read_text().splitlines()
                if ':' in line for key, value in [line.split(':', 1)]
                for parts in [value.split()] if parts and parts[0].isdigit()}
    except OSError:
        return {}


def _sample(pid):
    system = _fields('/proc/meminfo')
    process = _fields(f'/proc/{pid}/status') if pid is not None else {}
    available = system.get('MemAvailable')
    swap = system['SwapTotal'] - system['SwapFree'] if {'SwapTotal', 'SwapFree'} <= system.keys() else None
    return process.get('VmRSS'), process.get('VmHWM'), available, swap


def run_stage(command, cwd, log_path, min_available_mib):
    start = time.monotonic()

    def note(log, text):
        log.write(f'\n[{datetime.now().isoformat(timespec="seconds")}] {text}\n'.encode())

    def memory(log, pid):
        rss, peak, available, swap = _sample(pid)
        stats = ' '.join(f'{key}={value / 1024:.0f}MiB' for key, value in
                         [('RSS', rss), ('PeakRSS', peak), ('MemAvailable', available), ('SwapUsed', swap)] if value is not None)
        note(log, f'elapsed={time.monotonic() - start:.1f}s {stats}')
        if min_available_mib and available is not None and available < min_available_mib * 1024:
            return f'可用内存低于 {min_available_mib} MiB，已触发保护'
        return None

    with log_path.open('ab', buffering=0) as log:
        note(log, f'Start {command[2]}')
        warning = memory(log, None)
        if warning:
            note(log, warning)
            return warning
        with subprocess.Popen(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT) as child:
            next_sample = time.monotonic()
            try:
                while True:
                    try:
                        code = child.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        if time.monotonic() >= next_sample:
                            warning = memory(log, child.pid)
                            if warning:
                                note(log, warning)
                                _stop(child)
                                return warning
                            next_sample = time.monotonic() + 2
                    else:
                        memory(log, None)
                        note(log, f'Exit {code}')
                        return f'执行失败（退出码 {code}）' if code else None
            except KeyboardInterrupt:
                note(log, 'Interrupted')
                _stop(child)
                raise


def _stop(child):
    child.terminate()
    try:
        child.wait(timeout=3)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()
