#!/usr/bin/env python3
"""Measure a cold project prefill and subsequent process restarts on a loopback Ocak server."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

from coding_bench import ROOT, cases, count, fixture, request


def workload(args):
    source = fixture(13000) + '\n' + '\n'.join(
        (ROOT / 'crates' / f).read_text() for f in (
            'ocak-vk/src/context.rs', 'ocak-engine/src/qwen4_exec.rs',
            'ocak-engine/src/nemochonk_exec.rs', 'ocak-engine/src/nemochonk_vk.rs',
            'ocak-engine/src/cpu_exec.rs'))
    lo, hi = 0, len(source)
    while lo < hi:
        mid = (lo + hi) // 2
        if count(args, source[:mid]) < args.tokens - 37:
            lo = mid + 1
        else:
            hi = mid
    group = list(cases(source[:lo], 1))
    return [group[i] for i in (0, 3, 5, 6)]


def launch(args, trial, tasks):
    env = dict(os.environ, OCAK_QWEN4_PROJECT_DIR=str(args.out.resolve() / 'cache'),
               OCAK_QWEN4_CHECKPOINT_MB='512', OCAK_QWEN4_TIMINGS='1',
               OCAK_QWEN4_SHORT_PREFILL='1', OCAK_DISABLE_MTP='1', OCAK_PROMPT_LOOKUP='0')
    cmd = [str(args.server.resolve()), '--port', str(args.port), '--host', '127.0.0.1',
           '--models-dir', str(args.models.resolve()), '--max-ctx', str(args.tokens + 1024)]
    log = args.out / f'server-{trial}.log'
    with log.open('x') as out:
        start = time.monotonic()
        p = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=env)
        try:
            while time.monotonic() - start < 30 and p.poll() is None:
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{args.port}/v1/models', timeout=2) as r:
                        assert args.model in [m['id'] for m in json.load(r)['data']]
                    break
                except OSError:
                    time.sleep(.05)
            else:
                raise RuntimeError(f'server failed to start, see {log}')
            ready = time.monotonic() - start
            if tasks is None:
                tasks = workload(args)
            for name, messages, expected in tasks:
                buf = io.StringIO()
                sent = time.monotonic()
                with contextlib.redirect_stdout(buf):
                    request(args, name, messages, expected, trial)
                row = json.loads(buf.getvalue())
                row.update(pid=p.pid, ready_s=ready, launch_to_text_s=sent-start+row['ttft'])
                try:
                    counters = dict(line.split(': ') for line in Path(f'/proc/{p.pid}/io').read_text().splitlines())
                    row['process_read_bytes'] = int(counters['read_bytes'])
                except (OSError, KeyError, ValueError):
                    pass
                print(json.dumps(row), flush=True)
                if name == 'initial':
                    if row['cache_n'] != (args.tokens if trial else 0):
                        raise RuntimeError('unexpected cache hit length')
                    if not (args.out / 'cache/project.q4').is_file():
                        raise RuntimeError(f'checkpoint not written, see {log}')
            return tasks
        finally:
            p.terminate()
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server', type=Path, required=True)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='new directory for logs and private checkpoint')
    parser.add_argument('--model', default='Qwen4-35B-A3B-UD-Q4_K_XL')
    parser.add_argument('--tokens', type=int, default=65536)
    parser.add_argument('--port', type=int, default=18092)
    parser.add_argument('--restarts', type=int, default=3)
    args = parser.parse_args()
    if args.tokens < 4096 or args.tokens % 512 or args.restarts < 1:
        parser.error('use a multiple of 512 >= 4096 and at least one restart')
    args.out.mkdir(mode=0o700)
    tasks = None
    for run in range(args.restarts + 1):
        tasks = launch(args, run, tasks)
