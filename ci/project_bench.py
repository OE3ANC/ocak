#!/usr/bin/env python3
"""Measure a cold project prefill and subsequent process restarts on a loopback Ocak server."""
import argparse
import contextlib
import copy
import io
import re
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


def decode_case(initial):
    """Keep the original document and change the question for a long greedy stream."""
    messages = copy.deepcopy(initial[1])
    prefix, _ = messages[-1]['content'].rsplit('\n', 1)
    messages[-1]['content'] = prefix + '\nList integers 1 through 999 separated by commas.'
    return ('decode', messages, ','.join(map(str, range(1, 1000))))


def cold_files(args):
    """Only evict the explicitly named model shards, benchmark checkpoint and server."""
    if Path(args.model).name != args.model or not args.model:
        raise ValueError('cold-file mode requires a local model name')
    pattern = re.compile(re.escape(args.model) + r'-[0-9]{5}-of-[0-9]{5}\.gguf')
    shards = sorted(p for p in args.models.iterdir() if pattern.fullmatch(p.name))
    if not shards:
        shards = [args.models / (args.model + '.gguf')]
    files = shards + [args.out / 'cache/project.q4', args.server]
    for name in ('project-tail.q4', 'project-routes.q4', 'project-heat.q4', 'project-hot.q4'):
        companion = args.out / 'cache' / name
        if companion.exists():
            files.append(companion)
    # The server fsyncs its own checkpoints. No global sync or cache flush.
    for path in files:
        with path.open('rb') as f:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    values = subprocess.check_output(['fincore', '-bno', 'RES', '--', *files], text=True)
    resident = list(map(int, values.split()))
    if len(resident) != len(files) or any(resident):
        raise RuntimeError(f'cold cache not verified, resident bytes {resident}')
    return dict(zip((p.name for p in files), resident))


def launch(args, trial, tasks, *, initial_only=False):
    env = dict(os.environ, OCAK_QWEN4_PROJECT_DIR=str(args.out.resolve() / 'cache'),
               OCAK_QWEN4_CHECKPOINT_MB='512', OCAK_QWEN4_TIMINGS='1',
               OCAK_QWEN4_SHORT_PREFILL='1', OCAK_DISABLE_MTP='1', OCAK_PROMPT_LOOKUP=str(getattr(args, 'lookup', 0)))
    cmd = [str(args.server.resolve()), '--port', str(args.port), '--host', '127.0.0.1',
           '--models-dir', str(args.models.resolve()), '--max-ctx', str(args.tokens + 1024)]
    log = args.out / f'server-{trial}.log'
    with log.open('x') as out:
        residency = cold_files(args) if trial and args.cold_files else None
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
                if initial_only:
                    tasks = tasks[:1]
            for name, messages, expected in tasks:
                buf = io.StringIO()
                sent = time.monotonic()
                with contextlib.redirect_stdout(buf):
                    request(args, name, messages, expected, trial,
                            decode_tokens=args.decode_tokens if name in ('decode', 'coding', 'reverse') else 0)
                row = json.loads(buf.getvalue())
                row.update(pid=p.pid, ready_s=ready, launch_to_text_s=sent-start+row['ttft'])
                try:
                    counters = dict(line.split(': ') for line in Path(f'/proc/{p.pid}/io').read_text().splitlines())
                    row['process_read_bytes'] = int(counters['read_bytes'])
                except (OSError, KeyError, ValueError):
                    pass
                if residency is not None:
                    row['resident_bytes_at_launch'] = residency
                print(json.dumps(row), flush=True)
                if name == 'decode' and (not row['correct'] or row['cache_n'] != args.tokens):
                    raise RuntimeError('unexpected decode stream or cache hit length')
                if name == 'initial':
                    expected_hit = args.tokens if trial else 0
                    tail = args.out / 'cache/project-tail.q4'
                    if trial and os.environ.get('OCAK_QWEN4_PROJECT_TAIL') == '1' and tail.exists():
                        with tail.open('rb') as f:
                            expected_hit = int.from_bytes(f.read(16)[8:], 'little')
                        if not args.tokens < expected_hit < row['prompt_n']:
                            raise RuntimeError('invalid project extension length')
                    if row['cache_n'] != expected_hit:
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
    parser.add_argument('--cold-files', action='store_true',
                        help='Linux only. Evict the selected GGUF shards, test binary and checkpoint before each restart and verify with fincore')
    parser.add_argument('--followups-at-ends', action='store_true',
                        help='check follow-up requests on the initial prefill and first and last restarts only')
    parser.add_argument('--decode-tokens', type=int, default=0,
                        help='after each short restart, launch another process for a fixed-length numeric stream (max 768)')
    args = parser.parse_args()
    if not 0 <= args.decode_tokens <= 768:
        parser.error('decode length must be 0 through 768')
    if args.tokens < 4096 or args.tokens % 512 or args.restarts < 1:
        parser.error('use a multiple of 512 >= 4096 and at least one restart')
    args.out.mkdir(mode=0o700)
    tasks = None
    for run in range(args.restarts + 1):
        if args.followups_at_ends and 1 < run < args.restarts:
            launch(args, run, tasks[:1])
        else:
            tasks = launch(args, run, tasks)
        if run and args.decode_tokens:
            launch(args, args.restarts + run, [decode_case(tasks[0])])
