#!/usr/bin/env python3
"""Replay the same 64K source against two Ocak binaries. Linux, local Q4_K_XL shards."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time

import coding_bench
import hot_bench
import lookup_bench
import project_bench

REVISION = '87f06f61cbf50accb38b5b7c54fdfadeb78b2944'
DIGEST = 'addd5b38f3a1e11b1d6410856fbb386e517aded1b2afcb889db23e3739c6d93b'
MODEL = 'Qwen4-35B-A3B-UD-Q4_K_XL'


def reference_cases():
    """Never use the current checkout as prompt material. Its files change every merge."""
    def source(name):
        return subprocess.check_output(['git', 'show', REVISION + ':crates/' + name],
                                       cwd=coding_bench.ROOT, text=True)
    context = source('ocak-vk/src/context.rs')
    start = (source('ocak-engine/src/expert_cache.rs') + '\n' + context)[:13000]
    text = '\n'.join([start, context] + [source('ocak-engine/src/' + name + '.rs') for name in
                                        ('qwen4_exec', 'nemochonk_exec', 'nemochonk_vk', 'cpu_exec')])[:227629]
    if hashlib.sha256(text.encode()).hexdigest() != DIGEST:
        raise ValueError('64K benchmark source changed')
    return list(coding_bench.cases(text, 1))[:5]


def reference():
    return reference_cases()[0]


def check_branches(args):
    """Restart from the saved turn, fork its history, then edit the source suffix."""
    path = args.out/'branch.jsonl'
    with path.open('x') as out, contextlib.redirect_stdout(out):
        project_bench.launch(args, 22, reference_cases())
    check_reuse([json.loads(line) for line in path.read_text().splitlines()])


def check_reuse(rows):
    if [r['case'] for r in rows] != ['initial', 'followup', 'branch', 'tail_edit', 'assembly']:
        raise ValueError('incomplete branch replay')
    if any(r['cache_n'] < 65536 for r in rows) or rows[0]['cache_n'] <= 65536 or rows[2]['cache_n'] <= 65536:
        raise ValueError('lost project or turn checkpoint')
    if any(not r['correct'] for r in rows):
        raise ValueError('wrong answer in branch replay')


def run(args, initial, trial):
    args.lookup = int(trial > 1 and not args.no_lookup)
    if trial == 0:
        files = [*args.models.glob(MODEL+'-?????-of-?????.gguf'), args.server]
        if len(files) != 3:
            raise RuntimeError('expected two model shards and one binary')
        for path in files:
            with path.open('rb') as f:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        res = subprocess.check_output(['fincore', '-bno', 'RES', '--', *files], text=True)
        if list(map(int, res.split())) != [0]*3:
            raise RuntimeError('initial residency check failed: '+res)
        (args.out/'initial-residency.txt').write_text(res)
        project_bench.launch(args, 0, [initial])
        return
    hot_bench.run(args, initial, trial)
    if trial == 1:
        shutil.copyfile(args.out/'cache/project-routes.q4', args.out/'frozen.q4')


def summarize(directory, lookup=1):
    trials = [json.loads(line) for line in (directory/'runs.jsonl').read_text().splitlines()]
    if {r['run'] for r in trials} != {0, 1, 3, 6, 8, 9} or len(trials) != 6:
        raise ValueError('incomplete trial set')
    if (directory/'initial-residency.txt').read_text().split() != ['0']*3:
        raise ValueError('invalid prefill residency')
    result = []
    for r in trials:
        i = r['run']
        if i == 0:
            if not r['correct'] or r['cache_n'] or r['prompt_n'] != 65561:
                raise ValueError('fresh prefill mismatch')
        elif i == 1:
            if r['cache_n'] != 65536 or r['predicted_n'] != 192 or any(r['resident_bytes_at_launch'].values()):
                raise ValueError('invalid predictor training restart')
            continue
        else:
            if r['prompt_n'] != 65565:
                raise ValueError('unexpected suffix length')
            lookup_bench.metrics(r, (directory/f'server-{i}.log').read_text(), lookup, False)
        result.append(dict(build=directory.name, case=r['case'], trial=i, prompt_hash=r['sha256'],
                           answer_hash=hashlib.sha256(r['answer'].encode()).hexdigest(),
                           prefill_tps=r['prompt_per_second'], first_text_s=r['launch_to_text_s'],
                           first128_tps=r.get('first_128_tps'), sustained_tps=r.get('last_256_tps'),
                           complete_s=r['launch_to_text_s']-r['ttft']+r['seconds']))
    return result


def compare(directories, output, lookup=1):
    rows = [r for d in directories for r in summarize(d, lookup)]
    for case in ('initial', 'coding', 'reverse'):
        group = [r for r in rows if r['case'] == case]
        expected = 1 if case == 'initial' else 2
        if any(sum(r['build'] == d.name for r in group) != expected for d in directories):
            raise ValueError('unexpected sample count for '+case)
        if len({r['prompt_hash'] for r in group}) != 1:
            raise ValueError('different inputs for '+case)
        for directory in directories:
            current = [r for r in group if r['build'] == directory.name]
            measure = 'prefill_tps' if case == 'initial' else 'sustained_tps'
            print(directory.name, case, 'first text s', round(statistics.median(r['first_text_s'] for r in current), 3),
                  measure, round(statistics.median(r[measure] for r in current), 3))
        if len({r['answer_hash'] for r in group}) != 1:
            print('Review differing outputs for', case)
    lookup_bench.write_csv(output, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline', 'candidate', 'models', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--port', type=int, default=18092)
    parser.add_argument('--no-lookup', action='store_true', help='control for repetitive answers')
    parser.add_argument('--check-branches', action='store_true', help='check turn and prefix reuse after timing')
    args = parser.parse_args()
    args.model, args.tokens, args.decode_tokens = MODEL, 65536, 512
    args.cold_files = args.compact = True
    root = args.out
    root.mkdir(mode=0o700)
    initial = reference()
    os.environ.update(OCAK_MTP_PROFILE='1', OCAK_EXPERT_PROFILE='0')
    for name in ('baseline', 'candidate'):
        os.environ.pop('OCAK_QWEN4_HOT', None)
        args.out = root/name
        args.out.mkdir(mode=0o700)
        args.server = getattr(args, name)
        for trial in (0, 1, 3, 6, 9, 8):
            with (args.out/'runs.jsonl').open('a') as f, contextlib.redirect_stdout(f):
                run(args, initial, trial)
            time.sleep(7)
        if args.check_branches:
            check_branches(args)
    compare([root/'baseline', root/'candidate'], root/'comparison.csv', int(not args.no_lookup))


if __name__ == '__main__':
    main()
