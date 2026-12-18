#!/usr/bin/env python3
"""Train on two streams, then alternate cold predictor and packed-weight runs."""
import argparse
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import re
import time

import project_bench as bench

QUESTIONS = [
    ('coding', 'Write Rust wrapping_add functions for u32 constants 1 through 50, one function per constant.'),
    ('reverse', 'Translate x86 mov eax,edi; xor eax,N; ret to C for N=1..50. One complete function per N.'),
    ('coding', 'Write Rust rotate_left functions for u64 shifts 1 through 60, one function per shift.'),
    ('reverse', 'Translate x86 mov eax,edi; rol eax,N; ret to C for N=1..31. One complete function per N.'),
]


COMPACT = [
    ('coding', 'Rust u32 wrapping_add functions, one per constant 1..50.'),
    ('reverse', 'x86 xor eax,N to C. Separate functions N=1..50.'),
    ('coding', 'Rust u64 rotate_left functions, one per shift 1..60.'),
    ('reverse', 'x86 rol eax,N to C. Separate functions N=1..31.'),
]


def run(args, initial, trial):
    cache = args.out / 'cache'
    profile = cache / 'project-routes.q4'
    frozen = args.out / 'frozen.q4'
    if trial <= 2:
        mode = ['learn','build'][trial-1]
        q = trial-1
    else:
        pos = (trial-3) % 8
        q = 2 + (pos // 2) % 2
        mode = 'read' if pos in (1, 2, 4, 7) else 'predict'
        with profile.open('wb') as dst:
            dst.write(frozen.read_bytes())
            dst.flush()
            os.fsync(dst.fileno())
    os.environ['OCAK_QWEN4_HOT'] = mode
    compact = getattr(args, "compact", False)
    name, question = (COMPACT if compact else QUESTIONS)[q]
    messages = copy.deepcopy(initial[1])
    prefix = messages[-1]['content'].rsplit('\n',1)[0]
    if compact:
        prefix = prefix.removesuffix('\nEnd of excerpt.')
    messages[-1]['content'] = prefix + '\n' + question
    args.decode_tokens = 192 if trial <= 2 else 512
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        bench.launch(args,trial,[(name,messages,None)])
    row = json.loads(buf.getvalue())
    log = (args.out / f'server-{trial}.log').read_text()
    hits = re.search(r'\[q4-hot\] hit_bytes=(\d+)',log)
    row.update(mode=mode, question=question, hot_bytes=int(hits[1]) if hits else 0)
    print(json.dumps(row),flush=True)
    if row['cache_n'] != args.tokens or row['predicted_n'] != args.decode_tokens:
        raise RuntimeError('invalid prefix or short stream')
    if mode == 'read' and not row['hot_bytes']:
        raise RuntimeError('no packed weights used')
    if trial == 2:
        if not (cache / 'project-hot.q4').is_file():
            raise RuntimeError('missing pack')
        with frozen.open('xb') as f:
            f.write(profile.read_bytes())
    if 'first_128_tps' not in row:
        raise RuntimeError('expected one event per token')
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('server','models','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--model',default='Qwen4-35B-A3B-UD-Q4_K_XL')
    parser.add_argument('--port',type=int,default=18092)
    parser.add_argument('--compact',action='store_true')
    args = parser.parse_args()
    args.tokens, args.cold_files, args.decode_tokens = 65536, True, 512
    args.out.mkdir(mode=0o700)
    os.environ.pop('OCAK_QWEN4_HOT',None)
    initial = bench.launch(args, 0, None, initial_only=True)[0]
    answers = {}
    for trial in range(1, 11):
        time.sleep(10)
        row = run(args, initial, trial)
        if trial >= 3:
            pair = row['sha256'], row['answer']
            if answers.setdefault(row['case'], pair) != pair:
                raise RuntimeError('prompt or answer mismatch')
