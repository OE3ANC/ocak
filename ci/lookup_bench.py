#!/usr/bin/env python3
"""Paired cold Q4 lookup trials with separate Vulkan expert-cache snapshots."""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

import hot_bench
import project_bench


def intervals(log):
    """Cumulative GPU counters include rejected drafts. Difference by layer."""
    previous = {}
    for line in log.splitlines():
        if not line.startswith('[expert-profile] '):
            continue
        data = {k: int(v) for k, v in re.findall(r'(\w+)=(\d+)', line)}
        layer = data['layer']
        old = previous.get(layer)
        previous[layer] = data
        if not old:
            continue
        n = data['generated'] - old['generated']
        hits = data['hits'] - old['hits']
        misses = data['misses'] - old['misses']
        if n <= 0 or min(hits, misses) < 0 or hits + misses == 0:
            raise ValueError('invalid GPU counter delta')
        yield dict(layer=layer, slots=data['slots'], start=old['generated'], end=data['generated'],
                   hits=hits, misses=misses, fill_bytes=misses * data['bytes_per_miss'])


def metrics(row, log, lookup, profile):
    match = re.search(r'lookup_drafted=(\d+) lookup_accepted=(\d+)', log)
    loaded = re.search(r'background steps=(\d+) .*remaining=0', log)
    hints = re.search(r'\[q4-predict\] ahead=\d+ hints=(\d+)', log)
    if not match or not loaded or not hints or int(hints[1]) == 0:
        raise ValueError('missing lookup, load completion or predictor data')
    drafted, accepted = map(int, match.groups())
    if bool(drafted) != bool(lookup) or accepted > drafted:
        raise ValueError('unexpected drafting state')
    if row['cache_n'] != 65536 or row['predicted_n'] != 512 or len(row['marks']) != 512:
        raise ValueError('invalid restored length or stream')
    if any(row['resident_bytes_at_launch'].values()):
        raise ValueError('files were resident')
    data = {k: row[k] for k in ('run', 'case', 'launch_to_text_s', 'first_128_tps',
                                'last_256_tps', 'last_128_tps', 'sha256')}
    data.update(lookup=int(lookup), profile=int(profile), drafted=drafted, accepted=accepted,
                background_steps=int(loaded[1]), hints=int(hints[1]),
                output_hash=hashlib.sha256(row['answer'].encode()).hexdigest())
    layers = [dict(run=row['run'], case=row['case'], lookup=int(lookup), **item)
              for item in intervals(log)]
    if bool(layers) != bool(profile):
        raise ValueError('unexpected profiling state')
    return data, layers


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('server', 'models', 'out'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--model', default='Qwen4-35B-A3B-UD-Q4_K_XL')
    parser.add_argument('--port', type=int, default=18092)
    args = parser.parse_args()
    args.tokens, args.cold_files, args.decode_tokens, args.compact = 65536, True, 512, True
    args.out.mkdir(mode=0o700)
    os.environ.update(OCAK_MTP_PROFILE='1', OCAK_EXPERT_PROFILE='0')
    os.environ.pop('OCAK_QWEN4_HOT', None)
    args.lookup = 0
    initial = project_bench.launch(args, 0, None, initial_only=True)[0]
    time.sleep(7)
    hot_bench.run(args, initial, 1)
    shutil.copyfile(args.out / 'cache/project-routes.q4', args.out / 'frozen.q4')
    runs, counters = [], []
    # Reuse the predictor-only trial positions from the compact weight benchmark.
    # Reverse the order on the second pair. Final four are diagnostic only.
    for i, trial in enumerate((3, 8, 6, 9, 11, 16, 14, 17, 19, 24, 22, 25)):
        time.sleep(7)
        args.lookup = int(i in (1, 2, 4, 7, 9, 10))
        profile = i >= 8
        os.environ['OCAK_EXPERT_PROFILE'] = str(int(profile))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            row = hot_bench.run(args, initial, trial)
        row.update(lookup=args.lookup, profile=profile)
        print(json.dumps(row), flush=True)
        data, layers = metrics(row, (args.out / f'server-{trial}.log').read_text(), args.lookup, profile)
        runs.append(data)
        counters.extend(layers)
    write_csv(args.out / 'runs.csv', runs)
    write_csv(args.out / 'layers.csv', counters)
    for case in ('coding', 'reverse'):
        if len({(r['sha256'], r['output_hash']) for r in runs if r['case'] == case}) != 1:
            print(f'Warning: {case} prompt or output changed', file=sys.stderr)


if __name__ == '__main__':
    main()
