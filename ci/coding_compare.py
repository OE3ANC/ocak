#!/usr/bin/env python3
"""Compare matching JSONL replays from coding_bench.py, excluding warmup."""
import argparse
import json
from statistics import median


def load(path):
    rows = {}
    with open(path) as src:
        for line in src:
            r = json.loads(line)
            if r['run'] == 0:
                continue
            key = r['run'], r['case']
            if key in rows or r['ttft'] is None:
                raise ValueError(f'{path}: duplicate or missing first text for {key}')
            rows[key] = r
    return rows


def compare(original, patched):
    if not original or original.keys() != patched.keys():
        raise ValueError('missing or unmatched requests')
    for key, a in original.items():
        b = patched[key]
        if (a['sha256'], a['prompt_n']) != (b['sha256'], b['prompt_n']):
            raise ValueError(f'unmatched input for {key}')
    print('| Case | Original TTFT (s) | Patched TTFT (s) | Original cached | Patched cached |')
    print('|---|---:|---:|---:|---:|')
    for case in dict.fromkeys(k[1] for k in original):
        def mid(rows, field):
            return median(row[field] for (_, c), row in rows.items() if c == case)
        print(f"| {case} | {mid(original,'ttft'):.2f} | {mid(patched,'ttft'):.2f} | "
              f"{mid(original,'cache_n'):g} | {mid(patched,'cache_n'):g} |")
    for label, rows in [('Original', original), ('Patched', patched)]:
        total = sum(r['seconds'] for r in rows.values())
        correct = sum(r['correct'] for r in rows.values())
        print(f'\n{label} took {total:.2f} s and matched {correct}/{len(rows)} expected answers.')
    changed = [key for key, row in original.items() if row['answer'] != patched[key]['answer']]
    print(f'\nChanged answers: {changed}')
    if any(row['correct'] and not patched[key]['correct'] for key, row in original.items()):
        raise SystemExit('answer regression')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original')
    parser.add_argument('patched')
    args = parser.parse_args()
    a, b = load(args.original), load(args.patched)
    if (-1, 'early_edit') in a:
        if a.keys() != b.keys():
            raise SystemExit('unmatched ladder requests')
        for level in dict.fromkeys(k[0] for k in a):
            print(f'\n### {level}K' if level > 0 else '\n### Early edit control')
            compare(*({k: r for k, r in rows.items() if k[0] == level} for rows in (a, b)))
    else:
        compare(a, b)
