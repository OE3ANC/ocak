#!/usr/bin/env python3
"""Replay fixed coding conversations against a local Ocak daemon. JSONL on stdout."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def fixture(chars):
    # Use unchanged sources so a patch in engine.rs cannot alter the workload.
    files = ['ocak-engine/src/expert_cache.rs', 'ocak-vk/src/context.rs',
             'ocak-engine/src/qwen4_vk.rs', 'ocak-engine/src/nemochonk_vk.rs']
    text = '\n'.join((ROOT / 'crates' / f).read_text() for f in files)
    if chars > len(text):
        raise ValueError('fixture too short')
    return text[:chars]


def cases(code, run):
    system = dict(role='system', content=f'Review batch {run}. Give only the requested value, without explanation.')
    def user(text):
        return dict(role='user', content=text)
    def question(text):
        return [system, user('Rust source excerpt:\n' + code + '\nEnd of excerpt.\n' + text)]
    base = question('What is the decimal value of MAX_IDS?')
    history = base + [dict(role='assistant', content='32')]
    yield 'initial', base, '32'
    yield 'followup', history + [user('What is MAX_IDS plus one in decimal?')], '33'
    yield 'branch', history + [user('What is MAX_IDS minus one in decimal?')], '31'
    yield 'tail_edit', question('What is the decimal value of TARGET_INKLING?'), '24'
    yield 'assembly', question('x86-64: mov eax, 7; lea eax, [rax + rax*2]; ret. Decimal EAX?'), '21'
    # Replay an existing tool result. No tool is executed by this harness.
    tool = history + [user('Read the constant BUILD_ID and return its decimal value.'),
                      dict(role='assistant', content='', tool_calls=[dict(id='call_1', type='function',
                           function=dict(name='read_constant', arguments='{"name":"BUILD_ID"}'))])]
    for n in (71, 83):
        yield 'tool_' + str(n), tool + [dict(role='tool', tool_call_id='call_1', content=f'BUILD_ID = {n}')], str(n)
    changed = code.replace('MAX_IDS: usize = 32', 'MAX_IDS: usize = 47', 1)
    assert changed != code
    yield 'early_edit', [system, user('Rust source excerpt:\n' + changed +
                                     '\nEnd of excerpt.\nWhat is the decimal value of MAX_IDS?')], '47'


def stream_metrics(marks, tokens):
    """Rates use only intervals within the specified window, excluding startup."""
    if len(marks) != tokens or tokens < 128:
        return {}
    first = marks[:128]
    gaps = sorted((b - a) * 1000 for a, b in zip(first, first[1:]))
    if first[-1] <= first[0] or marks[-1] <= marks[-128]:
        return {}
    result = dict(first_128_tps=127 / (first[-1] - first[0]),
                  first_128_p95_ms=gaps[math.ceil(0.95 * len(gaps)) - 1],
                  first_128_max_ms=gaps[-1],
                  first_128_sd_ms=statistics.pstdev(gaps),
                  last_128_tps=127 / (marks[-1] - marks[-128]))
    if tokens >= 256:
        # Include the 128 -> 129 transition when checking for a transfer spike.
        late_gaps = sorted((b - a) * 1000 for a, b in zip(marks[127:255], marks[128:256]))
        result['second_128_p95_ms'] = late_gaps[math.ceil(0.95 * len(late_gaps)) - 1]
        result['second_128_max_ms'] = late_gaps[-1]
        if marks[255] > marks[128]:
            result['second_128_tps'] = 127 / (marks[255] - marks[128])
        result['last_256_tps'] = 255 / (marks[-1] - marks[-256])
    return result


def request(args, name, messages, expected, run, *, decode_tokens=0):
    payload = dict(model=args.model, messages=messages, temperature=0, max_tokens=decode_tokens or 16,
                   reasoning_effort='none', stream=True)
    data = json.dumps(payload).encode()
    req = urllib.request.Request(f'http://127.0.0.1:{args.port}/v1/chat/completions',
                                 data, {'Content-Type': 'application/json'})
    start = time.monotonic()
    first = timings = None
    marks = []
    text = ''
    with urllib.request.urlopen(req, timeout=1200) as response:
        for line in response:
            if not line.startswith(b'data:'):
                continue
            body = line[5:].strip()
            if body == b'[DONE]':
                break
            event = json.loads(body)
            if 'error' in event:
                raise RuntimeError(event['error'])
            timings = event.get('timings', timings)
            for choice in event['choices']:
                content = choice['delta'].get('content') or ''
                if content and (decode_tokens or first is None):
                    elapsed = time.monotonic() - start
                    if first is None:
                        first = elapsed
                    if decode_tokens:
                        marks.append(round(elapsed, 6))
                text += content
    if timings is None:
        raise RuntimeError('missing final timings')
    correct = text.strip() == expected
    extra = {}
    if decode_tokens:
        # Content events can carry multiple tokens. Only report token-window rates
        # when this numeric stream yielded exactly one event per generated token.
        correct = expected is not None and bool(text) and expected.startswith(text) and timings['predicted_n'] == decode_tokens
        extra['marks'] = marks
        extra.update(stream_metrics(marks, decode_tokens))
        if expected is None:
            # Open-ended code generation. Check completion separately from semantics.
            correct = None
        else:
            expected = expected[:len(text)]
    print(json.dumps(dict(case=name, run=run, sha256=hashlib.sha256(data).hexdigest(),
                          ttft=first, seconds=time.monotonic()-start, answer=text.strip(),
                          expected=expected, correct=correct, **extra, **timings)), flush=True)
    return timings['prompt_n']


def count(args, text):
    payload = dict(model=args.model, messages=[dict(role='user', content=text)], max_tokens=16)
    req = urllib.request.Request(f'http://127.0.0.1:{args.port}/v1/messages/count_tokens',
                                 json.dumps(payload).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=60) as response:
        return json.load(response)['input_tokens']


def ladder(args):
    # Grow a shared Rust prefix. Use the server tokenizer and check the rendered length too.
    source = fixture(13000) + '\n' + '\n'.join(
        (ROOT / 'crates' / f).read_text() for f in (
            'ocak-vk/src/context.rs', 'ocak-engine/src/qwen4_exec.rs',
            'ocak-engine/src/nemochonk_exec.rs', 'ocak-engine/src/nemochonk_vk.rs',
            'ocak-engine/src/cpu_exec.rs'))
    for k in args.ladder:
        target = k * 1024
        lo, hi = 0, len(source)
        while lo < hi:
            mid = (lo + hi) // 2
            n = count(args, source[:mid])
            if n < target - 50:
                lo = mid + 1
            else:
                hi = mid
        group = list(cases(source[:lo], 1))
        # Keep the document intact across levels. Run the destructive early edit last.
        for name, messages, expected in group[:-1]:
            repeats = args.rounds if name == 'branch' else 1
            for i in range(repeats):
                label = name if i == 0 else f'{name}_{i+1}'
                n = request(args, label, messages, expected, k)
                if not target - 96 <= n <= target + 160:
                    raise RuntimeError(f'{k}K request has {n} tokens; check context limit and source length')
    request(args, *list(cases(source[:13000], 1))[-1], -1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=18092)
    parser.add_argument('--model', default='Qwen4-35B-A3B-UD-Q4_K_XL')
    parser.add_argument('--chars', type=int, default=13000)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--ladder', type=int, nargs='+', help='progressive context sizes in Ki tokens, e.g. 4 16 32 64')
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error('--rounds must be positive')
    if args.ladder and (args.ladder != sorted(set(args.ladder)) or args.ladder[0] < 2):
        parser.error('--ladder must contain increasing, distinct sizes of at least 2 Ki tokens')
    code = fixture(args.chars)
    request(args, 'warmup', [dict(role='user', content='Reply with the number 1 only.')], '1', 0)
    if args.ladder:
        ladder(args)
        raise SystemExit(0)
    for run in range(1, args.rounds+1):
        for case in cases(code, run):
            request(args, *case, run)
