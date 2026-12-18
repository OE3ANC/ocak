#!/usr/bin/env python3
"""Replay fixed coding conversations against a local Ocak daemon. JSONL on stdout."""
import argparse
import hashlib
import json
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


def request(args, name, messages, expected, run):
    payload = dict(model=args.model, messages=messages, temperature=0, max_tokens=16,
                   reasoning_effort='none', stream=True)
    data = json.dumps(payload).encode()
    req = urllib.request.Request(f'http://127.0.0.1:{args.port}/v1/chat/completions',
                                 data, {'Content-Type': 'application/json'})
    start = time.monotonic()
    first = timings = None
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
                if content and first is None:
                    first = time.monotonic() - start
                text += content
    if timings is None:
        raise RuntimeError('missing final timings')
    print(json.dumps(dict(case=name, run=run, sha256=hashlib.sha256(data).hexdigest(),
                          ttft=first, seconds=time.monotonic()-start, answer=text.strip(),
                          expected=expected, correct=text.strip()==expected, **timings)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=18092)
    parser.add_argument('--model', default='Qwen4-35B-A3B-UD-Q4_K_XL')
    parser.add_argument('--chars', type=int, default=13000)
    parser.add_argument('--rounds', type=int, default=3)
    args = parser.parse_args()
    code = fixture(args.chars)
    request(args, 'warmup', [dict(role='user', content='Reply with the number 1 only.')], '1', 0)
    for run in range(1, args.rounds+1):
        for case in cases(code, run):
            request(args, *case, run)
