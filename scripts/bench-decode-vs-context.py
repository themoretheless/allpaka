#!/usr/bin/env python3
"""Decode rate as a function of how much context is already in the KV cache.

    scripts/bench-decode-vs-context.py --allpaka <allpaka binary> --llama-server <llama-server binary>
        --model <model.gguf> [--contexts 1000 4000 8000 12000] [--new-tokens 64] [--json out.json]

Use the chat template rendered by `allpaka serve` once per depth and replay
the exact IDs on llama-server. Each measurement uses a fresh process with
an empty cache. Alternate the order and reject divergent greedy streams.
Rates use each server's internal timers, including its own streaming costs.
"""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request

from llama_server import LlamaServer, free_port
from llama_target import MINIMUM_RATIOS, check_environment, same_accelerator, target, valid_rate


REQUEST_TIMEOUT = 300


def note(engine, words, row):
    metrics = {k: v for k, v in row.items() if k not in ('prompt_ids', 'tokens')}
    print(f'  {engine} {words} words: {metrics}', file=sys.stderr, flush=True)


def wait_ready(process, port, path):
    for _ in range(1200):
        if process.poll() is not None:
            raise SystemExit(f'server exited with {process.returncode}')
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}{path}', timeout=2) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(0.5)
    raise SystemExit('server did not become ready')


def prompt_of(words):
    return 'Summarise this list in one sentence: ' + ' '.join(f'item{i}' for i in range(words))


def run_allpaka(binary, model, words, new_tokens, trace_path):
    port = free_port()
    server = subprocess.Popen([binary, 'serve', '--model', model, '--bind', f'127.0.0.1:{port}'],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              env=dict(os.environ, ALLPAKA_RAG_TOOLS='0',
                                       ALLPAKA_BENCH_SERVE_TRACE=trace_path))
    try:
        wait_ready(server, port, '/v1/models')
        request = urllib.request.Request(
            f'http://127.0.0.1:{port}/v1/chat/completions',
            data=json.dumps({'stream': True, 'temperature': 0, 'repeat_penalty': 1.0,
                             'max_tokens': new_tokens, 'prompt_lookup': False,
                             'messages': [{'role': 'user', 'content': prompt_of(words)}]}).encode(),
            headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            # Streaming carries the timing block on its last event.
            events = [json.loads(line[6:]) for line in response if line.startswith(b'data: {')]
        last = next(e for e in reversed(events) if 'timing' in e)
        with open(trace_path) as trace:
            replay = json.load(trace)
        if not replay['gpu'] or not replay['greedy']:
            raise SystemExit('expected greedy GPU inference on allpaka serve')
        return dict(accelerator=replay['accelerator'], prompt_tokens=last['usage']['prompt_tokens'],
                    prompt_ids=replay['prompt'], tokens=replay['tokens'],
                    new_tokens=last['usage']['completion_tokens'],
                    decode_tok_s=last['timing']['tokens_per_sec'],
                    cached_tokens=last['timing']['cached_tokens'],
                    prefill_s=last['timing']['prefill_secs'])
    finally:
        server.kill()
        server.wait()


def run_llama(binary, model, ids, new_tokens):
    server = LlamaServer(binary, model, 40960)
    try:
        # The chat endpoint honors end tokens. A shortened response will
        # fail the fixed-length check on either server.
        reply = server.completion(ids, new_tokens, ignore_eos=False)
        return dict(accelerator=reply['accelerator'], prompt_tokens=len(ids), prompt_ids=ids,
                    tokens=reply['tokens'],
                    new_tokens=len(reply['tokens']), decode_tok_s=reply['decode_tok_s'],
                    cached_tokens=0, prefill_s=len(ids) / reply['prefill_tok_s'])
    finally:
        server.close()


def compare_context(samples, new_tokens):
    """Do not offset a shortfall at one depth with a win at another."""
    rows = [row for pair in samples for row in pair.values()]
    if not same_accelerator(rows):
        return dict(target_met=False, error='cannot confirm matching GPU and f16 KV')
    if (not samples or any(set(pair) != {'allpaka', 'llama'} for pair in samples)
            or any(not row.get('prompt_ids') or row['prompt_tokens'] != len(row['prompt_ids'])
                   or row['prompt_ids'] != rows[0]['prompt_ids']
                   or row['new_tokens'] != new_tokens or len(row.get('tokens', [])) != new_tokens
                   or row.get('cached_tokens') != 0 or not valid_rate(row['prefill_s'])
                   or not valid_rate(row['decode_tok_s']) for row in rows)):
        return dict(target_met=False, error='incomplete or unequal uncached workloads')
    medians = {}
    for engine in ('allpaka', 'llama'):
        rates = [pair[engine] for pair in samples]
        medians[engine] = dict(
            prefill=statistics.median(r['prompt_tokens'] / r['prefill_s'] for r in rates),
            decode=statistics.median(r['decode_tok_s'] for r in rates))
    identical = all(row['tokens'] == rows[0]['tokens'] for row in rows)
    return dict(median=medians, comparison_validated=identical,
                **target(medians['allpaka'], medians['llama'], comparable=identical))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--allpaka', required=True)
    p.add_argument('--llama-server', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--contexts', type=int, nargs='+', default=[500, 2000, 4000, 6000],
                   help='prompt sizes in filler words; a word is about two tokens')
    p.add_argument('--new-tokens', type=int, default=64)
    p.add_argument('--json')
    p.add_argument('--rounds', type=int, default=3)
    a = p.parse_args()
    if min(*a.contexts, a.new_tokens, a.rounds) < 1:
        p.error('positive contexts, new tokens and rounds required')
    check_environment()
    report = dict(contexts_words=a.contexts, new_tokens=a.new_tokens, rounds=a.rounds,
                  allpaka=[], llama=[],
                  minimum_ratios=MINIMUM_RATIOS.copy(), comparison_validated=False, comparisons=[])
    engines = ('allpaka', 'llama')
    for words in a.contexts:
        samples = []
        ids = None
        for i in range(a.rounds):
            pair = {}
            for name in (engines if i % 2 == 0 else reversed(engines)):
                try:
                    if name == 'allpaka':
                        with tempfile.TemporaryDirectory() as d:
                            pair[name] = run_allpaka(a.allpaka, a.model, words, a.new_tokens,
                                                     os.path.join(d, 'trace.json'))
                        if ids is None:
                            ids = pair[name]['prompt_ids']
                    elif ids:
                        pair[name] = run_llama(a.llama_server, a.model, ids, a.new_tokens)
                    else:
                        raise OSError('missing allpaka prompt trace')
                except OSError as error:
                    pair[name] = dict(prompt_tokens=None, new_tokens=0, decode_tok_s=0.0,
                                      prefill_s=None, error=repr(error)[:100])
                note(name, words, pair[name])
            samples.append(pair)
        result = compare_context(samples, a.new_tokens)
        # Keep the per-engine arrays for existing report readers. Retain the
        # generated IDs, but store a single digest per prompt per sample.
        for name in ('allpaka', 'llama'):
            rows = [pair[name] for pair in samples]
            for row in rows:
                if 'prompt_ids' in row:
                    payload = json.dumps(row.pop('prompt_ids')).encode()
                    row['prompt_sha256'] = hashlib.sha256(payload).hexdigest()
            if any('error' in r for r in rows):
                report[name].append(next(r for r in rows if 'error' in r))
            else:
                report[name].append({k: statistics.median(r[k] for r in rows) for k in rows[0]
                                     if k not in ('tokens', 'prompt_sha256', 'accelerator')})
        report['comparisons'].append(dict(words=words, samples=samples, **result))
        if 'error' in result:
            print(f"{words} words: {result['error']}")
        else:
            print(f"{words} words: prefill {result['prefill_ratio']:.5f}x, "
                  f"decode {result['decode_ratio']:.5f}x, target met {result['target_met']}")
    report['comparison_validated'] = all(r.get('comparison_validated', False)
                                         for r in report['comparisons'])
    report['target_met'] = all(r['target_met'] for r in report['comparisons'])
    if a.json:
        with open(a.json, 'w') as out:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write('\n')
    if not report['target_met']:
        raise SystemExit(3)


if __name__ == '__main__':
    main()
