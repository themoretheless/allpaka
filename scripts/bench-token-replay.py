#!/usr/bin/env python3
"""allpaka against llama.cpp on one exact token stream.

    scripts/bench-token-replay.py --allpaka <allpaka binary> --llama-server <llama-server binary>
        --model <model.gguf> --out <report.json> [--prompt-file text.txt]
        [--new-tokens 128] [--rounds 3]

llama-server tokenizes the prompt once. Both engines start with the same
token IDs and empty caches. Fixed-length greedy generation suppresses the
same end-of-generation IDs from the first prediction onward. Each round
uses fresh processes and alternates the engines' starting order.

The report (schema `allpaka.token-replay/2`) records the prompt IDs, each
engine's rates, exclusions and decoded tokens per round, and these checks.

  prompt_identical   both engines consumed the requested prompt
  decode_identical   both engines selected the same tokens
  exclusions_match   the same end tokens were suppressed in every round
  comparable         matched settings and complete, identical streams
  target_met         comparable, with median ratios >= 1.01x prefill and
                     >= 1.15x decode (exit status 3 otherwise)

For MoE models the same tokens do not mean the same expert routing: that is
recorded as a caveat, not checked.
"""
import argparse
import json
import os
import statistics
import subprocess
import tempfile

from llama_server import LlamaServer
from llama_target import MINIMUM_RATIOS, PHASES, check_environment, same_accelerator, target, valid_rate

SCHEMA = 'allpaka.token-replay/2'
DEFAULT_PROMPT = (
    'You are reviewing a pull request that changes how a key-value cache is allocated on a GPU. '
    'Explain, step by step, what could go wrong when a session is rebuilt in place with a larger '
    'capacity, which state might still refer to the old buffer, and how you would test for it. '
) * 12


def run_allpaka(binary, model, ids_path, n, report_path):
    env = dict(os.environ, ALLPAKA_BENCH_TOKENS=ids_path, ALLPAKA_BENCH_TG=str(n),
               ALLPAKA_BENCH_REPORT=report_path, ALLPAKA_BENCH_SKIP_MTP='1')
    done = subprocess.run([binary, 'bench', '--engine', model], env=env, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f'allpaka bench failed:\n{done.stderr[-2000:]}')
    with open(report_path) as f:
        report = json.load(f)
    measurements = report['measurements']
    by_name = {m['name']: m for m in measurements}
    if report['metadata']['device'] not in ('metal', 'cuda') or len(by_name) != len(measurements):
        raise SystemExit('expected one GPU measurement per phase')
    decode = by_name['decode']
    # Decode inputs are the first token and then each generated one but the
    # last; the generated stream is the inputs shifted by one.
    inputs = decode['input_tokens']
    prefill = by_name['prefill']
    if (prefill['context_tokens'] != 0 or prefill['tokens'] != len(prefill['input_tokens'])
            or decode['context_tokens'] != len(prefill['input_tokens'])
            or decode['tokens'] != n or decode['fast_path']['successes'] != n
            or decode['fast_path']['attempts'] != n or decode['fast_path']['declines']):
        raise SystemExit('allpaka did not run the requested GPU replay workload')
    meta = report['metadata']
    return {'accelerator': dict(backend=meta['device'], device_name=meta['device_name'],
                                kv_format=meta['kv_format']),
            'prefill_tok_s': prefill['summary']['median'],
            'decode_tok_s': decode['summary']['median'],
            'tokens': inputs, 'prompt_tokens': prefill['input_tokens'],
            'excluded_tokens': decode.get('excluded_tokens', [])}


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def summarize(model, ids, n, rounds):
    if not rounds or not ids or n < 1:
        raise ValueError('nonempty prompt, decode and rounds required')
    engines = ('allpaka', 'llama')
    rates = ('prefill_tok_s', 'decode_tok_s')
    medians = {}
    for engine in engines:
        medians[engine] = {}
        for key in rates:
            values = [row[engine][key] for row in rounds]
            if not all(valid_rate(v) for v in values):
                raise ValueError(f'invalid {engine} {key}')
            medians[engine][key] = statistics.median(values)
    prompt_identical = all(row['allpaka']['prompt_tokens'] == ids for row in rounds)
    differences = [first_difference(row['allpaka']['tokens'], row['llama']['tokens']) for row in rounds]
    split = min((i for i in differences if i is not None), default=None)
    stable = all(row[e]['tokens'] == rounds[0][e]['tokens'] for e in engines for row in rounds)
    complete = all(len(row[e]['tokens']) == n for e in engines for row in rounds)
    matching_gpu = same_accelerator([pair[e] for pair in rounds for e in engines])
    excluded = rounds[0]['llama'].get('excluded_tokens', [])
    exclusions_match = all(row[e].get('excluded_tokens', []) == excluded
                           and not set(excluded).intersection(row[e]['tokens'])
                           for row in rounds for e in engines)
    comparable = (matching_gpu and prompt_identical and exclusions_match
                  and split is None and stable and complete)
    report = {
        'schema': SCHEMA,
        'model': os.path.basename(model),
        'prompt_tokens': ids,
        'new_tokens': n,
        'rounds': [{engine: {k: v for k, v in row[engine].items() if k != 'prompt_tokens'}
                    for engine in row} for row in rounds],
        'median': medians,
        'comparability': {
            'gpu_and_kv_identical': matching_gpu,
            'prompt_identical': prompt_identical,
            'exclusions_match': exclusions_match,
            'decode_identical': split is None,
            'decode_first_difference': split,
            'streams_stable_across_rounds': stable,
            'streams_complete': complete,
            'comparable': comparable,
            'caveats': ['For MoE models identical tokens do not imply identical expert routing.'],
        },
    }
    rates = [{phase: medians[e][f'{phase}_tok_s'] for phase in PHASES} for e in engines]
    report.update(target(*rates, comparable=comparable))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--allpaka', required=True)
    p.add_argument('--llama-server', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--prompt-file')
    p.add_argument('--new-tokens', type=int, default=128)
    p.add_argument('--rounds', type=int, default=3)
    a = p.parse_args()
    if a.rounds < 1 or not 1 <= a.new_tokens <= 32768:
        p.error('positive rounds and 1..32768 new tokens required')
    check_environment()
    text = open(a.prompt_file, encoding='utf-8').read() if a.prompt_file else DEFAULT_PROMPT

    with tempfile.TemporaryDirectory(prefix='allpaka-replay-') as work:
        run_replay(a, text, work)


def run_replay(a, text, work):
    llama = LlamaServer(a.llama_server, a.model, 2048)
    try:
        ids = llama.tokenize(text)
        excluded = llama.excluded_tokens
        if not excluded:
            raise SystemExit('cannot confirm which end tokens llama-server suppresses')
    finally:
        llama.close()
    if not 1 <= len(ids) <= 32768:
        raise SystemExit('prompt must contain 1..32768 tokens')
    context = max(2048, len(ids) + max(8, a.new_tokens) + 1)
    ids_path = os.path.join(work, 'prompt.json')
    with open(ids_path, 'w') as f:
        json.dump({'tokens': ids, 'excluded_tokens': excluded}, f)

    rounds = []
    for r in range(a.rounds):
        order = ['allpaka', 'llama'] if r % 2 == 0 else ['llama', 'allpaka']
        row = {}
        for engine in order:
            if engine == 'allpaka':
                row['allpaka'] = run_allpaka(a.allpaka, a.model, ids_path, a.new_tokens,
                                             os.path.join(work, f'allpaka-{r}.json'))
            else:
                server = LlamaServer(a.llama_server, a.model, context)
                try:
                    if server.excluded_tokens != excluded:
                        raise SystemExit('llama-server changed its end tokens between rounds')
                    server.completion(ids, 8)
                    row['llama'] = server.completion(ids, a.new_tokens)
                finally:
                    server.close()
        rounds.append(row)
        print(f"round {r + 1}: allpaka pp {row['allpaka']['prefill_tok_s']} tg {row['allpaka']['decode_tok_s']}"
              f" | llama pp {row['llama']['prefill_tok_s']} tg {row['llama']['decode_tok_s']}", flush=True)

    report = summarize(a.model, ids, a.new_tokens, rounds)
    report['llama_server'] = dict(context=context, slots=1, type_k='f16', type_v='f16')
    with open(a.out, 'w') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    c = report['comparability']
    split = c['decode_first_difference']
    print(f"prompt identical: {c['prompt_identical']}; exclusions match: {c['exclusions_match']}; "
          f"decode identical: {c['decode_identical']}"
          + ('' if split is None else f' (first difference at token {split})')
          + f"; comparable: {c['comparable']}")
    for phase in ('prefill', 'decode'):
        key = f'{phase}_tok_s'
        print(f"{phase} {report['median']['allpaka'][key]:.2f} vs {report['median']['llama'][key]:.2f} "
              f"({report[phase + '_ratio']:.5f}x)")
    if not report['target_met']:
        print(f"Replay did not meet both targets {MINIMUM_RATIOS}")
        raise SystemExit(3)


if __name__ == '__main__':
    main()
