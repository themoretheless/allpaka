#!/usr/bin/env python3
"""Compare shared_activation_bench and llama-matched-bench on identical inputs.

Both return full logits and process the same 32 decode tokens after a single
seed token or the entire prompt. This isolates model execution from tokenization,
sampling and the choice of greedy continuation.
"""
import argparse
from contextlib import ExitStack
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile

from llama_target import (MINIMUM_RATIOS, PHASES, check_environment, confirm_full_offload,
                          file_digest, model_parts, target, valid_rate)


def logprob_limits(ap):
    """Match the default per-position tolerances in allpaka verify.

    Older benchmarks lack the model shape. Use the strictest limits there.
    """
    if 'moe' not in ap and 'layers' not in ap:
        return 0.15, 0.24
    if type(ap.get('moe')) is not bool or type(ap.get('layers')) is not int or ap['layers'] < 1:
        raise ValueError('invalid model shape for log-probability verification')
    if ap['moe']:
        return 0.5, 0.8
    return (0.4, 0.9) if ap['layers'] > 32 else (0.15, 0.24)


def endpoint_check(a, b, tolerance):
    """Compare the reference's top ten tokens after full-vocabulary normalization."""
    top = heapq.nlargest(10, range(len(b)), key=b.__getitem__)
    ours = max(range(len(a)), key=a.__getitem__)
    ma, mb = a[ours], b[top[0]]
    za = math.log(math.fsum(math.exp(x - ma) for x in a))
    zb = math.log(math.fsum(math.exp(y - mb) for y in b))
    error = max(abs(((a[i] - ma) - za) - ((b[i] - mb) - zb)) for i in top)
    return {
        'allpaka_argmax': ours, 'llama_argmax': top[0],
        'max_abs_difference': max(abs(x - y) for x, y in zip(a, b)),
        'top_count': len(top), 'max_abs_logprob_difference': error,
        'logprob_tolerance': tolerance, 'within_tolerance': error <= tolerance,
    }


def validate_pair(ap, llama, pp, rounds, from_prompt=False, cpu_threads=None):
    cpu = cpu_threads is not None
    if cpu:
        if type(cpu_threads) is not int or cpu_threads < 1:
            raise ValueError('invalid CPU thread count')
        for row in (ap, llama):
            if (row.get('backend') != 'cpu' or row.get('device') != 'host CPU'
                    or type(row.get('cpu_threads')) is not int or row['cpu_threads'] != cpu_threads):
                raise ValueError('expected both engines on the host CPU with matching thread counts')
    elif ap.get('backend') not in ('metal', 'cuda') or llama.get('backend') != ap['backend']:
        raise ValueError('expected the same GPU backend on both engines')
    device = ap.get('device')
    if not isinstance(device, str) or not device.strip() or device != llama.get('device'):
        raise ValueError('cannot confirm matching GPU devices')
    for name, row in [('allpaka', ap), ('llama', llama)]:
        expected = dict(pp=pp, rounds=rounds, warmup_rounds=1,
                        decode_context_tokens=pp if from_prompt else 1,
                        decode_tokens=32, decode_seed=None if from_prompt else 1,
                        decode_kind='forced_full_logits',
                        kv_format='f16')
        if any(type(row[key]) is not type(value) or row[key] != value
               for key, value in expected.items()):
            raise ValueError(f'{name} ran a different workload')
        if type(row['prefill_chunk']) is not int or row['prefill_chunk'] <= 0:
            raise ValueError(f'{name} has invalid prefill chunk size')
        for phase in PHASES:
            rates = row[f'{phase}_tokens_per_second']
            if len(rates) != rounds or not all(valid_rate(v) for v in rates):
                raise ValueError(f'{name} has invalid {phase} samples')
        trace = row['warmup_argmax']
        vocab = len(row['prefill_logits'])
        if (len(row['decode_final_logits']) != vocab or len(trace) != 33
                or any(type(t) is not int or not 0 <= t < vocab for t in trace)):
            raise ValueError(f'{name} has an invalid warm-up trace')
        for key, length in [('prefill_inputs', pp), ('forced_decode_inputs', 32)]:
            if len(row[key]) != length or any(type(t) is not int or not 0 <= t < vocab
                                              for t in row[key]):
                raise ValueError(f'{name} has invalid {key}')
    for key in ('prefill_inputs', 'forced_decode_inputs'):
        if ap[key] != llama[key]:
            raise ValueError(f'{key} do not match')
    paths = ap['decode_fast_path']
    if cpu:
        if (type(ap.get('gpu_dispatches')) is not int or ap['gpu_dispatches'] != 0
                or len(paths) != rounds + 1
                or any(type(p.get(k)) is not int or p[k] < 0
                       for p in paths for k in ('attempts', 'successes', 'declines'))
                or any(p['successes'] or p['attempts'] != p['declines'] for p in paths)):
            raise ValueError('unexpected Allpaka GPU work in CPU run')
    else:
        counts = {'attempts': 32, 'successes': 32, 'declines': 0}
        if (len(paths) != rounds + 1 or any(type(p.get(k)) is not int or p[k] != count
                                           for p in paths for k, count in counts.items())):
            raise ValueError('incomplete Allpaka GPU decode')
    expected_offload = not cpu
    if llama['gpu_offload'] is not expected_offload or llama['profile'] != []:
        raise ValueError('wrong llama.cpp offload or profiling mode')
    checks = {}
    for key, tolerance in zip(('prefill_logits', 'decode_final_logits'), logprob_limits(ap)):
        a, b = ap[key], llama[key]
        if (not isinstance(a, list) or not isinstance(b, list) or not a or len(a) != len(b)
                or not all(type(v) in (int, float) and math.isfinite(v)
                           for logits in (a, b) for v in logits)):
            raise ValueError(f'invalid {key}')
        checks[key] = endpoint_check(a, b, tolerance)
    return checks


def read_tokens(path):
    """Read a complete prompt followed by 32 forced decode inputs."""
    ids = json.loads(path.read_text(encoding='utf-8'))
    if (not isinstance(ids, list) or not 33 <= len(ids) <= 32768 + 32
            or any(type(t) is not int or not 0 <= t < 2**31 for t in ids)):
        raise ValueError('expected a JSON array of 33..32800 nonnegative token IDs')
    return ids


def engine_invocation(cmd, cpu_threads):
    if cpu_threads is None:
        return cmd, None
    env = dict(os.environ, ALLPAKA_NO_GPU='1', ALLPAKA_CPU_THREADS=str(cpu_threads))
    return [*cmd, '--cpu'], env


def run_engine(name, binary, model, pp, rounds, from_prompt, supplied, cpu_threads=None):
    cmd = [binary, model, str(pp), str(rounds)]
    stdin = None
    if supplied is not None:
        cmd.append('replay')
        stdin = ' '.join(map(str, supplied))
    elif from_prompt:
        cmd.append('forced-prompt')
    elif name == 'allpaka':
        cmd.append('forced')
    cmd, env = engine_invocation(cmd, cpu_threads)
    proc = subprocess.run(cmd, input=stdin, text=True, capture_output=True, env=env)
    return engine_result(name, proc.returncode, proc.stdout, proc.stderr, cpu_threads)


def engine_result(name, returncode, stdout, stderr, cpu_threads=None):
    if returncode:
        raise SystemExit(f'{name} failed ({returncode})\n{stderr[-2000:]}')
    if name == 'llama' and cpu_threads is None:
        confirm_full_offload(stderr)
    elif name == 'llama' and re.search(r'offloaded [1-9]\d*/\d+ layers to GPU', stderr):
        raise ValueError('llama.cpp offloaded layers in CPU run')
    output = stdout.strip().splitlines()
    if not output:
        raise ValueError(f'{name} did not report a result')
    row = json.loads(output[-1])
    # Older Metal builds identify their accelerator only in the load log.
    # Accept a single unambiguous name, never the host OS as a proxy.
    if 'device' not in row and row.get('backend', 'metal') == 'metal':
        if name == 'allpaka':
            devices = set(re.findall(r'^metal: (.+?) attached, ', '\n'.join(output[:-1]), re.M))
        else:
            selected = set(re.findall(r'using device (\S+) \(([^)]+)\)', stderr))
            devices = {model for ordinal, model in selected if ordinal == 'MTL0' and len(selected) == 1}
        if len(devices) == 1:
            row.setdefault('backend', 'metal')
            row['device'] = devices.pop()
    return row


def run_interleaved(engines, args, supplied, order):
    """Hold both models resident. Only one process runs a round at a time."""
    mode = 'replay' if supplied is not None else 'forced-prompt' if args.from_prompt else 'forced'
    schedule = [order if r % 2 == 0 else order[::-1] for r in range(args.rounds)]
    workers, logs = {}, {}
    cpu_threads = getattr(args, 'cpu_threads', None)

    def stderr(name):
        logs[name].seek(0)
        return logs[name].read()

    def ready(name, index):
        # Allpaka can print the name of the attached device during startup.
        for line in workers[name].stdout:
            if line.startswith('READY '):
                if line.strip() != f'READY {index}':
                    raise ValueError(f'{name} expected round {index}, got {line.strip()}')
                return
        raise SystemExit(f'{name} stopped before round {index}\n{stderr(name)[-2000:]}')

    with ExitStack() as stack:
        for name in order:
            # Keep verbose load logs off the control pipes. Reap both engines
            # even on a protocol error or a failed load in the second process.
            logs[name] = stack.enter_context(tempfile.TemporaryFile(mode='w+t'))
            cmd = [engines[name], args.model, str(args.pp), str(args.rounds), '--paced', mode]
            cmd, env = engine_invocation(cmd, cpu_threads)
            proc = stack.enter_context(subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=logs[name],
                text=True, bufsize=1, env=env))
            workers[name] = proc
            stack.callback(proc.kill)
            if supplied is not None:
                ready(name, 'input')
                print(' '.join(map(str, supplied)), file=proc.stdin, flush=True)
            ready(name, 0)

        # Round 0 warms both engines. The last acknowledgement releases JSON
        # output and teardown after *both* final measurements have completed.
        for index, turn in enumerate([order, *schedule]):
            for name in turn:
                print(index, file=workers[name].stdin, flush=True)
                ready(name, index + 1)
        rows = {}
        for name, proc in workers.items():
            print(args.rounds + 1, file=proc.stdin, flush=True)
            proc.stdin.close()
            result = proc.stdout.read()
            rows[name] = engine_result(name, proc.wait(), result, stderr(name), cpu_threads)
    return rows, schedule


def paired_stats(pairs):
    """Report within-pair variation separately from the ratio of medians."""
    stats = {}
    for phase in PHASES:
        ratios = [statistics.median(pair['rates']['allpaka'][phase])
                  / statistics.median(pair['rates']['llama'][phase]) for pair in pairs]
        if not all(valid_rate(ratio) for ratio in ratios):
            raise ValueError(f'invalid {phase} pair ratio')
        stats[phase] = {
            'min_ratio': min(ratios), 'median_ratio': statistics.median(ratios),
            'max_ratio': max(ratios), 'pairs_at_floor': sum(r >= MINIMUM_RATIOS[phase] for r in ratios),
            'pair_count': len(ratios),
        }
    return stats


def load_one_minute():
    """Sample outside the timed work. Some hosts do not expose load averages."""
    try:
        load = os.getloadavg()[0]
    except (AttributeError, OSError):
        return None
    return load if math.isfinite(load) and load >= 0 else None


def compare(args, supplied=None):
    engines = {'allpaka': args.allpaka.resolve(), 'llama': args.llama.resolve()}
    binaries = {e: file_digest(path) for e, path in engines.items()}
    pairs = []
    chunks = None
    accelerator = None
    shape = None
    stream = supplied
    interleave = getattr(args, 'interleave_rounds', False)
    cpu_threads = getattr(args, 'cpu_threads', None)
    for i in range(args.pairs):
        order = list(engines) if i % 2 == 0 else list(reversed(engines))
        before = load_one_minute()
        if interleave:
            rows, schedule = run_interleaved(engines, args, supplied, order)
        else:
            rows = {e: run_engine(e, engines[e], args.model, args.pp, args.rounds,
                                  args.from_prompt, supplied, cpu_threads)
                    for e in order}
        after = load_one_minute()
        checks = validate_pair(rows['allpaka'], rows['llama'], args.pp, args.rounds,
                               args.from_prompt, cpu_threads)
        reported = rows['allpaka']['backend'], rows['allpaka']['device']
        if accelerator is not None and reported != accelerator:
            raise ValueError('GPU backend or device changed between pairs')
        accelerator = reported
        current_shape = rows['allpaka'].get('layers'), rows['allpaka'].get('moe')
        if shape is not None and shape != current_shape:
            raise ValueError('model shape changed between pairs')
        shape = current_shape
        inputs = rows['allpaka']['prefill_inputs'] + rows['allpaka']['forced_decode_inputs']
        if stream is None:
            stream = inputs
        elif stream != inputs:
            raise ValueError('engines did not use the requested token stream consistently')
        current = {e: rows[e]['prefill_chunk'] for e in engines}
        if chunks is not None and chunks != current:
            raise ValueError('prefill chunk size changed between pairs')
        chunks = current
        rates = {e: {p: rows[e][f'{p}_tokens_per_second'] for p in PHASES} for e in engines}
        trace = {e: rows[e]['warmup_argmax'] for e in engines}
        pairs.append(dict(order=order, rates=rates, checks=checks, warmup_argmax=trace,
                          host_load_1m={'before': before, 'after': after}))
        if 'phase_costs' in rows['allpaka']:
            pairs[-1]['allpaka_phase_costs'] = rows['allpaka']['phase_costs']
        if interleave:
            pairs[-1]['round_order'] = schedule
        print(f"Pair {i + 1}/{args.pairs}", rates, flush=True)
    if any(file_digest(path) != binaries[e] for e, path in engines.items()):
        raise ValueError('engine binary changed during measurement')
    medians = {e: {p: statistics.median(statistics.median(pair['rates'][e][p]) for pair in pairs)
                   for p in PHASES} for e in engines}
    agree = all(c['allpaka_argmax'] == c['llama_argmax'] == pairs[0]['checks'][phase]['llama_argmax']
                for pair in pairs for phase, c in pair['checks'].items())
    accurate = all(c['within_tolerance'] for pair in pairs for c in pair['checks'].values())
    reference = pairs[0]['warmup_argmax']['llama']
    mismatches = sorted({i for pair in pairs for trace in pair['warmup_argmax'].values()
                         for i, token in enumerate(trace) if token != reference[i]})
    stable = all(reference[-1] == c['decode_final_logits']['llama_argmax']
                 and (not args.from_prompt or reference[0] == c['prefill_logits']['llama_argmax'])
                 for c in (p['checks'] for p in pairs))
    return {
        'model': args.model.name, 'allpaka_backend': accelerator[0], 'device': accelerator[1],
        'cpu_threads': cpu_threads, 'logical_cpus': os.cpu_count(),
        'schedule': 'interleaved_rounds' if interleave else 'separate_processes',
        'layers': shape[0], 'moe': shape[1],
        'pp': args.pp, 'decode_tokens': 32,
        'input_source': 'replay' if supplied is not None else 'synthetic',
        'input_sha256': hashlib.sha256(' '.join(map(str, stream)).encode()).hexdigest(),
        'decode_context_tokens': args.pp if args.from_prompt else 1,
        'decode_seed': None if args.from_prompt else 1,
        'kv_format': 'f16', 'decode_kind': 'forced_full_logits',
        'prefill_chunk': chunks,
        'binary_sha256': binaries,
        'rounds': args.rounds, 'pairs': pairs, 'median': medians,
        'paired_stats': paired_stats(pairs),
        'endpoint_argmax_agrees': agree, 'endpoint_logprobs_passed': accurate,
        'warmup_argmax_mismatches': mismatches, 'warmup_matches_measured': stable,
        **target(medians['allpaka'], medians['llama'],
                 comparable=agree and accurate and stable and not mismatches),
    }


def matrix_report(cases, expected):
    """Snapshot a sweep without letting an interrupted run qualify."""
    for key in ('allpaka_backend', 'device', 'cpu_threads', 'binary_sha256'):
        if any(row[key] != cases[0][key] for row in cases[1:]):
            raise ValueError(f'{key} changed between benchmark cases')
    complete = len(cases) == expected and expected > 0
    # Keep every failed depth, including repeats of the same weights.
    # A model qualifies only if all its measurements qualify.
    models = {}
    misses = []
    for index, row in enumerate(cases):
        weights = tuple(part['sha256'] for part in row['model_files'])
        if not all(valid_rate(row[f'{phase}_ratio']) for phase in PHASES):
            raise ValueError(f'invalid throughput ratio for case {index}')
        reasons = [phase for phase in PHASES if row[f'{phase}_ratio'] < MINIMUM_RATIOS[phase]]
        if row['warmup_argmax_mismatches']:
            reasons.append('warmup_argmax')
        for field in ('endpoint_argmax_agrees', 'endpoint_logprobs_passed', 'warmup_matches_measured'):
            if not row[field]:
                reasons.append(field)
        if row['target_met'] != (not reasons):
            raise ValueError(f'inconsistent qualification for case {index}')
        models[weights] = models.get(weights, True) and not reasons
        if reasons:
            misses.append(dict(index=index, model=row['model'], pp=row['pp'], reasons=reasons))
    passed = len(cases) - len(misses)
    return {
        'schema': 'allpaka.matched-matrix/2',
        'minimum_ratios': MINIMUM_RATIOS.copy(),
        'expected_cases': expected, 'complete': complete,
        'distinct_models': len(models), 'passed_cases': passed,
        'passed_models': sum(models.values()) if complete else None,
        'misses': misses,
        'target_met': complete and passed == expected,
        'cases': list(cases),
    }


def weight_version(parts):
    """Detect edits and replacements without rereading every shard at each depth."""
    stamps = []
    for part in parts:
        info = part.stat()
        stamps.append((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    return stamps


def measure(args, supplied=None, checkpoint=None):
    """Keep the original one-case report. A sweep requires every cell to pass."""
    cases = []
    expected = len(args.model) * len(args.pp)
    for path in args.model:
        parts = model_parts(path)
        version = weight_version(parts)
        files = [{'name': part.name, 'sha256': file_digest(part)} for part in parts]
        for pp in args.pp:
            if weight_version(parts) != version:
                raise ValueError(f'{path.name} weights changed before measurement')
            print(f'{path.name}  pp={pp}', flush=True)
            workload = argparse.Namespace(**{**vars(args), 'model': path, 'pp': pp})
            result = compare(workload, supplied)
            if weight_version(parts) != version:
                raise ValueError(f'{path.name} weights changed during measurement')
            result['model_files'] = files
            cases.append(result)
            if checkpoint is not None and len(cases) < expected:
                checkpoint(matrix_report(cases, expected))
            print(f"Prefill {result['prefill_ratio']:.5f}x, decode {result['decode_ratio']:.5f}x, "
                  f"endpoint argmax agrees {result['endpoint_argmax_agrees']}, "
                  f"log probabilities pass {result['endpoint_logprobs_passed']}, "
                  f"warm-up divergences {result['warmup_argmax_mismatches']}", flush=True)
    if expected == 1:
        return cases[0]
    return matrix_report(cases, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allpaka', required=True, type=Path, help='shared_activation_bench')
    parser.add_argument('--llama', required=True, type=Path, help='llama-matched-bench')
    parser.add_argument('--model', required=True, type=Path, nargs='+', action='extend')
    parser.add_argument('--out', required=True, type=Path)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--pp', type=int, nargs='+', action='extend', help='prompt lengths (default 480)')
    inputs.add_argument('--tokens', type=Path,
                        help='JSON list of prompt IDs followed by 32 decode IDs. Implies --from-prompt')
    parser.add_argument('--from-prompt', action='store_true',
                        help='decode immediately after the full prompt instead of one seed token')
    parser.add_argument('--pairs', type=int, default=5)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--cpu-threads', type=int, metavar='N',
                        help='run both engines on CPU only, with a limit of N workers each')
    parser.add_argument('--interleave-rounds', action='store_true',
                        help='keep both models resident and alternate the first engine every round')
    args = parser.parse_args()
    if args.cpu_threads is not None and not 1 <= args.cpu_threads <= (os.cpu_count() or 1):
        parser.error('--cpu-threads must be within the host logical CPU count')
    supplied = None
    if args.tokens is not None:
        try:
            supplied = read_tokens(args.tokens)
        except (ValueError, OSError) as error:
            parser.error(str(error))
        args.pp = [len(supplied) - 32]
        args.from_prompt = True
    elif args.pp is None:
        args.pp = [480]
    if not all(1 <= pp <= 32768 for pp in args.pp) or min(args.rounds, args.pairs) < 1:
        parser.error('expected 1..32768 prompt tokens and positive rounds and pairs')
    try:
        files = [part for model in args.model for part in model_parts(model)]
    except ValueError as error:
        parser.error(str(error))
    for path in [*files, args.allpaka, args.llama, args.tokens]:
        if path is not None and (args.out.resolve() == path.resolve()
                                 or (args.out.exists() and path.exists() and args.out.samefile(path))):
            parser.error('output must not overwrite the inputs')
    check_environment()
    # Never leave a successful report from an earlier run on engine failure.
    args.out.write_text('', encoding='utf-8')

    def save(report):
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')

    result = measure(args, supplied, save)
    save(result)
    if 'cases' in result:
        print(f"{result['passed_models']}/{result['distinct_models']} models passed at every depth, "
              f"{result['passed_cases']}/{result['expected_cases']} cases passed")
        for miss in result['misses']:
            print(f"  {miss['model']} pp={miss['pp']} missed {', '.join(miss['reasons'])}")
    if not result['target_met']:
        raise SystemExit(3)


if __name__ == '__main__':
    main()
