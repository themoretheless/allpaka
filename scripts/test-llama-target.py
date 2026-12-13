"""Exercise the actual comparison scripts without downloading weights or using a GPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from llama_server import LlamaServer, eog_tokens
from llama_target import bench_rates, confirm_full_offload, llama_accelerator, target

SCRIPTS = Path(__file__).resolve().parent
GPU = dict(backend='metal', device_name='GPU A', kv_format='f16')
replay_summary = runpy.run_path(str(SCRIPTS / 'bench-token-replay.py'))['summarize']
matched = runpy.run_path(str(SCRIPTS / 'bench-matched.py'))
compare_context = runpy.run_path(str(SCRIPTS / 'bench-decode-vs-context.py'))['compare_context']
FAKE = """#!/usr/bin/env python3
import json, os, sys
args = sys.argv
if args[1] == "bench":
    pp, tg = int(os.environ['ALLPAKA_BENCH_PP']), int(os.environ['ALLPAKA_BENCH_TG'])
    rates = json.load(open(args[-1]))
    rows = [dict(name=name, tokens=n, context_tokens=i, input_tokens=[1]*n,
                 summary=dict(median=rates[i]), fast_path=dict(attempts=n, successes=n, declines=0))
            for i, (name, n) in enumerate([('prefill', pp), ('decode', tg)])]
    with open(os.environ['ALLPAKA_BENCH_REPORT'], 'w') as f:
        json.dump(dict(measurements=rows, metadata=dict(
            device=os.getenv('TEST_AP_BACKEND', 'metal'),
            device_name=os.getenv('TEST_AP_GPU', 'test'),
            kv_format=os.getenv('TEST_AP_KV', 'f16'))), f)
else:
    def arg(k): return int(args[args.index(k)+1])
    durations = json.loads(os.environ.get('TEST_TG_DURATIONS', 'null')) if arg('-n') else None
    print(json.dumps([dict(n_prompt=arg('-p'), n_gen=arg('-n'), n_depth=arg('-d'),
                           samples_ns=durations,
                           samples_ts=[100], type_k='f16', type_v='f16', n_gpu_layers=99,
                           n_cpu_moe=int(os.getenv('TEST_CPU_MOE', '0')),
                           no_kv_offload=bool(os.getenv('TEST_CPU_KV')),
                           backends=os.getenv('TEST_BACKENDS', 'BLAS,MTL'),
                           gpu_info=os.getenv('TEST_TG_GPU' if arg('-n') else 'TEST_GPU', 'test'))]))
"""


class TargetTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.binary = self.root / 'engine'
        self.binary.write_text(FAKE)
        self.binary.chmod(0o700)
        self.out = self.root / 'bench'

    def bench(self, *rates, **extra):
        models = []
        for i, r in enumerate(rates):
            model = self.root / f'model {i}.gguf'
            model.write_text(json.dumps(r))
            models.append(model)
        script = 'bench-compare.sh' if len(models) == 1 else 'bench-matrix.sh'
        env = dict(os.environ, ALLPAKA_BIN=str(self.binary), LLAMA_BENCH=str(self.binary),
                   BENCH_OUTPUT_DIR=str(self.out), REPEATS='1', **extra)
        cmd = ['bash', SCRIPTS / script, *models]
        if len(models) == 1:
            cmd += ['480', '32', '1']
        return subprocess.run(cmd, env=env, capture_output=True, text=True)

    def test_exact_floor_and_no_stale_samples(self):
        self.out.mkdir()
        (self.out / 'allpaka-2.json').write_text('invalid stale data')
        run = self.bench([101, 115])
        self.assertEqual(run.returncode, 0, run.stderr)
        report = json.loads((self.out / 'comparison.json').read_text())
        self.assertTrue(report['target_met'])
        self.assertEqual(report['minimum_ratios'], {'prefill': 1.01, 'decode': 1.15})
        self.assertEqual(report['allpaka_decode']['samples'], [115])
        self.assertEqual(report['device_name'], 'test')
        self.assertEqual(report['kv_format'], 'f16')

    def test_both_llama_phases_require_matching_gpu_and_cache(self):
        for overrides in (dict(TEST_AP_GPU='other'), dict(TEST_TG_GPU='other'),
                          dict(TEST_AP_KV='q8_0'), dict(TEST_AP_GPU=' '),
                          dict(TEST_BACKENDS='CUDA'), dict(TEST_BACKENDS='CUDA,MTL')):
            run = self.bench([200, 200], **overrides)
            self.assertNotIn(run.returncode, (0, 3), run.stderr)
        run = self.bench([200, 200], TEST_AP_BACKEND='cuda', TEST_BACKENDS='CUDA, BLAS')
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout)['backend'], 'cuda')

    def test_shortfall_cannot_be_rounded_or_offset(self):
        run = self.bench([900, 114.9999])
        self.assertNotEqual(run.returncode, 0)
        report = json.loads((self.out / 'comparison.json').read_text())
        self.assertTrue(report['prefill_passed'])
        self.assertFalse(report['decode_passed'])
        self.assertFalse(report['target_met'])

    def test_raw_llama_duration_takes_precedence_over_rounded_throughput(self):
        # 32 tokens in just under 320 ms. Rounding this to 100 would pass.
        run = self.bench([101, 115], TEST_TG_DURATIONS='[319999999]')
        self.assertEqual(run.returncode, 3, run.stderr)
        report = json.loads((self.out / 'comparison.json').read_text())
        self.assertAlmostEqual(report['llama_decode']['median'], 32e9 / 319999999)
        self.assertFalse(report['decode_passed'])
        for durations in ('[0]', '[]', '[1,2]', '[-1]', '[1.1]'):
            run = self.bench([999, 999], TEST_TG_DURATIONS=durations)
            self.assertNotIn(run.returncode, (0, 3), run.stderr)

    def test_split_weights_require_first_shard_and_record_every_digest(self):
        a, b = [self.root / f'model name-{i:05}-of-00002.gguf' for i in (1, 2)]
        env = dict(os.environ, ALLPAKA_BIN=str(self.binary), LLAMA_BENCH=str(self.binary),
                   BENCH_OUTPUT_DIR=str(self.out))

        def run(model):
            return subprocess.run(['bash', SCRIPTS / 'bench-compare.sh', model, '30', '8', '1'],
                                  env=env, capture_output=True, text=True)

        a.write_text('[101, 115]')
        self.assertNotEqual(run(a).returncode, 0)
        b.write_text('[110, 110]')
        self.assertNotEqual(run(b).returncode, 0)
        result = run(a)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['model_files'], [
            dict(name=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in (a, b)
        ])

    def test_matrix_keeps_all_models_after_miss(self):
        run = self.bench([100.9999, 200], [150, 150], [300, 103])
        self.assertNotEqual(run.returncode, 0)
        matrix = json.loads((self.out / 'matrix.json').read_text())
        self.assertFalse(matrix['target_met'])
        self.assertEqual([r['target_met'] for r in matrix['models']], [False, True, False])

    def test_matrix_passes_only_when_both_phases_pass_for_each_model(self):
        run = self.bench([105, 125], [113, 115])
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertTrue(json.loads((self.out / 'matrix.json').read_text())['target_met'])

    def test_invalid_samples_and_probes_fail(self):
        for rates in ([None, 200], [200, -1], [200, 'bad']):
            self.assertNotEqual(self.bench(rates).returncode, 0)
        self.assertNotEqual(self.bench([200, 200], ALLPAKA_PF_SKIP='down').returncode, 0)
        self.assertNotEqual(self.bench([200, 200], ALLPAKA_MOE_ZERO='1').returncode, 0)
        self.assertNotEqual(self.bench([200, 200], TEST_GPU='').returncode, 0)
        self.assertNotEqual(self.bench([200, 200], TEST_CPU_MOE='2').returncode, 0)
        self.assertNotEqual(self.bench([200, 200], TEST_CPU_KV='yes').returncode, 0)

    def test_invalid_rerun_does_not_keep_a_passing_matrix(self):
        self.assertEqual(self.bench([150, 120], [180, 140]).returncode, 0)
        self.assertNotEqual(self.bench([150, 120], [180, 140], TEST_GPU='').returncode, 0)
        self.assertFalse((self.out / 'matrix.json').read_text())

    def test_matrix_preserves_identically_named_models(self):
        paths = [self.root / str(i) / 'weights.gguf' for i in range(2)]
        for path, rate in zip(paths, (100, 150)):
            path.parent.mkdir()
            path.write_text(json.dumps([rate, rate]))
        env = dict(os.environ, ALLPAKA_BIN=str(self.binary), LLAMA_BENCH=str(self.binary),
                   BENCH_OUTPUT_DIR=str(self.out), REPEATS='1')
        run = subprocess.run(['bash', SCRIPTS / 'bench-matrix.sh', *paths], env=env,
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 3, run.stderr)
        matrix = json.loads((self.out / 'matrix.json').read_text())
        self.assertEqual(len(matrix['models']), len(paths))
        for row, path in zip(matrix['models'], paths):
            report = json.loads((self.out / row['name'] / 'comparison.json').read_text())
            self.assertEqual(report['model'], str(path))


class SampleTests(unittest.TestCase):
    def test_raw_samples_prevent_a_rounded_pass(self):
        row = dict(samples_ts=[100.0, 100.0], samples_ns=[319999999, 319999999])
        rates = bench_rates(row, 32, 2)
        self.assertGreater(rates[0], 100.0)
        self.assertFalse(target(dict(prefill=120, decode=115),
                                dict(prefill=100, decode=rates[0]))['target_met'])
        del row['samples_ns']
        self.assertEqual(bench_rates(row, 32, 2), [100.0, 100.0])

    def test_partial_or_invalid_sample_list_is_rejected(self):
        for key in ('samples_ns', 'samples_ts'):
            for values in ([], [0], [True], [-1], [100, 100], [float('nan')], '1'):
                row = dict(samples_ts=[100.0], samples_ns=[320000000])
                row[key] = values
                with self.subTest(key=key, values=values), self.assertRaises(ValueError):
                    bench_rates(row, 32, 1)


class ContextTests(unittest.TestCase):
    def test_context_gate_checks_uncached_work_and_unrounded_medians(self):
        baseline = dict(accelerator=GPU, prompt_tokens=105, prompt_ids=[1]*105, tokens=[2]*32,
                        new_tokens=32, cached_tokens=0,
                        prefill_s=1.01, decode_tok_s=100)
        candidate = dict(baseline, prefill_s=1.0, decode_tok_s=115)
        pair = dict(allpaka=candidate, llama=baseline)
        self.assertTrue(compare_context([pair], 32)['target_met'])
        for field, value in [('cached_tokens', 1), ('new_tokens', 31),
                             ('accelerator', None), ('accelerator', dict(GPU, kv_format='q8_0')),
                             ('prompt_ids', [2]*105), ('tokens', [3]*32), ('tokens', [2]*31),
                             ('prompt_tokens', 104), ('prefill_s', 1.00001),
                             ('decode_tok_s', 114.99999), ('decode_tok_s', float('nan'))]:
            bad = dict(pair, allpaka={**candidate, field: value})
            with self.subTest(field=field):
                self.assertFalse(compare_context([pair, bad, bad], 32)['target_met'])


class ReplayTests(unittest.TestCase):
    def test_server_reports_one_selected_accelerator(self):
        log = 'using device MTL0 (GPU A) (unknown id) - 1024 MiB free'
        self.assertEqual(llama_accelerator(log), GPU)
        self.assertEqual(llama_accelerator('using device CUDA0 (GPU (mobile)) - 32 MiB free'),
                         dict(GPU, backend='cuda', device_name='GPU (mobile)'))
        for bad in ('', 'using device CUDA1 (GPU A)', log + '\nusing device MTL1 (GPU B)'):
            with self.assertRaises(SystemExit):
                llama_accelerator(bad)

    def test_missing_or_partial_offload_is_not_a_gpu_comparison(self):
        confirm_full_offload('load_tensors: offloaded 49/49 layers to GPU')
        for text in ('', 'offloaded 0/0 layers to GPU', 'offloaded 1/49 layers to GPU'):
            with self.assertRaises(SystemExit):
                confirm_full_offload(text)

    @staticmethod
    def pair(rate=115.0, a=(1, 2), b=(1, 2)):
        return {'allpaka': dict(accelerator=GPU, prompt_tokens=[7], tokens=list(a),
                                prefill_tok_s=200, decode_tok_s=rate),
                'llama': dict(accelerator=GPU, tokens=list(b), prefill_tok_s=100, decode_tok_s=100)}

    def test_end_tokens_are_read_from_llama_model_info(self):
        log = ("print_info: EOS token = 106 '<end_of_turn>'\n"
               "print_info: EOG token     = 106 '<end_of_turn>'\n"
               "print_info: EOG token = 1 '<eos>'\n"
               "print_info: EOG token = 106 '<end_of_turn>'\n"
               "print_info: EOG token = 212 '</s>'\n")
        self.assertEqual(eog_tokens(log), [1, 106, 212])
        self.assertEqual(eog_tokens("print_info: EOS token = 3"), [])

    def test_server_can_honor_stop_tokens_in_a_chat_comparison(self):
        server = LlamaServer.__new__(LlamaServer)
        server.port = 9999
        server.accelerator = GPU
        server.excluded_tokens = [106]
        reply = {'timings': {'prompt_n': 1, 'predicted_n': 2, 'prompt_per_second': 200,
                             'predicted_per_second': 100}, 'tokens': [1, 2]}
        with patch('llama_server.post', return_value=reply) as send:
            for ignore in (True, False):
                result = server.completion([7], 2, ignore_eos=ignore)
                self.assertEqual(result['excluded_tokens'], [106] if ignore else [])
                self.assertIs(send.call_args.args[2]['ignore_eos'], ignore)

    def test_greedy_exclusions_must_be_identical_and_respected(self):
        first = self.pair()
        last = self.pair()
        for row in (first, last):
            for sample in row.values():
                sample['excluded_tokens'] = [7, 106]
        self.assertTrue(replay_summary('file', [7], 2, [first, last])['target_met'])
        for mask in ([], [106], [1, 106]):
            last['allpaka']['excluded_tokens'] = mask
            report = replay_summary('file', [7], 2, [first, last])
            self.assertFalse(report['comparability']['exclusions_match'])
            self.assertFalse(report['target_met'])
        for sample in first.values():
            sample['excluded_tokens'] = [1, 106]
        self.assertFalse(replay_summary('file', [7], 2, [first])['target_met'])

    def test_matching_tokens_cannot_hide_a_device_switch(self):
        last = self.pair()
        last['llama']['accelerator'] = dict(GPU, device_name='GPU B')
        report = replay_summary('file', [7], 2, [self.pair(), last])
        self.assertFalse(report['comparability']['gpu_and_kv_identical'])
        self.assertFalse(report['target_met'])

    def test_every_round_must_match_and_be_complete(self):
        for last in (self.pair(b=(1, 3)), self.pair(a=(1, 3), b=(1, 3)),
                     self.pair(a=(1,), b=(1,)), self.pair(a=(), b=())):
            report = replay_summary('file', [7], 2, [self.pair(), last])
            self.assertFalse(report['comparability']['comparable'])
            self.assertFalse(report['target_met'])

    def test_median_uses_full_precision(self):
        for rate, passed in ((115, True), (114.9999, False)):
            report = replay_summary('file', [7], 2, [self.pair(300), self.pair(10), self.pair(rate)])
            self.assertEqual(report['target_met'], passed)
            self.assertEqual(report['decode_passed'], passed)
        with self.assertRaises(ValueError):
            replay_summary('file', [7], 2, [self.pair(float('nan'))])


class MatchedTests(unittest.TestCase):
    def setUp(self):
        common = dict(backend='cuda', device='GPU A',
                      pp=2, rounds=1, warmup_rounds=1, prefill_chunk=512,
                      decode_context_tokens=1, decode_tokens=32, decode_seed=1,
                      decode_kind='forced_full_logits', kv_format='f16',
                      prefill_inputs=[5, 6], forced_decode_inputs=list(range(32)),
                      warmup_argmax=[1] + [0] * 32,
                      prefill_tokens_per_second=[100], decode_tokens_per_second=[100],
                      prefill_logits=[0.0, 1.0] + [0.0] * 30,
                      decode_final_logits=[2.0, 0.0] + [0.0] * 30)
        self.llama = dict(common, gpu_offload=True, profile=[])
        self.ap = dict(common, prefill_tokens_per_second=[101], decode_tokens_per_second=[115],
                       decode_fast_path=[dict(attempts=32, successes=32, declines=0)] * 2)

    def test_explicit_cpu_requires_matching_workers_and_no_offload(self):
        common = dict(backend='cpu', device='host CPU', cpu_threads=4)
        idle = dict(attempts=0, successes=0, declines=0)
        ap = dict(self.ap, **common, gpu_dispatches=0, decode_fast_path=[idle, idle])
        ll = dict(self.llama, **common, gpu_offload=False)
        check = matched['validate_pair']
        check(ap, ll, 2, 1, cpu_threads=4)
        with self.assertRaises(ValueError):
            check(ap, ll, 2, 1)
        for changed in [dict(ll, cpu_threads=8), dict(ll, gpu_offload=True),
                        dict(ll, backend='cuda'), dict(ll, profile=['sample'])]:
            with self.assertRaises(ValueError):
                check(ap, changed, 2, 1, cpu_threads=4)
        for changed in [dict(ap, gpu_dispatches=1), dict(ap, backend='metal'),
                        dict(ap, cpu_threads=1), dict(ap, decode_fast_path=[idle]),
                        dict(ap, decode_fast_path=[idle, dict(idle, attempts=1, successes=1)])]:
            with self.assertRaises(ValueError):
                check(changed, ll, 2, 1, cpu_threads=4)
        with self.assertRaisesRegex(ValueError, 'offloaded'):
            matched['engine_result']('llama', 0, json.dumps(ll), 'offloaded 2/3 layers to GPU', 4)

    def test_cpu_environment_is_local_to_the_engines(self):
        command = ['engine', 'model', '2', '3', '--paced', 'replay']
        with patch.dict(os.environ, ALLPAKA_CPU_THREADS='9'):
            cpu, env = matched['engine_invocation'](command, 4)
            self.assertEqual(cpu, [*command, '--cpu'])
            self.assertEqual(env['ALLPAKA_NO_GPU'], '1')
            self.assertEqual(env['ALLPAKA_CPU_THREADS'], '4')
            self.assertEqual(os.environ['ALLPAKA_CPU_THREADS'], '9')
            self.assertEqual(matched['engine_invocation'](command, None), (command, None))

    def paced_binaries(self, root):
        args = argparse.Namespace(model=root / 'turns', pp=2, rounds=3, pairs=2,
                                  from_prompt=True, interleave_rounds=True)
        for name, row in [('allpaka', self.ap), ('llama', self.llama)]:
            binary = root / name
            setattr(args, name, binary)
            row = dict(row, rounds=3, decode_context_tokens=2, decode_seed=None,
                       prefill_tokens_per_second=row['prefill_tokens_per_second'] * 3,
                       decode_tokens_per_second=row['decode_tokens_per_second'] * 3)
            if name == 'allpaka':
                row['decode_fast_path'] *= 2
            binary.write_text(f"""#!/usr/bin/env python3
import sys
assert sys.argv[4] == '--paced'
print('offloaded 3/3 layers to GPU', file=sys.stderr)
print('loading')
if sys.argv[5] == 'replay':
    print('READY input', flush=True)
    assert list(map(int, input().split())) == [5, 6, *range(32)]
for i in range(5):
    print('READY', i, flush=True)
    assert input() == str(i)
    with open(sys.argv[1], 'a') as f:
        print('{name}', i, file=f)
print({json.dumps(row)!r})
""")
            binary.chmod(0o755)
        return args

    def test_paced_engines_alternate_and_validate_the_same_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.paced_binaries(Path(directory))
            report = matched['compare'](args, [5, 6, *range(32)])
            self.assertTrue(report['target_met'])
            self.assertEqual(report['schedule'], 'interleaved_rounds')
            turns = []
            for pair, first in zip(report['pairs'], ('allpaka', 'llama')):
                order = pair['order']
                self.assertEqual(order[0], first)
                self.assertEqual(pair['round_order'], [order, order[::-1], order])
                for i, engines in enumerate([order, *pair['round_order'], order]):
                    turns.extend(f'{name} {i}' for name in engines)
            self.assertEqual(args.model.read_text().splitlines(), turns)

    def test_paced_engines_reject_out_of_order_or_early_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.paced_binaries(Path(directory))
            src = args.llama.read_text()
            args.llama.write_text(src.replace("'READY', i,", "'READY', 7,"))
            with self.assertRaisesRegex(ValueError, 'expected round 0'):
                matched['compare'](args)
            args.llama.write_text(src.replace('range(5)', 'range(1)'))
            with self.assertRaisesRegex(SystemExit, 'stopped before round 1'):
                matched['compare'](args)

    def test_backend_is_consistent_across_pairs(self):
        compare = matched['compare']
        args = type('Args', (), dict(allpaka=Path(__file__), llama=Path(__file__),
                                    model=Path('model'), pp=2, rounds=1, pairs=2, from_prompt=False))
        for first, second in [('metal', 'cuda'), ('cpu', 'cpu'), ('cuda', 'cuda')]:
            reports = iter([dict(self.ap, backend=first), dict(self.ap, backend=second)])

            def engine(name, *_):
                return next(reports) if name == 'allpaka' else self.llama

            with patch.dict(compare.__globals__, run_engine=engine), patch('builtins.print'):
                if first == second == 'cuda':
                    self.assertEqual(compare(args)['allpaka_backend'], 'cuda')
                else:
                    with self.assertRaises(ValueError):
                        compare(args)

    def test_gpu_identity_requires_both_reports_and_a_constant_device(self):
        for key, wrong in [('device', 'GPU B'), ('device', ''), ('device', None),
                           ('backend', 'metal'), ('backend', None)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                matched['validate_pair'](self.ap, {**self.llama, key: wrong}, 2, 1)
        for key in ['backend', 'device']:
            with self.assertRaises(ValueError):
                matched['validate_pair']({k: v for k, v in self.ap.items() if k != key},
                                         self.llama, 2, 1)
        compare = matched['compare']
        args = type('Args', (), dict(allpaka=Path(__file__), llama=Path(__file__),
                                    model=Path('model'), pp=2, rounds=1, pairs=2, from_prompt=False))
        reports = iter([self.ap, self.llama, dict(self.llama, device='GPU B'),
                        dict(self.ap, device='GPU B')])
        with patch.dict(compare.__globals__, run_engine=lambda *_: next(reports)), patch('builtins.print'):
            with self.assertRaisesRegex(ValueError, 'device changed'):
                compare(args)

    def test_metal_load_logs_must_identify_just_one_device(self):
        run = matched['run_engine']
        for engine, stdout, stderr, expected in [
            ('allpaka', 'metal: Apple M4 Max attached, 1 GiB', '', 'Apple M4 Max'),
            ('llama', '', 'using device MTL0 (Apple M4 Max) (unknown id)', 'Apple M4 Max'),
            ('llama', '', 'using device MTL0 (GPU A)\nusing device MTL1 (GPU B)', None),
            ('allpaka', 'metal: GPU A attached, 1 GiB\nmetal: GPU B attached, 2 GiB', '', None),
            ('llama', '', '', None),
        ]:
            proc = subprocess.CompletedProcess([], 0, stdout + '\n{}', stderr + '\noffloaded 3/3 layers to GPU')
            with self.subTest(engine=engine), patch('subprocess.run', return_value=proc):
                report = run(engine, 'binary', 'model', 1, 1, False, None)
                self.assertEqual(report.get('device'), expected)
                self.assertEqual(report.get('backend'), 'metal' if expected else None)

    def test_missing_tokens_wrong_depth_cpu_or_invalid_sample(self):
        for key, wrong in [('prefill_inputs', [6, 5]), ('forced_decode_inputs', [7] * 32),
                           ('decode_seed', 2), ('decode_context_tokens', 0),
                           ('kv_format', 'q8'), ('gpu_offload', False), ('profile', [1]),
                           ('prefill_logits', [float('nan'), 2]),
                           ('warmup_argmax', [0] * 32), ('warmup_argmax', [32] * 33),
                           ('gpu_offload', 1), ('decode_seed', True), ('prefill_chunk', 0),
                           ('forced_decode_inputs', [False, *range(1, 32)]),
                           ('decode_tokens_per_second', [True]),
                           ('prefill_tokens_per_second', [105, 100])]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                matched['validate_pair'](self.ap, {**self.llama, key: wrong}, 2, 1)

    def test_paired_spread_does_not_replace_the_ratio_of_medians(self):
        compare = matched['compare']
        args = type('Args', (), dict(allpaka=Path(__file__), llama=Path(__file__),
                                    model=Path('model'), pp=2, rounds=1, pairs=3, from_prompt=False))
        rates = {'allpaka': iter([118, 120, 50]), 'llama': iter([200, 100, 40])}

        def engine(name, *_):
            row = self.ap if name == 'allpaka' else self.llama
            return dict(row, decode_tokens_per_second=[next(rates[name])])

        with patch.dict(compare.__globals__, run_engine=engine), patch('builtins.print'):
            result = compare(args)
        self.assertTrue(result['target_met'])
        self.assertEqual(result['decode_ratio'], 1.18)
        self.assertEqual(result['paired_stats']['decode'],
                         dict(min_ratio=0.59, median_ratio=1.2, max_ratio=1.25,
                              pairs_at_floor=2, pair_count=3))
        self.assertEqual(result['paired_stats']['prefill']['pairs_at_floor'], 3)

    def test_host_load_and_phase_costs_are_diagnostics_only(self):
        compare = matched['compare']
        args = argparse.Namespace(allpaka=Path(__file__), llama=Path(__file__),
                                  model=Path('model'), pp=2, rounds=1, pairs=2, from_prompt=False)
        costs = [{'phase': 'decode', 'round': 1, 'gpu_schedule_ms': 99.0}]

        def engine(name, *_):
            return dict(self.ap, phase_costs=costs) if name == 'allpaka' else self.llama

        samples = [(0., 1., 2.), (100., 1., 2.), OSError(), (float('nan'), 0., 0.)]
        with patch.dict(compare.__globals__, run_engine=engine), patch('builtins.print'), \
                patch.object(os, 'getloadavg', create=True, side_effect=samples):
            report = compare(args)
        first, second = report['pairs']
        self.assertEqual(first['host_load_1m'], {'before': 0., 'after': 100.})
        self.assertEqual(second['host_load_1m'], {'before': None, 'after': None})
        self.assertEqual(report['logical_cpus'], os.cpu_count())
        self.assertEqual(first['allpaka_phase_costs'], costs)
        self.assertEqual(first['rates'], second['rates'])
        self.assertTrue(report['target_met'])
        json.dumps(report, allow_nan=False)

    def test_endpoint_disagreement_cannot_pass_at_any_speed(self):
        compare = matched['compare']
        args = type('Args', (), dict(allpaka=Path(__file__), llama=Path(__file__),
                                    model=Path('model'), pp=2, rounds=1, pairs=2, from_prompt=False))
        calls = []

        def engine(name, *_):
            calls.append(name)
            return self.ap if name == 'allpaka' else self.llama

        with patch.dict(compare.__globals__, run_engine=engine), patch('builtins.print'):
            self.assertTrue(compare(args)['target_met'])
            self.assertEqual(calls, ['allpaka', 'llama', 'llama', 'allpaka'])
            self.ap['warmup_argmax'] = list(self.llama['warmup_argmax'])
            self.ap['warmup_argmax'][23] = 1
            result = compare(args)
            self.assertTrue(result['endpoint_argmax_agrees'])
            self.assertEqual(result['warmup_argmax_mismatches'], [23])
            self.assertFalse(result['target_met'])
            self.ap['warmup_argmax'][23] = 0
            self.ap['decode_final_logits'] = [0.0, 2.0] + [0.0] * 30
            self.assertFalse(compare(args)['target_met'])

    def test_logprob_normalization_uses_every_token_and_ignores_constant_offsets(self):
        endpoint = matched['endpoint_check']
        reference = [1000.0 - i * 0.01 for i in range(32)]
        report = endpoint([v - 3000 for v in reference], reference, 0.15)
        self.assertEqual(report['top_count'], 10)
        self.assertAlmostEqual(report['max_abs_logprob_difference'], 0)
        self.assertTrue(report['within_tolerance'])
        # The first ten logits and the winning token are unchanged, but
        # the discarded tail contains most of the distribution's mass.
        report = endpoint(reference[:10] + [-1000.0] * 22, reference, 0.15)
        self.assertGreater(report['max_abs_logprob_difference'], 1.0)
        self.assertFalse(report['within_tolerance'])

    def test_model_limits_match_verify(self):
        limits = matched['logprob_limits']
        self.assertEqual(limits({}), (0.15, 0.24))
        self.assertEqual(limits(dict(layers=32, moe=False)), (0.15, 0.24))
        self.assertEqual(limits(dict(layers=33, moe=False)), (0.4, 0.9))
        self.assertEqual(limits(dict(layers=33, moe=True)), (0.5, 0.8))
        for shape in [dict(moe=True), dict(layers=0, moe=False), dict(moe=1, layers=40)]:
            with self.assertRaises(ValueError):
                limits(shape)

    def test_same_argmax_and_fast_rates_cannot_hide_wrong_probabilities(self):
        compare = matched['compare']
        args = argparse.Namespace(allpaka=Path(__file__), llama=Path(__file__),
                                  model=Path('model'), pp=2, rounds=1, pairs=2, from_prompt=False)
        for phase in ('prefill_logits', 'decode_final_logits'):
            bad = {**self.ap, phase: self.ap[phase][:10] + [-100.0] * 22}
            cases = iter([self.ap, bad])

            def engine(name, *_):
                return next(cases) if name == 'allpaka' else self.llama

            with patch.dict(compare.__globals__, run_engine=engine), patch('builtins.print'):
                result = compare(args)
            self.assertTrue(result['endpoint_argmax_agrees'])
            self.assertFalse(result['endpoint_logprobs_passed'])
            self.assertFalse(result['target_met'])

    def test_measurement_rejects_a_rebuilt_binary(self):
        compare = matched['compare']
        with tempfile.TemporaryDirectory() as tmp, patch('builtins.print'):
            engine = Path(tmp) / 'engine'
            engine.write_bytes(b'original')
            args = argparse.Namespace(allpaka=engine, llama=Path(__file__), model=Path('model'),
                                      pp=2, rounds=1, pairs=1, from_prompt=False)

            def run(name, *_):
                engine.write_bytes(b'rebuilt')
                return self.ap if name == 'allpaka' else self.llama

            with patch.dict(compare.__globals__, run_engine=run), self.assertRaisesRegex(
                    ValueError, 'binary changed'):
                compare(args)

    def test_replacing_a_secondary_shard_invalidates_the_case(self):
        measure = matched['measure']
        with tempfile.TemporaryDirectory() as tmp, patch('builtins.print'):
            first, second = [Path(tmp) / f'a-{i:05d}-of-00002.gguf' for i in (1, 2)]
            first.write_bytes(b'one')
            second.write_bytes(b'two')
            replacement = Path(tmp) / 'replacement'
            replacement.write_bytes(b'new')
            args = argparse.Namespace(model=[first], pp=[32])

            def compare(*_):
                replacement.replace(second)
                return {'target_met': True}

            with patch.dict(measure.__globals__, compare=compare), self.assertRaisesRegex(
                    ValueError, 'weights changed during measurement'):
                measure(args)

    def test_sweep_keeps_each_model_and_depth_including_failures(self):
        measure = matched['measure']
        seen = []

        def compare(workload, supplied):
            self.assertIsNone(supplied)
            seen.append((workload.model.name, workload.pp))
            return dict(pp=workload.pp, model=workload.model.name, endpoint_argmax_agrees=True,
                        allpaka_backend='metal', device='M4', cpu_threads=None,
                        binary_sha256={'allpaka': 'a', 'llama': 'b'},
                        endpoint_logprobs_passed=True, warmup_matches_measured=True,
                        warmup_argmax_mismatches=[], prefill_ratio=2, decode_ratio=1.149999
                        if len(seen) == 2 else 1.2, target_met=len(seen) != 2)

        with tempfile.TemporaryDirectory() as tmp, patch('builtins.print'), \
                patch.dict(measure.__globals__, compare=compare):
            parts = [Path(tmp) / f'a-{i:05d}-of-00002.gguf' for i in (1, 2)]
            other = Path(tmp) / 'b.gguf'
            args = argparse.Namespace(model=[parts[0], other], pp=[480, 2048])
            for path in [parts[0], other]:
                path.write_bytes(b'one')
            with self.assertRaises(FileNotFoundError):
                measure(args)
            self.assertEqual(seen, [])
            with self.assertRaises(ValueError):
                matched['model_parts'](parts[1])
            parts[1].write_bytes(b'two')
            result = measure(args)
            self.assertFalse(result['target_met'])
            self.assertTrue(result['complete'])
            self.assertEqual(result['distinct_models'], 2)
            self.assertEqual(result['passed_models'], 1)
            self.assertEqual(result['misses'], [
                dict(index=1, model=parts[0].name, pp=2048, reasons=['decode'])])
            self.assertEqual((result['passed_cases'], result['expected_cases']), (3, 4))
            self.assertEqual(seen, [(p.name, pp) for p in args.model for pp in args.pp])
            self.assertEqual(result['cases'][1]['model_files'][1]['sha256'],
                             hashlib.sha256(b'two').hexdigest())
            self.assertTrue(result['cases'][-1]['target_met'])
            first = result['cases'][0]
            for key, value in [('device', 'M5'), ('allpaka_backend', 'cpu'), ('cpu_threads', 8),
                               ('binary_sha256', {'allpaka': 'c', 'llama': 'b'})]:
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                    matched['matrix_report']([first, {**first, key: value}], 2)
            args.pp = [480]
            self.assertTrue(measure(args)['target_met'])
            args.model = [other]
            self.assertEqual(measure(args)['model'], other.name)

    def test_one_bad_depth_disqualifies_all_copies_of_the_same_weights(self):
        row = dict(pp=32, model='a.gguf', model_files=[dict(sha256='abc')],
                   allpaka_backend='metal', device='M4', cpu_threads=None,
                   binary_sha256=dict(allpaka='a', llama='b'), warmup_argmax_mismatches=[],
                   endpoint_argmax_agrees=True, endpoint_logprobs_passed=True,
                   warmup_matches_measured=True, prefill_ratio=1.01, decode_ratio=1.15,
                   target_met=True)
        other = dict(row, model='renamed.gguf', pp=480, prefill_ratio=1.009999,
                     warmup_argmax_mismatches=[4], endpoint_logprobs_passed=False,
                     target_met=False)
        report = matched['matrix_report']([row, other, row], 3)
        self.assertEqual((report['distinct_models'], report['passed_models']), (1, 0))
        self.assertEqual(report['passed_cases'], 2)
        self.assertEqual(report['misses'][0]['reasons'],
                         ['prefill', 'warmup_argmax', 'endpoint_logprobs_passed'])
        with self.assertRaisesRegex(ValueError, 'inconsistent qualification'):
            matched['matrix_report']([dict(other, target_met=True)], 1)
        with self.assertRaisesRegex(ValueError, 'invalid throughput ratio'):
            matched['matrix_report']([dict(row, decode_ratio=float('nan'))], 1)

    def test_repeated_options_extend_the_matrix_and_interruption_keeps_only_fresh_cases(self):
        main = matched['main']
        seen = []

        def compare(workload, supplied):
            seen.append((workload.model.name, workload.pp))
            if len(seen) == 3:
                raise SystemExit('engine failed')
            return dict(pp=workload.pp, model=workload.model.name, endpoint_argmax_agrees=True,
                        allpaka_backend='metal', device='M4', cpu_threads=None,
                        binary_sha256={'allpaka': 'a', 'llama': 'b'},
                        endpoint_logprobs_passed=True, warmup_argmax_mismatches=[], warmup_matches_measured=True,
                        prefill_ratio=1.01, decode_ratio=1.15, target_met=True)

        with tempfile.TemporaryDirectory() as tmp, patch('builtins.print'), \
                patch.dict(main.__globals__, compare=compare):
            root = Path(tmp)
            out = root / 'result.json'
            out.write_text('{"target_met": true}')
            a, b = root / 'a.gguf', root / 'b.gguf'
            for path in (a, b):
                path.write_bytes(b'same gguf')
            cmd = ['bench-matched', '--allpaka', __file__, '--llama', __file__, '--out', str(out),
                   '--model', str(a), '--pp', '32', '--model', str(b), '--pp', '2048']
            with patch('sys.argv', cmd):
                with self.assertRaisesRegex(SystemExit, 'engine failed'):
                    main()
                report = json.loads(out.read_text())
                self.assertEqual(seen, [('a.gguf', 32), ('a.gguf', 2048), ('b.gguf', 32)])
                self.assertFalse(report['complete'])
                self.assertFalse(report['target_met'])
                self.assertIsNone(report['passed_models'])
                self.assertEqual(len(report['cases']), 2)
                self.assertEqual((report['passed_cases'], report['expected_cases']), (2, 4))
                main()
                report = json.loads(out.read_text())
                self.assertTrue(report['complete'])
                self.assertTrue(report['target_met'])
                self.assertEqual(report['distinct_models'], 1)
                self.assertEqual(report['passed_models'], 1)
                self.assertEqual(report['misses'], [])
                self.assertEqual([row['pp'] for row in report['cases']], [32, 2048, 32, 2048])

    def test_decode_after_the_entire_prompt_requires_no_reset_and_no_seed(self):
        for row in (self.ap, self.llama):
            row.update(decode_context_tokens=2, decode_seed=None)
        matched['validate_pair'](self.ap, self.llama, 2, 1, from_prompt=True)
        self.llama['decode_seed'] = 1
        with self.assertRaises(ValueError):
            matched['validate_pair'](self.ap, self.llama, 2, 1, from_prompt=True)

    def test_replay_checks_inputs_even_if_both_engines_agree(self):
        compare = matched['compare']
        args = type('Args', (), dict(allpaka=Path(__file__), llama=Path(__file__),
                                    model=Path('model'), pp=2, rounds=1, pairs=2, from_prompt=True))
        rows = {'allpaka': self.ap, 'llama': self.llama}
        for row in rows.values():
            row.update(decode_context_tokens=2, decode_seed=None)
        ids = [5, 6, *range(32)]
        with patch.dict(compare.__globals__, run_engine=lambda name, *_: rows[name]), patch('builtins.print'):
            report = compare(args, ids)
            self.assertTrue(report['target_met'])
            self.assertEqual(report['input_source'], 'replay')
            with self.assertRaises(ValueError):
                compare(args, [6, 5, *range(32)])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'ids.json'
            path.write_text(json.dumps(ids))
            self.assertEqual(matched['read_tokens'](path), ids)
            for invalid in (ids[:32], [True] + ids, [-1] + ids, [2**31] + ids, {'ids': ids}):
                path.write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    matched['read_tokens'](path)

    def test_invalid_medians_never_pass(self):
        for value in [True, 0, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                target(dict(prefill=value, decode=200), dict(prefill=100, decode=100))


if __name__ == '__main__':
    unittest.main()
