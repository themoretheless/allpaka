"""Common throughput checks for the Python llama.cpp comparisons."""
import hashlib
import math
import os
import re

MINIMUM_RATIOS = {'prefill': 1.01, 'decode': 1.15}
PHASES = tuple(MINIMUM_RATIOS)


def model_parts(path):
    split = re.fullmatch(r'(.+)-(\d{5})-of-(\d{5})\.gguf', path.name)
    if not split:
        return [path]
    if split[2] != '00001' or int(split[3]) == 0:
        raise ValueError('pass the first shard of a split GGUF')
    return [path.with_name(f'{split[1]}-{i:05d}-of-{split[3]}.gguf')
            for i in range(1, int(split[3]) + 1)]


def file_digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def check_environment():
    for name in ('ALLPAKA_SKIP', 'ALLPAKA_PF_SKIP', 'ALLPAKA_NO_STAGE_BARRIER',
                 'ALLPAKA_NO_BARRIER', 'ALLPAKA_ATTN_ZERO', 'ALLPAKA_GDN_ZERO',
                 'ALLPAKA_MOE_ZERO', 'LLAMA_MATCHED_PROFILE'):
        if name in os.environ:
            raise SystemExit(f'cannot benchmark with {name} set')


def valid_rate(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def bench_rates(row, tokens, rounds):
    """Use the measured durations when llama-bench also emits rounded rates."""
    rates = row['samples_ts']
    if not isinstance(rates, list) or len(rates) != rounds or not all(map(valid_rate, rates)):
        raise ValueError('invalid llama-bench rates')
    durations = row.get('samples_ns')
    if durations is None:
        return rates
    if (not isinstance(durations, list) or len(durations) != rounds
            or any(type(ns) is not int or ns < 1 for ns in durations)):
        raise ValueError('invalid llama-bench durations')
    return [tokens * 1e9 / ns for ns in durations]


def confirm_full_offload(log):
    loaded = re.search(r'offloaded (\d+)/(\d+) layers to GPU', log)
    if not loaded or int(loaded[1]) == 0 or loaded[1] != loaded[2]:
        raise SystemExit('cannot confirm full llama.cpp GPU offload')


def llama_accelerator(log):
    """Identify the selected accelerator, ignoring other available devices."""
    selected = set(re.findall(r'using device (\S+) \((.+?)\)(?= \(| - |\r?$)', log, re.M))
    if len(selected) != 1:
        raise SystemExit('cannot confirm a single llama.cpp accelerator')
    ordinal, name = selected.pop()
    backend = {'MTL0': 'metal', 'Metal': 'metal', 'CUDA0': 'cuda'}.get(ordinal)
    if not backend or not name.strip():
        raise SystemExit('expected Metal or CUDA device 0')
    return dict(backend=backend, device_name=name, kv_format='f16')


def same_accelerator(rows):
    """Every phase must use the same named GPU and the requested KV format."""
    gpu = rows[0].get('accelerator') if rows else None
    return (isinstance(gpu, dict) and gpu.get('backend') in ('metal', 'cuda')
            and isinstance(gpu.get('device_name'), str) and bool(gpu['device_name'].strip())
            and gpu.get('kv_format') == 'f16' and all(row.get('accelerator') == gpu for row in rows))


def target(allpaka, llama, comparable=True):
    """Inputs are unrounded medians in tokens/s, indexed by phase."""
    result = {'minimum_ratios': MINIMUM_RATIOS.copy()}
    for phase in PHASES:
        if not all(valid_rate(engine[phase]) for engine in (allpaka, llama)):
            raise ValueError(f'invalid {phase} median')
        ratio = allpaka[phase] / llama[phase]
        if not valid_rate(ratio):
            raise ValueError(f'invalid {phase} ratio')
        result[f'{phase}_ratio'] = ratio
        result[f'{phase}_passed'] = comparable and ratio >= MINIMUM_RATIOS[phase]
    result['target_met'] = all(result[f'{phase}_passed'] for phase in PHASES)
    return result
