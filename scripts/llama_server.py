"""Loopback llama-server control shared by the paired GPU benchmarks."""
import json
import re
import socket
import subprocess
import tempfile
import time
import urllib.request

from llama_target import confirm_full_offload, llama_accelerator


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def post(port, path, body, timeout=600):
    request = urllib.request.Request(f'http://127.0.0.1:{port}{path}', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def eog_tokens(startup):
    """Read the full end-of-generation set used by llama.cpp's ignore_eos."""
    return sorted({int(token) for token in re.findall(r'\bEOG token\s*=\s*(\d+)\b', startup)})


class LlamaServer:
    def __init__(self, binary, model, context):
        self.port = free_port()
        with tempfile.TemporaryFile() as log:
            self.process = subprocess.Popen([
                binary, '-m', model, '--host', '127.0.0.1', '--port', str(self.port),
                '-ngl', '99', '-np', '1', '-ctk', 'f16', '-ctv', 'f16', '-c', str(context),
                '-lv', '4',  # llama.cpp reports the offloaded layer count at this level.
            ], stdout=subprocess.DEVNULL, stderr=log)
            try:
                self.wait_ready(log)
            except BaseException:
                self.close()
                raise

    def wait_ready(self, log):
        for _ in range(1200):
            if self.process.poll() is not None:
                log.seek(0)
                raise SystemExit('llama-server exited\n' + log.read().decode(errors='replace')[-2000:])
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{self.port}/health', timeout=2) as r:
                    if r.status == 200:
                        log.seek(0)
                        startup = log.read().decode(errors='replace')
                        confirm_full_offload(startup)
                        self.accelerator = llama_accelerator(startup)
                        self.excluded_tokens = eog_tokens(startup)
                        return
            except OSError:
                time.sleep(0.5)
        raise SystemExit('llama-server did not become ready')

    def tokenize(self, text):
        return [t if isinstance(t, int) else t['id'] for t in
                post(self.port, '/tokenize', {'content': text, 'add_special': True})['tokens']]

    def completion(self, ids, n, *, ignore_eos=True):
        reply = post(self.port, '/completion', {
            'prompt': ids, 'n_predict': n, 'temperature': 0, 'top_k': 1, 'cache_prompt': False,
            'return_tokens': True, 'ignore_eos': ignore_eos})
        timings = reply['timings']
        if (timings['prompt_n'] != len(ids) or timings['predicted_n'] != n
                or reply.get('truncated') or timings.get('cache_n', 0)):
            raise SystemExit('llama-server did not run the full uncached replay workload')
        return {'accelerator': self.accelerator,
                'prefill_tok_s': timings['prompt_per_second'],
                'decode_tok_s': timings['predicted_per_second'],
                'tokens': reply.get('tokens', []),
                'excluded_tokens': self.excluded_tokens if ignore_eos else []}

    def close(self):
        self.process.kill()
        self.process.wait()
