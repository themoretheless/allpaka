#!/usr/bin/env python3
"""Integration smoke test for the installed Studio window and its sibling engine.

Requires a desktop session, a bundled app and a real single-file GGUF. Uses a
temporary workspace and data directory. No LAN connection or downloads.
"""

import argparse
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import Request, build_opener, ProxyHandler


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_for(check, seconds=15):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        time.sleep(0.1)
    raise TimeoutError("Timed out waiting for Studio or its local engine")


def test(program, path):
    if not program.is_file() or not path.is_file() or path.suffix.lower() != ".gguf":
        raise ValueError("Specify the path to the bundled Studio executable and a GGUF")
    model_port, ui_port = free_port(), free_port()
    while ui_port == model_port:
        ui_port = free_port()
    address = f"127.0.0.1:{ui_port}"
    url = "http://" + address
    http = build_opener(ProxyHandler({}))

    def offline():
        with socket.socket() as sock:
            return sock.connect_ex(("127.0.0.1", model_port)) != 0

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("ALLPAKA_") and not k.endswith("_API_KEY")}
        env.update(HF_HUB_CACHE=str(path.parent), ALLPAKA_COORDINATOR_IP="127.0.0.1")
        args = [program, "--bind", address, "--workspace", root, "--data-dir", root / "history",
                "--model-port", str(model_port), "--client"]
        with subprocess.Popen(args, cwd=root, env=env) as proc:
            try:
                def token():
                    assert proc.poll() is None
                    try:
                        with http.open(url, timeout=1) as r:
                            return re.search(r'allpaka-token" content="([^"]+)', r.read().decode())[1]
                    except OSError:
                        return None

                headers = {"Content-Type": "application/json", "X-Allpaka-Client": "studio",
                           "X-Allpaka-Token": wait_for(token)}

                def api(action, **fields):
                    payload = json.dumps(dict(action=action, **fields)).encode()
                    req = Request(url + "/api/desktop/models", payload, headers)
                    with http.open(req, timeout=30) as r:
                        return json.load(r)

                def reject(status, action, **fields):
                    try:
                        api(action, **fields)
                    except HTTPError as err:
                        err.close()
                        assert err.code == status, err.code
                    else:
                        raise AssertionError("Unexpected desktop request accepted")

                result = api("list")
                assert result["port"] == model_port and not result["managed"]
                [key] = [item["key"] for item in result["models"]
                         if item["name"] == path.stem and item["bytes"] == path.stat().st_size]
                reject(400, "start", key=str(path))
                reject(422, "start", key=key, bind="0.0.0.0")
                with socket.socket() as external:
                    external.bind(("127.0.0.1", model_port))
                    external.listen()
                    reject(409, "start", key=key)
                    assert not api("status")["managed"]

                def launch():
                    instance = api("start", key=key)["managed"]["instance"]

                    def running():
                        snapshot = api("status")
                        assert not snapshot["error"], snapshot["error"]
                        managed = snapshot["managed"]
                        assert managed["instance"] == instance and managed["key"] == key
                        return managed["model"]

                    print("Ready", wait_for(running, 120))
                    return instance

                first = launch()
                reject(409, "start", key=key)
                reject(409, "stop", instance="wrong")
                api("stop", instance=first)
                wait_for(offline)
                second = launch()
                reject(409, "stop", instance=first)
                assert api("status")["managed"]["instance"] == second
            finally:
                if proc.poll() is None:
                    proc.terminate()
        wait_for(offline)
        print("PASS desktop app, GGUF identity, busy port, stop, restart, parent exit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    test(args.program.resolve(), args.model.resolve())
