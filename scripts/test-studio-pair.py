#!/usr/bin/env python3
"""Two independent Studio processes on loopback, each with its own mock model.

Exercises the same pairing and team APIs as both desktop windows. The test uses
neither external services nor stored API keys. It does not qualify another OS.
"""
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import threading
import time
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler, Request

ROOT = Path(__file__).resolve().parents[1]
BINARY = Path(os.environ.get("ALLPAKA_TEST_BINARY", ROOT / "target/debug/allpaka"))
HTTP = build_opener(ProxyHandler({}))


def wait(check):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        value = check()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("Studio timeout")


def rejected(operation, expected):
    try:
        operation()
    except HTTPError as exc:
        assert exc.code in expected, exc.code
        exc.close()
    else:
        raise AssertionError("Studio accepted an invalid request")


@contextmanager
def instance(root, name):
    model = name + "-model"
    calls = []

    class Mock(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            assert self.path == "/v1/models"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"data": [{"id": model}]}).encode())

        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert request["model"] == model and "tools" not in request
            assert "PRIVATE_PROJECT" not in json.dumps(request)
            assert not self.headers.get("Authorization")
            calls.append(request)
            body = {"choices": [{"delta": {"content": f"{name}_{len(calls)}"},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}}
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(f"data: {json.dumps(body)}\n\ndata: [DONE]\n\n".encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Mock) as mock:
        threading.Thread(target=mock.serve_forever, daemon=True).start()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            bind = f"127.0.0.1:{sock.getsockname()[1]}"
        workspace = root / name / "PRIVATE_PROJECT"
        workspace.mkdir(parents=True)
        (workspace / "AGENTS.md").write_text("PRIVATE_PROJECT")
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("ALLPAKA_") and not k.endswith("_API_KEY")}
        env.update(ALLPAKA_WORKER_NAME=name, ALLPAKA_COORDINATOR_IP="127.0.0.1",
                   ALLPAKA_LOCAL_BASE_URL=f"http://127.0.0.1:{mock.server_port}/v1")
        with subprocess.Popen([BINARY, "studio", "--bind", bind, "--workspace", workspace,
                               "--data-dir", root / name / "data"], env=env,
                              stdout=subprocess.DEVNULL) as proc:
            try:
                url = "http://" + bind + "/"

                def ready():
                    assert proc.poll() is None
                    try:
                        with HTTP.open(url, timeout=1) as r:
                            return re.search(r'allpaka-token" content="([^"]+)', r.read().decode())[1]
                    except OSError:
                        return None

                token = wait(ready)

                def api(path, payload=None):
                    headers = {"X-Allpaka-Client": "studio", "X-Allpaka-Token": token,
                               "Content-Type": "application/json"}
                    data = None if payload is None else json.dumps(payload).encode()
                    with HTTP.open(Request(url + "api/" + path, data, headers), timeout=10) as response:
                        return json.load(response)

                yield api, calls
            finally:
                if proc.poll() is None:
                    proc.terminate()
                mock.shutdown()


def test():
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        a, a_calls = stack.enter_context(instance(Path(tmp), "host"))
        b, b_calls = stack.enter_context(instance(Path(tmp), "peer"))
        peer = b("swarm/client")
        assert peer["desktop_models"] is False
        rejected(lambda: b("desktop/models", dict(action="list")), [404])
        profile = dict(model="peer-model", port=peer["port"])
        save = dict(action="save_profile", profile=profile)
        rejected(lambda: b("swarm/client", dict(save, profile=dict(profile, model="absent"))), [400])
        rejected(lambda: b("swarm/client", dict(save, profile=dict(profile, invitation="ticket"))), [422])
        assert b("swarm/client", save)["profile"] == profile
        assert b("swarm/client", dict(action="profile"))["profile"] == profile
        path = Path(tmp) / "peer" / "data" / "studio-client.state"
        assert json.loads(path.read_text()) == [profile]
        invitation = a("swarm/invite", {})
        assert invitation["expires_in"] == 180
        ticket = invitation["invitation"]
        assert ticket.startswith("allpaka://127.0.0.1:")
        connect = dict(action="connect", invitation=ticket, model="peer-model")
        rejected(lambda: b("swarm/client", dict(connect, model="host-model")), [400])
        b("swarm/client", connect)
        pending = wait(lambda: a("swarm/connections")["pending"])[0]
        code = pending["code"]
        link = pending["worker"]
        assert len(code) == 8
        assert wait(lambda: b("swarm/client")["connection"]["code"]) == code
        probe = dict(provider="local", worker=link)
        assignment = dict(worker=link, agents=dict(model="peer-model", labels=["reviewer"]))
        rejected(lambda: a("swarm/probe", probe), [400, 502])
        rejected(lambda: a("swarm/client/agents", assignment), [400])
        rejected(lambda: a("swarm/connections", dict(worker=link, code="wrong")), [400])
        a("swarm/connections", dict(worker=link, code=code))
        rejected(lambda: b("swarm/client", dict(action="confirm", code="wrong")), [400])
        assert not a("swarm/connections")["workers"] and not b_calls
        b("swarm/client", dict(action="confirm", code=code))
        assert wait(lambda: a("swarm/connections")["workers"])[0]["name"] == "peer"
        assert a("swarm/probe", probe)["models"] == ["peer-model"]
        assert a("swarm/client/agents", assignment)["ok"]
        assigned = b("swarm/client")["connection"]
        assert assigned["agents"] == ["reviewer"] and assigned["calls"] == 0
        assert not assigned["code"] and assigned["phase"] == "ready"
        wrong = deepcopy(assignment)
        wrong["agents"]["model"] = "host-model"
        rejected(lambda: a("swarm/client/agents", wrong), [400])
        members = [dict(label="author", provider="local", model="host-model", model_only=True),
                   dict(label="reviewer", provider="local", model="peer-model",
                        worker=link, worker_name="peer", model_only=True)]
        swarm = dict(members=members, synthesis_member="author", rounds=1, dialogue_rounds=1)
        saved = a("swarm/teams", dict(name="Pair", swarm=swarm))
        assert saved["revision"] == 1 and link not in json.dumps(saved)
        assert saved["swarm"]["members"][1]["worker_name"] == "peer"
        assert ticket not in json.dumps(saved) and code not in json.dumps(saved)
        settings = dict(provider="local", model="host-model", project_id="default",
                        mode="swarm", swarm=swarm)
        rejected(lambda: a("sessions", dict(settings, swarm=saved["swarm"])), [400])
        session = "sessions/" + a("sessions", settings)["id"]
        action = dict(kind="send", text="Compare the evidence", settings=settings, images=[])
        a(session + "/actions", action)

        def finished():
            snapshot = a(session)
            assert snapshot["status"] != "error", snapshot.get("error")
            return snapshot if snapshot["status"] == "idle" and len(snapshot["messages"]) >= 2 else None

        result = wait(finished)
        message = result["messages"][-1]
        assert message["content"] == "host_5"
        assert message["model"] == "host-model" and message["provider"] == "local"
        assert len(message["swarm_dialogue"]) == 6
        assert all(p["status"] == "done" for p in message["swarm_dialogue"])
        assert len(a_calls) == 5 and len(b_calls) == 4
        assert "peer_2" in json.dumps(a_calls[2]) and "host_2" in json.dumps(b_calls[2])
        assert "peer_3" in json.dumps(a_calls[3]) and "host_3" in json.dumps(b_calls[3])
        assert "peer_4" in json.dumps(a_calls[4])
        activity = b("swarm/client")["connection"]
        assert [j["stage"] for j in activity["jobs"]] == ["revision", "answer", "question", "report"]
        assert all(j["status"] == "done" and j["agent"] == "reviewer" and j["prompt"]
                   and j["content"].startswith("peer_") for j in activity["jobs"])
        assert ticket not in json.dumps(result) and code not in json.dumps(activity)
        b("swarm/client", dict(action="disconnect"))
        wait(lambda: not a("swarm/connections")["workers"])
        assert b("swarm/client")["connection"] is None
        assert json.loads(path.read_text()) == [profile]
        assert b("swarm/client", dict(action="save_profile", profile=None))["profile"] is None
        assert json.loads(path.read_text()) == []
        rejected(lambda: a(session + "/actions", action), [400])
        assert len(a_calls) == 5 and len(b_calls) == 4
        print("PASS two Studio processes, bilateral pairing, client agents, 6 messages, 9 calls, disconnect")


if __name__ == "__main__":
    test()
