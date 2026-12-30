"""OpenAI-compatible router in front of N backends.

python -m kvrouter.proxy --backends http://127.0.0.1:8001,http://127.0.0.1:8002 --port 8000
One process holds the prefix index: run one router, or accept that each copy learns its own.
"""
import argparse
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .router import Autoscaler, Router, block_hashes

BLOCK_CHARS = 256  # characters, so the router needs no tokenizer


def prompt_text(body):
    if "messages" in body:
        return "".join(f"{m.get('role')}:{m.get('content')}\n" for m in body["messages"])
    return str(body.get("prompt", ""))


def make_server(backends, port=0, policy="prefix_bounded", slots=8, cache_blocks=1024, load_factor=1.25):
    router, scaler, lock = Router(len(backends), policy, cache_blocks, load_factor), Autoscaler(slots), threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path != "/metrics":
                return self.send_error(404)
            with lock:
                total = sum(router.inflight)
                text = f"kvrouter_desired_replicas {scaler.desired(time.monotonic(), total)}\n"
                text += "".join(f'kvrouter_inflight{{replica="{i}"}} {n}\n' for i, n in enumerate(router.inflight))
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.end_headers()
            self.wfile.write(text.encode())

        def do_POST(self):
            if self.path not in ("/v1/completions", "/v1/chat/completions"):
                return self.send_error(404)
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            try:
                hashes = block_hashes(prompt_text(json.loads(raw)), BLOCK_CHARS)
            except (ValueError, AttributeError, TypeError):
                return self.send_error(400, "bad JSON body")
            with lock:
                rep = router.route(hashes)
                scaler.desired(time.monotonic(), sum(router.inflight))
            try:
                req = urllib.request.Request(backends[rep] + self.path, raw, {"Content-Type": "application/json"})
                if self.headers.get("Authorization"):
                    req.add_header("Authorization", self.headers["Authorization"])
                try:
                    upstream = urllib.request.urlopen(req, timeout=600)
                except urllib.error.HTTPError as e:
                    upstream = e  # pass the backend's status and body through
                except OSError:
                    return self.send_error(502, "backend unreachable")
                with upstream:
                    self.send_response(upstream.status)
                    self.send_header("Content-Type", upstream.headers.get("Content-Type", "application/json"))
                    self.send_header("X-Replica", str(rep))
                    self.end_headers()
                    while chunk := upstream.read1(65536):
                        self.wfile.write(chunk)
                        self.wfile.flush()
            finally:
                with lock:
                    router.done(rep)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", required=True, help="comma separated base URLs")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--policy", default="prefix_bounded", choices=Router.POLICIES)
    ap.add_argument("--slots", type=int, default=8, help="concurrent requests per backend, for the scaling signal")
    a = ap.parse_args()
    make_server(a.backends.split(","), a.port, a.policy, a.slots).serve_forever()


if __name__ == "__main__":
    main()
