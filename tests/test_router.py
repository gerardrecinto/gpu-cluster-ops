import json
import threading
import urllib.request
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from kvrouter.proxy import make_server
from kvrouter.router import Autoscaler, BlockCache, Router, block_hashes
from kvrouter.sim import Config, simulate


def test_hashes_share_only_the_common_prefix():
    a, b = block_hashes("aaaabbbbcccc", 4), block_hashes("aaaaXXXXcccc", 4)
    assert a[0] == b[0] and a[1] != b[1] and a[2] != b[2]
    assert block_hashes("abc", 4) == []


def test_cache_evicts_tail_before_shared_head():
    c = BlockCache(2)
    c.add([b"head", b"mid", b"tail"])
    assert c.match([b"head", b"mid", b"tail"]) == 2


def test_prefix_goes_back_to_the_warm_replica():
    r = Router(3)
    first = r.route([b"a", b"b"])
    r.done(first)
    assert r.route([b"a", b"b", b"c"]) == first


def test_bounded_load_spills_a_hot_prefix():
    bounded, unbounded = Router(4), Router(4, "prefix")
    for _ in range(40):
        bounded.route([b"hot"])
        unbounded.route([b"hot"])
    assert max(unbounded.inflight) == 40
    assert max(bounded.inflight) <= 13  # ceil(1.25 * 40 / 4)


def test_cold_requests_go_to_the_least_loaded():
    r = Router(3)
    r.inflight = [2, 0, 2]
    assert r.route([b"new"]) == 1


def test_bad_arguments():
    with pytest.raises(ValueError):
        Router(2, "random")
    with pytest.raises(ValueError):
        Router(2, load_factor=0.5)


def test_autoscaler_scales_up_at_once_and_down_after_the_hold():
    s = Autoscaler(slots=10, target=0.5, hold_s=60)
    assert s.desired(0, 20) == 4
    assert s.desired(30, 0) == 4
    assert s.desired(61, 0) == 1


def test_sim_is_seeded():
    cfg = replace(Config(), requests=300)
    assert simulate(cfg, "prefix_bounded", 7) == simulate(cfg, "prefix_bounded", 7)
    assert simulate(cfg, "prefix_bounded", 7) != simulate(cfg, "prefix_bounded", 8)


def test_sim_shows_the_gain_and_the_hot_prefix_cost():
    cfg = replace(Config(), requests=1000)
    assert simulate(cfg, "prefix_bounded", 1)["hit_rate"] > simulate(cfg, "round_robin", 1)["hit_rate"] + 0.15
    hot = replace(cfg, zipf=2.0)
    assert simulate(hot, "prefix", 1)["imbalance"] > simulate(hot, "prefix_bounded", 1)["imbalance"] + 0.5


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"port": self.server.server_address[1]}).encode())


def serve(server):
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}"


def test_proxy_forwards_and_keeps_affinity():
    backends = [ThreadingHTTPServer(("127.0.0.1", 0), Fake) for _ in range(2)]
    proxy = make_server([serve(b) for b in backends])
    url = serve(proxy)
    body = json.dumps({"messages": [{"role": "system", "content": "x" * 2000}]}).encode()
    try:
        seen = {urllib.request.urlopen(url + "/v1/chat/completions", body).headers["X-Replica"] for _ in range(4)}
        metrics = urllib.request.urlopen(url + "/metrics").read().decode()
    finally:
        for s in [proxy, *backends]:
            s.shutdown()
            s.server_close()
    assert len(seen) == 1
    assert "kvrouter_desired_replicas 1" in metrics
