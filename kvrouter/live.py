"""Benchmark the proxy against real llama.cpp servers on this machine.

python -m kvrouter.live --server /path/to/llama-server --model /path/to/model.gguf
All replicas share one machine, so this shows cache reuse and its TTFT effect, not cluster throughput.
"""
import argparse
import json
import platform
import random
import subprocess
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .proxy import make_server
from .router import Router
from .sim import percentile

WORDS = ("disk node quota token bucket region backup restore policy alert queue shard index cache build "
         "deploy rollback cert proxy route volume latency user ticket").split()
REPLICAS, SLOTS, FAMILIES, REQUESTS, CONCURRENCY = 3, 4, 12, 150, 3


def prompts(seed):
    rng = random.Random(seed)
    def text(n):
        return " ".join(rng.choice(WORDS) for _ in range(n))
    systems = [f"Support guide {f}. {text(rng.randint(500, 900))}" for f in range(FAMILIES)]
    weights = [1 / (k + 1) ** 0.8 for k in range(FAMILIES)]
    return [f"{rng.choices(systems, weights)[0]}\nQuestion: {text(30)}\nAnswer:" for _ in range(REQUESTS)]


def ask(url, prompt):
    body = json.dumps({"prompt": prompt, "max_tokens": 8, "temperature": 0, "stream": True}).encode()
    start, first, timings = time.perf_counter(), None, None
    with urllib.request.urlopen(urllib.request.Request(url, body), timeout=600) as resp:
        for line in resp:
            if line.startswith(b"data: {"):
                first = first or time.perf_counter()
                timings = json.loads(line[6:]).get("timings", timings)
    if not first or not timings:
        raise RuntimeError("backend sent no tokens or no timings")
    return (first - start) * 1000, timings["cache_n"], timings["cache_n"] + timings["prompt_n"]


def healthy(port, proc):
    for _ in range(3000):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server on {port} exited with {proc.returncode}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
            return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError(f"llama-server on {port} not ready")


def run(policy, args, work, log):
    ports = [args.base_port + i for i in range(REPLICAS)]
    procs, proxy = [], None
    try:
        for port in ports:  # fresh servers per policy, so every policy starts cold
            procs.append(subprocess.Popen(
                [args.server, "-m", args.model, "--port", str(port), "-np", str(SLOTS), "-c", str(2048 * SLOTS),
                 "--cache-ram", "0"], stdout=log, stderr=log))
        for port, proc in zip(ports, procs):
            healthy(port, proc)
            ask(f"http://127.0.0.1:{port}/v1/completions", "warm up")
        # cache_blocks: about what SLOTS prompts of ~4000 characters occupy
        proxy = make_server([f"http://127.0.0.1:{p}" for p in ports], policy=policy, slots=SLOTS, cache_blocks=SLOTS * 18)
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{proxy.server_address[1]}/v1/completions"
        with ThreadPoolExecutor(CONCURRENCY) as pool:
            got = list(pool.map(lambda p: ask(url, p), work))
    finally:
        if proxy:
            proxy.shutdown()
            proxy.server_close()
        for proc in procs:
            proc.terminate()
        for proc in procs:
            proc.wait()
    ttft = [g[0] for g in got]
    return {"hit_rate": round(sum(g[1] for g in got) / sum(g[2] for g in got), 3),
            "ttft_mean_ms": round(sum(ttft) / len(ttft), 1),
            "ttft_p95_ms": round(percentile(ttft, 95), 1),
            "mean_prompt_tokens": round(sum(g[2] for g in got) / len(got))}


def machine():
    if platform.system() != "Darwin":
        return f"{platform.system()} {platform.machine()}"
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    return f"macOS, {chip}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-port", type=int, default=8791)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--runs", type=int, default=3, help="repeats per policy, reported as the mean")
    args = ap.parse_args()
    work = prompts(args.seed)
    version = subprocess.run([args.server, "--version"], capture_output=True, text=True).stderr.strip().splitlines()
    out = {"machine": machine(), "model": Path(args.model).name,
           "server": next((v for v in version if v.startswith("version")), "llama.cpp"),
           "replicas": REPLICAS, "slots": SLOTS, "requests": REQUESTS, "concurrency": CONCURRENCY, "runs": args.runs,
           "results": {}}
    log = tempfile.NamedTemporaryFile("w", prefix="llama-", suffix=".log", delete=False)
    print("server log:", log.name, flush=True)
    for policy in Router.POLICIES:
        runs = [run(policy, args, work, log) for _ in range(args.runs)]
        out["results"][policy] = {k: round(sum(r[k] for r in runs) / len(runs), 3) for k in runs[0]}
        print(policy, out["results"][policy], flush=True)
    path = Path(__file__).resolve().parent.parent / "docs" / "live.js"
    path.write_text("// measured by python -m kvrouter.live, not reproducible to the digit\nwindow.LIVE = "
                    + json.dumps(out, indent=1) + ";\n")


if __name__ == "__main__":
    main()
