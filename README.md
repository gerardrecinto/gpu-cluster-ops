# gpu-cluster-ops

**Live site:** [watch the router and size a model in your browser](https://gerardrecinto.github.io/gpu-cluster-ops/)

[![gpu-cluster-ops site](docs/og.png)](https://gerardrecinto.github.io/gpu-cluster-ops/)

Run LLM inference on GPU Kubernetes nodes: size it, provision the nodes, deploy the server, route requests to warm KV caches, alert on the GPUs.

- `gpucap/plan.py`: estimates weights (at the chosen precision) plus KV cache (kept at fp16) and returns the GPU count (power of two, for tensor parallelism).
  `python -m gpucap.plan llama3-70b fp16 8192 8 a100-80` prints `150.4 GiB -> 4 x a100-80`.
- `kvrouter/`: routes each request to the replica that already holds its prompt prefix, with a load bound and a desired-replica signal. See below.
- `helm/llm-serve`: vLLM (default) or TGI on GPU nodes. Requests `nvidia.com/gpu`, tolerates the GPU taint, mounts `/dev/shm` for tensor parallel, caches weights on a PVC, has a startup probe and a PDB.
- `terraform/`: EKS GPU managed node group with the NVIDIA AMI, a taint, and scale-to-zero.
- `monitoring/gpu-alerts.yaml`: PrometheusRule for XID errors, temperature, memory, idle GPUs, and vLLM queue depth (DCGM exporter metrics).
- `docs/RUNBOOK.md`: node failure, backlog, and DR, with the trade-offs stated. `docs/CONTROLS.md`: SOC 2 and ISO 27001 mapping.

## Quickstart

```bash
git clone https://github.com/gerardrecinto/gpu-cluster-ops
cd gpu-cluster-ops
python3 -m venv .venv && . .venv/bin/activate
pip install pytest
python -m pytest -q tests
python -m gpucap.plan llama3-70b fp16 8192 8 a100-80
python -m kvrouter.bench        # simulation, rewrites docs/data.js
helm lint helm/llm-serve        # needs Helm
```

## Prefix-aware router

The router splits the prompt into blocks, chain-hashes them, and picks the replica with the longest cached prefix among those under `ceil(1.25 x average load)`. No match means least loaded. It is standard-library Python.

```bash
python -m kvrouter.proxy --backends http://127.0.0.1:8001,http://127.0.0.1:8002 --port 8000
curl -s localhost:8000/metrics  # kvrouter_desired_replicas, kvrouter_inflight
```

`kvrouter_desired_replicas` is in-flight requests over 70% of slots per replica: up at once, down after 60 s. No HPA or KEDA object is wired to it yet.

### Simulation

Assumed replica speeds (4000 tok/s prefill, 40 tok/s decode, 4 replicas, 8 slots, 256 cached blocks of 128 tokens), 5 seeds, 4000 requests each. No GPU and no vLLM. CI reruns it and fails if `docs/data.js` differs.

Zipf 1.0 across 64 system prompts:

| policy | hit rate | TTFT mean ms | TTFT p95 ms | max/mean load |
|---|---|---|---|---|
| round_robin | 44.4% | 469 | 1419 | 1.00 |
| least_loaded | 44.2% | 410 | 1105 | 1.01 |
| prefix | 72.7% | 826 | 3742 | 1.20 |
| prefix_bounded | 69.7% | 282 | 1012 | 1.04 |

One hot prompt: Zipf 2.0:

| policy | hit rate | TTFT mean ms | TTFT p95 ms | max/mean load |
|---|---|---|---|---|
| round_robin | 75.4% | 220 | 917 | 1.00 |
| least_loaded | 75.2% | 181 | 768 | 1.01 |
| prefix | 81.7% | 182287 | 543660 | 2.48 |
| prefix_bounded | 80.4% | 175 | 779 | 1.04 |

### Measured on one Mac

3 llama.cpp `llama-server` processes (build 13842) on one macOS, Apple M4, Qwen2.5-0.5B-Instruct Q4_K_M, 4 slots each, host prompt cache off, 150 requests at concurrency 3, mean of 3 runs. Cached tokens come from the server's own timings.

| policy | hit rate | TTFT mean ms | TTFT p95 ms |
|---|---|---|---|
| round_robin | 44.1% | 684 | 1585 |
| least_loaded | 40.8% | 683 | 1486 |
| prefix | 68.8% | 314 | 1007 |
| prefix_bounded | 60.2% | 539 | 1560 |

```bash
python -m kvrouter.live --server /path/to/llama-server --model /path/to/model.gguf  # about 8 minutes, rewrites docs/live.js
```

Both prefix policies hit the cache more than both baselines. TTFT is noisy here: the servers share one machine that was swapping, and `prefix_bounded` mean TTFT moved by over 100 ms between invocations. `prefix_bounded` trails `prefix` on hit rate because at 3 requests in flight the cap is 1 or 2, so it spills often. Not a throughput result, and not vLLM.

### Trade-offs

- Affinity vs balance: plain `prefix` gets the best hit rate and falls over on a hot prompt (one replica takes the queue). The bound gives up a little hit rate to spill it.
- With a hot prompt, `prefix_bounded` and `least_loaded` have about the same TTFT, since every replica holds the hot prefix anyway. If your traffic looks like that, least loaded is simpler. The bound earns its keep when there are more prompts than one cache holds.
- The router guesses each cache from what it sent. Real eviction differs. vLLM publishes KV cache events that could replace the guess; not wired here.
- One router holds the index. Two routers learn separately unless you hash on the prefix or share state.
- The simulator has no continuous batching, so prefill never slows a neighbor's decode.

## Verified
- 17 tests pass (one needs Node, to check the site's planner against `gpucap/plan.py`). `helm lint` passes and `helm template` renders for both engines (the TGI render sets shard count and GPU limit to 4).
- Alert rules parse as YAML. `terraform fmt` is clean.
