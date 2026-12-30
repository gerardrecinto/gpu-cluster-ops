"""Seeded discrete-event simulation of replicas with a bounded prefix cache. No GPU involved."""
import heapq
import random
from collections import deque
from dataclasses import dataclass

from .router import Autoscaler, BlockCache, Router, block_hashes


@dataclass(frozen=True)
class Config:
    """Assumed parameters, not measurements."""
    replicas: int = 4
    slots: int = 8              # concurrent requests per replica
    cache_blocks: int = 256     # per replica
    block_tokens: int = 128
    prefill_tps: float = 4000.0
    decode_tps: float = 40.0    # per request
    families: int = 64          # distinct shared system prompts
    zipf: float = 1.0           # popularity skew across families
    rps: float = 6.0
    requests: int = 4000
    load_factor: float = 1.25


def workload(cfg, seed):
    """[(arrival_s, family, block hashes, output tokens)]"""
    rng = random.Random(seed)
    sizes = [rng.randint(8, 24) for _ in range(cfg.families)]
    weights = [1 / (k + 1) ** cfg.zipf for k in range(cfg.families)]
    now, out = 0.0, []
    for r in range(cfg.requests):
        now += rng.expovariate(cfg.rps)
        f = rng.choices(range(cfg.families), weights)[0]
        blocks = [f"s{f}.{i}" for i in range(sizes[f])] + [f"u{r}.{i}" for i in range(rng.randint(1, 4))]
        out.append((now, f, block_hashes(blocks, 1), rng.randint(64, 256)))
    return out


def percentile(values, p):
    s = sorted(values)
    return s[min(len(s) - 1, int(p / 100 * len(s)))]


def simulate(cfg, policy, seed, trace=0):
    reqs = workload(cfg, seed)
    router = Router(cfg.replicas, policy, cfg.cache_blocks, cfg.load_factor)
    scaler = Autoscaler(cfg.slots)
    caches = [BlockCache(cfg.cache_blocks) for _ in range(cfg.replicas)]
    queues = [deque() for _ in range(cfg.replicas)]
    free = [cfg.slots] * cfg.replicas
    served = [0] * cfg.replicas
    ttft, hit, total, peak_desired, steps = [], 0, 0, 0, []
    events = [(t, 1, i, None) for i, (t, *_) in enumerate(reqs)]  # (time, kind, request, replica)
    heapq.heapify(events)

    def start(now, rep):
        nonlocal hit, total
        while free[rep] and queues[rep]:
            i = queues[rep].popleft()
            arrived, _, hashes, out = reqs[i]
            cached = caches[rep].match(hashes)
            caches[rep].add(hashes)
            prefill = (len(hashes) - cached) * cfg.block_tokens / cfg.prefill_tps
            hit, total = hit + cached, total + len(hashes)
            ttft.append(now - arrived + prefill)
            free[rep] -= 1
            heapq.heappush(events, (now + prefill + out / cfg.decode_tps, 0, i, rep))

    while events:
        now, kind, i, rep = heapq.heappop(events)
        if kind == 1:
            hashes = reqs[i][2]
            rep = router.route(hashes)
            served[rep] += 1
            if len(steps) < trace:
                steps.append({"family": reqs[i][1], "replica": rep,
                              "cached": round(caches[rep].match(hashes) / len(hashes), 2)})
            queues[rep].append(i)
        else:
            free[rep] += 1
            router.done(rep)
        peak_desired = max(peak_desired, scaler.desired(now, sum(router.inflight)))
        start(now, rep)

    result = {
        "hit_rate": hit / total,
        "ttft_mean_ms": 1000 * sum(ttft) / len(ttft),
        "ttft_p50_ms": 1000 * percentile(ttft, 50),
        "ttft_p95_ms": 1000 * percentile(ttft, 95),
        "imbalance": max(served) / (sum(served) / len(served)),
        "peak_desired_replicas": peak_desired,
    }
    if trace:
        result["trace"] = steps
    return result
