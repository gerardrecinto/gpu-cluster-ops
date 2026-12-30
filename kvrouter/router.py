"""Pick a replica for a request. Prefix-aware routing with bounded load, plus two baselines."""
import hashlib
import math
from collections import OrderedDict


def block_hashes(seq, block):
    """Chain hash of every full block, so a hash stands for the whole prefix up to that point."""
    out, prev = [], b""
    for end in range(block, len(seq) + 1, block):
        prev = hashlib.blake2b(prev + repr(seq[end - block:end]).encode(), digest_size=8).digest()
        out.append(prev)
    return out


class BlockCache:
    """LRU set of block hashes. Stands in for one replica's KV cache."""

    def __init__(self, capacity):
        self.capacity, self.blocks = capacity, OrderedDict()

    def match(self, hashes):
        """Leading blocks already cached."""
        n = 0
        for h in hashes:
            if h not in self.blocks:
                break
            n += 1
        return n

    def add(self, hashes):
        for h in reversed(hashes):  # leaf first, so tails are evicted before shared heads
            self.blocks[h] = None
            self.blocks.move_to_end(h)
        while len(self.blocks) > self.capacity:
            self.blocks.popitem(last=False)


class Router:
    """policy: round_robin, least_loaded, prefix (no load limit), prefix_bounded."""

    POLICIES = ("round_robin", "least_loaded", "prefix", "prefix_bounded")

    def __init__(self, replicas, policy="prefix_bounded", cache_blocks=256, load_factor=1.25):
        if policy not in self.POLICIES:
            raise ValueError(f"unknown policy {policy}")
        if replicas < 1 or load_factor < 1:
            raise ValueError("need replicas >= 1 and load_factor >= 1")
        self.policy, self.load_factor = policy, load_factor
        self.inflight = [0] * replicas
        self.view = [BlockCache(cache_blocks) for _ in range(replicas)]  # the router's guess, not ground truth
        self._next = 0

    def _rotation(self):
        n, start = len(self.inflight), self._next
        self._next = (start + 1) % n
        return [(start + i) % n for i in range(n)]

    def route(self, hashes):
        order = self._rotation()  # min/max keep the first of equals, so ties rotate
        if self.policy == "round_robin":
            pick = order[0]
        elif self.policy == "least_loaded":
            pick = min(order, key=self.inflight.__getitem__)
        else:
            if self.policy == "prefix_bounded":
                cap = math.ceil(self.load_factor * (sum(self.inflight) + 1) / len(order))
                order = [i for i in order if self.inflight[i] < cap]
            pick = max(order, key=lambda i: (self.view[i].match(hashes), -self.inflight[i]))
        self.inflight[pick] += 1
        self.view[pick].add(hashes)
        return pick

    def done(self, replica):
        self.inflight[replica] -= 1


class Autoscaler:
    """Desired replica count from in-flight plus queued requests. Scales up at once, down after a hold."""

    def __init__(self, slots, target=0.7, lo=1, hi=16, hold_s=60.0):
        self.per_replica, self.lo, self.hi, self.hold_s = slots * target, lo, hi, hold_s
        self.history = []  # (time, raw desired)

    def desired(self, now, inflight):
        raw = max(self.lo, min(self.hi, math.ceil(inflight / self.per_replica)))
        self.history = [(t, d) for t, d in self.history if now - t <= self.hold_s] + [(now, raw)]
        return max(d for _, d in self.history)
