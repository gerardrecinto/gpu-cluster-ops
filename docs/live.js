// measured by python -m kvrouter.live, not reproducible to the digit
window.LIVE = {
 "machine": "macOS, Apple M4",
 "model": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
 "server": "version: 1.2.0-dev (build 13842, commit 627e27c65)",
 "replicas": 3,
 "slots": 4,
 "requests": 150,
 "concurrency": 3,
 "runs": 3,
 "results": {
  "round_robin": {
   "hit_rate": 0.441,
   "ttft_mean_ms": 684.333,
   "ttft_p95_ms": 1585.3,
   "mean_prompt_tokens": 694.0
  },
  "least_loaded": {
   "hit_rate": 0.408,
   "ttft_mean_ms": 682.9,
   "ttft_p95_ms": 1485.567,
   "mean_prompt_tokens": 694.0
  },
  "prefix": {
   "hit_rate": 0.688,
   "ttft_mean_ms": 314.367,
   "ttft_p95_ms": 1007.267,
   "mean_prompt_tokens": 694.0
  },
  "prefix_bounded": {
   "hit_rate": 0.602,
   "ttft_mean_ms": 539.033,
   "ttft_p95_ms": 1559.833,
   "mean_prompt_tokens": 694.0
  }
 }
};
