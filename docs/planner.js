// Browser port of gpucap/plan.py. tests/test_planner_js.py checks the two agree.
(function (root) {
  var GIB = Math.pow(1024, 3);
  var BYTES = { fp32: 4, fp16: 2, bf16: 2, int8: 1, int4: 0.5 };
  var GPUS_GIB = { a10g: 24, l40s: 48, "a100-80": 80, h100: 80 };
  var MODELS = {
    "llama3-8b": { params_b: 8, layers: 32, kv_heads: 8, head_dim: 128 },
    "llama3-70b": { params_b: 70, layers: 80, kv_heads: 8, head_dim: 128 }
  };
  function plan(model, dtype, context, seqs, gpu) {
    var m = MODELS[model];
    var weights = m.params_b * 1e9 * BYTES[dtype] / GIB;
    var kv = 2 * m.layers * m.kv_heads * m.head_dim * BYTES.fp16 * context * seqs / GIB;
    var usable = GPUS_GIB[gpu] * 0.9;
    var need = Math.max(1, Math.ceil((weights + kv) / usable)), n = 1;
    while (n < need) n *= 2;
    return { gpus: n, need: weights + kv, weights: weights, kv: kv, usable: usable };
  }
  var api = { plan: plan, MODELS: MODELS, BYTES: BYTES, GPUS_GIB: GPUS_GIB };
  if (typeof module !== "undefined") module.exports = api; else root.PLANNER = api;
})(this);
