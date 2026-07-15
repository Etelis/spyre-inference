# Spyre MoE benchmarks

Model: `ibm-granite/granite-3.0-1b-a400m-instruct` (32 experts, top-8, 24 layers,
H=1024, I=512). All Spyre numbers measured through the `spyre-inference` vLLM
plugin on a single Spyre AIU; CPU baseline is HF `transformers` on the same host
(144 cores). Validated against a per-expert CPU reference (fp16-clean, rel-err ~1e-2).

## Eager resident MoE vs CPU (end-to-end)

![Spyre eager MoE vs CPU](01_eager_vs_cpu_throughput.png)

The eager MoE is **correct** and runs the model end-to-end on the AIU — previously
impossible, since `topk`/`sort` are not available on Spyre. On this *small* (400M
active) model a 144-core CPU is still ahead end-to-end: the per-step cost is
dominated by the eager stack (attention + per-op dispatch + host↔device transfers),
not the MoE. The MoE kernel itself is competitive (see below and PR #2).

## Why resident weights: 34× less per-layer latency

![Resident vs streamed weights](02_resident_vs_streamed.png)

The decisive design choice. Every prior Spyre MoE attempt streamed expert weights
host→device per step, which dominated the matmul. Keeping the experts **resident**
on-card (moved once by `model.to("spyre")`) removes that transfer entirely — 34×
less per-MoE-layer latency at batch 1 (192 ms → 5.7 ms).

## Compiled piecewise MoE expert graph (PR: compiled optimization)

The expert compute is wrapped as a compiled Spyre graph piece (`torch.compile`,
torch-spyre inductor), with the topk routing on CPU as the piece boundary. The
key was a **pure-2D formulation** (separate gate/up flat matmuls, gate broadcast
built on host): a `[T, E, 2I]` reshape produces a stick-layout the inductor
rejects, whereas 2D matmul + 2D elementwise compiles cleanly.

![Compiled vs eager MoE kernel](03_compiled_vs_eager_kernel.png)

The compiled MoE kernel is **~6× faster than eager and nearly flat across batch**
(≈3 ms/layer). But at the *end-to-end* level it's ~unchanged — because on this
model the MoE is only ~12% of per-step time; the rest is the (still-eager)
attention + linears + transfers:

![e2e compiled vs eager](04_e2e_compiled_vs_eager.png)

**Takeaway:** the MoE kernel is not the e2e bottleneck. Beating CPU end-to-end
needs the whole model compiled (removing the eager per-op overhead). This PR also
wraps the MoE as an opaque custom op (`torch.ops.vllm.spyre_fused_moe`,
`SPYRE_COMPILE=1`) so it composes with the platform's whole-model `torch.compile`
path — the same opaque-boundary approach the platform uses for `spyre_convert` and
`spyre_rotary_cpu` — keeping the un-lowerable routing out of the traced graph.
