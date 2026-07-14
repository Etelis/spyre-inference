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
