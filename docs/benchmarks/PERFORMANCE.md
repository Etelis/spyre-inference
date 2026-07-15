# Performance eval — Spyre MoE (granite-3.0-1b-a400m)

Every number here is **freshly measured** on the OpenShift dev pod `dev-pf2`
(1× Spyre AIU + 144-core CPU), `torch_spyre` rev `2cb9f2a`, and is read directly
from the raw JSON in [`raw/`](raw/). Regenerate the charts with
`python make_perf_charts.py` (reads the JSON — no hardcoded numbers). Reproduce the
measurements with [`raw/probe_eager.py`](raw/probe_eager.py) (Spyre),
[`raw/probe_cpu_moe.py`](raw/probe_cpu_moe.py) (CPU), and
[`raw/probe_compiled2d.py`](raw/probe_compiled2d.py) (compiled kernel).

## Scope & honesty note (read first)

These measure the **MoE layer** — the two batched-dense expert GEMMs + SwiGLU +
host routing, which is what this work changes. Any "model/step" or tok/s derived
from a per-layer number is a **×24-layer extrapolation of the MoE compute only; it
ignores attention, norms, router, lm_head, and host↔device transfers.** It is an
upper bound on the MoE contribution, **not** whole-model end-to-end throughput.

Real eager **end-to-end** throughput is lower and is dominated by the non-MoE eager
stack, so eager Spyre does **not** beat an optimized CPU serving path end-to-end.
Beating CPU **end-to-end** requires the whole-model compiled path
(spyre-inference PR#3 + [torch-spyre#1](https://github.com/Etelis/torch-spyre/pull/1)),
which is still WIP (blocked on torch-spyre `DeviceCopy`/`MultiOutput` codegen — the
`buf31` gap). **What is measured and defensible here is the MoE compute**, below.

## 1. MoE-layer compute — resident Spyre vs 144-core CPU (identical math)

Same batched-dense MoE layer, measured on each device — per-layer latency (lower is better):

| tokens/step | CPU (144-core) | resident Spyre | Spyre speedup |
|---|---|---|---|
| 1   | 19.83 ms  | 5.21 ms  | **3.8×** |
| 4   | 82.36 ms  | 4.43 ms  | **18.6×** |
| 16  | 76.93 ms  | 7.47 ms  | **10.3×** |
| 64  | 91.57 ms  | 19.36 ms | **4.7×** |
| 256 | 100.26 ms | 58.02 ms | **1.7×** |

Resident Spyre wins the MoE compute at every batch size.

![MoE layer: Spyre vs CPU](charts/p1_moe_layer_spyre_vs_cpu.png)

## 2. Resident vs streamed weights — the transfer was the whole bottleneck

Every prior Spyre MoE attempt streamed expert weights host→device per step. Making
them resident removes that transfer:

| tokens/step | streamed | resident | speedup |
|---|---|---|---|
| 1  | 196.46 ms | 5.21 ms  | **37.7×** |
| 64 | 225.12 ms | 19.36 ms | **11.6×** |

![resident vs streamed](charts/p2_resident_vs_streamed.png)

## 3. Compiled piecewise kernel vs eager (torch-spyre)

The compiled 2D expert piece (correctness rel_err **8.0e-3**) is faster than the
eager MoE layer and ~flat across batch — per-layer latency (lower is better):

| tokens/step | eager MoE layer | compiled 2D piece |
|---|---|---|
| 32  | —        | 3.08 ms |
| 64  | 19.36 ms | 3.16 ms  →  **6.1× faster** |
| 128 | —        | 3.25 ms |
| 256 | 58.02 ms | 3.93 ms  →  **14.8× faster** |

![compiled vs eager](charts/p3_compiled_vs_eager.png)

## Correctness (fp16-clean, vs CPU reference)

| check | rel_err |
|---|---|
| eager `F.linear` on resident weight vs CPU | 3.5e-3 |
| full batched-dense MoE layer vs per-expert CPU ref | 9.2e-3 |
| compiled 2D piece vs CPU ref | 8.0e-3 |

## Environment

- Pod `dev-pf2` (OpenShift), 1× Spyre AIU, 144-core CPU, `torch_spyre` rev `2cb9f2a`
- Model shape: granite-3.0-1b-a400m (H=1024, I=512, E=32, top-8, 24 layers), fp16
- 10 timed iters/point after 1 warm iter; device `synchronize()` around each timed block
