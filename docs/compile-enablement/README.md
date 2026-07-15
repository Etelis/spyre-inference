# Whole-model `torch.compile` enablement (platform + op-dispatch) — eval

This is the **spyre-inference half** of running a model under whole-model
`torch.compile` on Spyre. It pairs with the torch-spyre inductor fixes
([Etelis/torch-spyre#1](https://github.com/Etelis/torch-spyre/pull/1)) and the
opaque MoE op (#1/#2).

Every change here is **gated behind `SPYRE_COMPILE=1`**. With the variable unset,
behavior is byte-identical to `main` (the compile path is off, as today).

## What it enables

Under `SPYRE_COMPILE=1`:

- `enforce_eager` flips to `False` so the model is `torch.compile`d.
- `opaque_attention_op()` returns `True` — attention (data-dependent shapes dynamo
  can't guard) is routed through the opaque `vllm::unified_attention_with_output`
  boundary, so the linears / norms / embedding still compile while attention runs
  its own path. The op is dispatched on Spyre tensors via a `PrivateUse1` impl.
- The attention backend's warmup (`attn_metadata is None`) returns a correctly
  shaped zero tensor instead of an empty `[0, 0]` buffer the inductor can't lower.
- The warmup dummy run (degenerate 0-token attention) is skipped; the model
  compiles on the first real forward.
- `_index_put_impl_` (which torch-spyre lacks on-device and which the compiled
  graph — unlike eager — won't auto-fallback) is registered as a CPU `PrivateUse1`
  kernel. `SPYRE_COMPILE_FULLGRAPH=0` additionally allows piecewise graph breaks.

## Eval — how far whole-model compile reaches

![compile enablement](compile_enablement.png)

| Config | Last pipeline stage reached | Outcome |
|---|---|---|
| default (`SPYRE_COMPILE` unset) | — | eager, unchanged from `main` |
| `SPYRE_COMPILE=1`, no opaque ops | dynamo trace | graph-break at MoE / rotary `.to()` |
| + opaque ops (convert/rotary/attn/MoE) | inductor layout | abort in Spyre inductor (`DeviceCopy`/`MultiOutput`) |
| + [torch-spyre#1](https://github.com/Etelis/torch-spyre/pull/1) + **this PR** | **codegen** | **compiles in 75–89 s** (`LOADED+COMPILED in 88.8s`) |
| (execute) | execute | reaches torch-spyre codegen gap (`NameError: buf31`) |

The measured end-to-end run (`granite-3.0-1b-a400m-instruct`, compiles ~80 s →
`buf31`) was captured on the tested torch-spyre rev `2cb9f2a`. On current `main`
these hunks compose with upstream's now-opaque `spyre_convert` / `spyre_rotary_cpu`
(which superseded the earlier ad-hoc versions used during that run).

## Known limitations / follow-ups (WIP)

- **Full compiled execution is still blocked in torch-spyre**, not here: real
  `DeviceCopy` / `MultiOutput` **codegen** (the `buf31` gap) — see
  [Etelis/torch-spyre#1](https://github.com/Etelis/torch-spyre/pull/1).
- Upstream's `spyre_rotary_cpu` is a **multi-output** op `(q, k)`. The torch-spyre
  inductor can't yet codegen a multi-output `FallbackKernel`, so it exercises
  exactly that `MultiOutput` gap. Follow-up: either split it into two single-output
  ops or complete `MultiOutput` codegen.
- `unified_attention_with_output`'s import path has drifted across vLLM releases;
  registration probes known locations and degrades to a warning (never breaks the
  default path).

## Reproduce

```bash
SPYRE_COMPILE=1 python run_moe.py   # granite-3.0-1b, enforce_eager flips to False
# default (unset): eager, identical to main
```
