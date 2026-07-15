"""Decisive probe: EAGER resident-weight MoE on the torch_spyre PrivateUse1 device.

This is the untested wedge. All prior MoE work used torch_sendnn + torch.compile
(backend='sendnn'), which either streamed weights (slow) or baked params (garbage,
param-collision across same-shape graphs). The spyre-inference vLLM stack instead
runs EAGER on torch.device('spyre') with resident weights. This probe isolates that
path with NO torch.compile at all:

  Q1 (correctness / collision-killer): does eager F.linear on a resident spyre weight
      match CPU F.linear numerically?  (baked-compile gave garbage; eager should not)
  Q2 (beat-CPU): resident vs restaged (streamed) timing of the batched-dense MoE layer
      across token counts T -> extrapolate whole-model tok/s vs CPU baseline (20.7 tok/s).

Architecture mirrors the user's target: routing + SwiGLU glue on HOST (CPU), the two
big expert GEMMs as resident-weight eager pieces on the AIU ('piecewise + CPU routing').
"""
import os, sys, time, json, traceback
os.environ.setdefault("HOME", "/home/itayetlis")
os.environ.setdefault("RANK", "0"); os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("LOCAL_RANK", "0"); os.environ.setdefault("LOCAL_WORLD_SIZE", "1")
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
import torch, torch.nn.functional as F
torch.manual_seed(0)
sys.stdout.reconfigure(line_buffering=True)

DT = torch.float16
H, I, E, TOPK, L = 1024, 512, 32, 8, 24     # granite-3.0-1b-a400m
CPU_TOK_S = 20.74                            # measured CPU baseline to beat

print("importing torch_spyre + autoload...", flush=True)
import torch_spyre
torch_spyre._autoload()
torch.spyre.set_device(0)
DEV = "spyre"
print("device up.", flush=True)


def sync():
    # best-effort device sync so timings are real; ignore if API differs
    try:
        torch.spyre.synchronize()
    except Exception:
        pass


def q1_primitive():
    """Eager F.linear on resident weight vs CPU. The collision-killer test."""
    x = torch.randn(8, H, dtype=DT)
    w = torch.randn(E * 2 * I, H, dtype=DT)          # [32768,1024] the w13_flat shape
    y_cpu = F.linear(x, w)
    xs, ws = x.to(DEV), w.to(DEV)
    sync(); t0 = time.time()
    ys = F.linear(xs, ws)
    yb = ys.to("cpu"); sync(); dt = time.time() - t0
    rel = (yb.float() - y_cpu.float()).norm() / (y_cpu.float().norm() + 1e-9)
    print(f"[Q1] eager F.linear [8,{H}]@[{H},{E*2*I}] rel_err={rel:.3e}  time={dt*1000:.1f}ms", flush=True)
    return rel.item()


def build_layer():
    w13 = torch.randn(E, 2 * I, H, dtype=DT) * 0.02     # [E,2I,H]
    w2 = torch.randn(E, H, I, dtype=DT) * 0.02          # [E,H,I]
    w13_flat = w13.reshape(E * 2 * I, H).contiguous()                 # [E*2I, H]
    w2_out = w2.transpose(1, 2).reshape(E * I, H).t().contiguous()    # [H, E*I]
    return w13, w2, w13_flat, w2_out


def moe_cpu_ref(x, gates, w13, w2):
    """Reference dense MoE on CPU (per-expert, unambiguous)."""
    T = x.shape[0]
    out = torch.zeros(T, H, dtype=torch.float32)
    for e in range(E):
        h = F.linear(x, w13[e])                          # [T,2I]
        a, b = h.chunk(2, dim=-1)
        g = F.silu(a) * b                                # [T,I]
        yo = F.linear(g, w2[e])                          # [T,H]
        out += gates[:, e:e + 1].float() * yo.float()
    return out


def moe_eager_batched(x_host, gates_host, w13_flat_dev, w2_out_dev):
    """Batched-dense MoE: 2 resident GEMMs on device, glue+routing on host."""
    T = x_host.shape[0]
    xs = x_host.to(DEV)
    h = F.linear(xs, w13_flat_dev).to("cpu")             # [T, E*2I]  (D2H)
    h = h.view(T, E, 2 * I)
    a, b = h.chunk(2, dim=-1)
    g = F.silu(a.float()) * b.float()                    # host glue
    g = (g * gates_host.unsqueeze(-1).float()).reshape(T, E * I).to(DT)
    out = F.linear(g.to(DEV), w2_out_dev).to("cpu")      # [T,H]  (H2D+D2H)
    return out.float()


def rand_gates(T):
    logits = torch.randn(T, E)
    tl, ti = logits.topk(TOPK, dim=1)
    tg = torch.softmax(tl, dim=1)
    return torch.zeros(T, E, dtype=DT).scatter_(1, ti, tg.to(DT))


if __name__ == "__main__":
    res = {"model": "granite-3.0-1b-a400m", "cpu_tok_s": CPU_TOK_S}
    try:
        res["q1_rel_err"] = q1_primitive()

        w13, w2, w13_flat, w2_out = build_layer()
        # RESIDENT: move weights to device ONCE.
        w13_flat_dev = w13_flat.to(DEV)
        w2_out_dev = w2_out.to(DEV)

        # correctness of the eager batched path vs CPU per-expert ref
        T0 = 4
        x0 = torch.randn(T0, H, dtype=DT); g0 = rand_gates(T0)
        y_ref = moe_cpu_ref(x0, g0, w13, w2)
        y_eag = moe_eager_batched(x0, g0, w13_flat_dev, w2_out_dev)
        rel = (y_eag - y_ref).norm() / (y_ref.norm() + 1e-9)
        print(f"[Q2 correctness] batched-dense eager vs CPU ref  rel_err={rel:.3e}", flush=True)
        res["q2_layer_rel_err"] = rel.item()

        # timing sweep: resident (weights on device) — the realistic path
        rows = []
        for T in [1, 4, 16, 64, 256]:
            x = torch.randn(T, H, dtype=DT); gts = rand_gates(T)
            # warm
            moe_eager_batched(x, gts, w13_flat_dev, w2_out_dev)
            sync(); t0 = time.time(); ITER = 10
            for _ in range(ITER):
                moe_eager_batched(x, gts, w13_flat_dev, w2_out_dev)
            sync(); per_layer_ms = (time.time() - t0) / ITER * 1000
            # whole-model estimate: L MoE layers dominate; ignore attn (host, cheap-ish)
            model_ms = per_layer_ms * L
            tok_s_decode = 1000.0 / model_ms if T == 1 else None
            tput = T * 1000.0 / model_ms   # tokens/s throughput at batch T
            rows.append({"T": T, "per_layer_ms": round(per_layer_ms, 3),
                         "model_ms_per_step": round(model_ms, 1),
                         "decode_tok_s": round(tok_s_decode, 2) if tok_s_decode else None,
                         "throughput_tok_s": round(tput, 1)})
            print(f"[resident] T={T:>3}  layer={per_layer_ms:6.3f}ms  model/step={model_ms:7.1f}ms  "
                  f"throughput={tput:7.1f} tok/s" + (f"  decode={tok_s_decode:.2f} tok/s" if tok_s_decode else ""), flush=True)
        res["resident_sweep"] = rows

        # restaged (streamed) comparison at T=1 and T=64: move weights each call
        for T in [1, 64]:
            x = torch.randn(T, H, dtype=DT); gts = rand_gates(T)
            sync(); t0 = time.time(); ITER = 5
            for _ in range(ITER):
                w13d = w13_flat.to(DEV); w2d = w2_out.to(DEV)   # STREAM weights
                moe_eager_batched(x, gts, w13d, w2d)
            sync(); ms = (time.time() - t0) / ITER * 1000
            print(f"[streamed]  T={T:>3}  layer={ms:6.3f}ms  (vs resident above) -> shows transfer cost", flush=True)
            res.setdefault("streamed", {})[str(T)] = round(ms, 3)

        json.dump(res, open("/home/itayetlis/probe_eager_result.json", "w"), indent=2)
        print("RESULT_JSON:", json.dumps(res), flush=True)
        print("PROBE_DONE", flush=True)
    except Exception:
        traceback.print_exc(); print("PROBE_FAILED", flush=True)
