"""Fair CPU baseline for the SAME batched-dense MoE layer probe_eager.py runs on Spyre.

Identical shapes (granite-3.0-1b-a400m: H1024/I512/E32/top8/24L), identical math,
identical ×24-layer extrapolation — so per-layer ms and throughput are directly
comparable to the resident-Spyre numbers (both ignore attention/host the same way).
No torch_spyre import: stays on CPU.
"""
import os, time, json
import torch, torch.nn.functional as F

torch.manual_seed(0)
DT = torch.float16
H, I, E, TOPK, L = 1024, 512, 32, 8, 24
torch.set_num_threads(os.cpu_count() or 1)


def build_layer():
    w13 = torch.randn(E, 2 * I, H, dtype=DT) * 0.02
    w2 = torch.randn(E, H, I, dtype=DT) * 0.02
    w13_flat = w13.reshape(E * 2 * I, H).contiguous()
    w2_out = w2.transpose(1, 2).reshape(E * I, H).t().contiguous()
    return w13_flat, w2_out


def moe_cpu_batched(x, gates, w13_flat, w2_out):
    T = x.shape[0]
    h = F.linear(x, w13_flat).view(T, E, 2 * I)
    a, b = h.chunk(2, dim=-1)
    g = F.silu(a.float()) * b.float()
    g = (g * gates.unsqueeze(-1).float()).reshape(T, E * I).to(DT)
    return F.linear(g, w2_out).float()


def rand_gates(T):
    logits = torch.randn(T, E)
    tl, ti = logits.topk(TOPK, dim=1)
    tg = torch.softmax(tl, dim=1)
    return torch.zeros(T, E, dtype=DT).scatter_(1, ti, tg.to(DT))


w13_flat, w2_out = build_layer()
rows = []
for T in [1, 4, 16, 64, 256]:
    x = torch.randn(T, H, dtype=DT)
    gts = rand_gates(T)
    moe_cpu_batched(x, gts, w13_flat, w2_out)  # warm
    t0 = time.time()
    ITER = 10
    for _ in range(ITER):
        moe_cpu_batched(x, gts, w13_flat, w2_out)
    per_layer_ms = (time.time() - t0) / ITER * 1000
    model_ms = per_layer_ms * L
    tput = T * 1000.0 / model_ms
    rows.append({"T": T, "per_layer_ms": round(per_layer_ms, 3),
                 "model_ms_per_step": round(model_ms, 1), "throughput_tok_s": round(tput, 1)})
    print(f"[cpu] T={T:>3}  layer={per_layer_ms:7.3f}ms  model/step={model_ms:8.1f}ms  "
          f"throughput={tput:7.1f} tok/s", flush=True)

json.dump({"device": "cpu", "threads": torch.get_num_threads(), "model": "granite-3.0-1b-a400m",
           "sweep": rows}, open("/home/itayetlis/probe_cpu_moe_result.json", "w"), indent=2)
print("CPU_PROBE_DONE", flush=True)
