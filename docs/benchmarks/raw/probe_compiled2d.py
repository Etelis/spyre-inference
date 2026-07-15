"""Compiled expert piece, PURE 2D formulation (no 3D reshape → avoid the stick-layout wall).

  hg = x @ w_gate.T     [Tp, E*I]     (w_gate = gate rows of w13, flattened)
  hu = x @ w_up.T       [Tp, E*I]
  act = silu(hg) * hu   [Tp, E*I]     (2D elementwise)
  act = act * gates_full[Tp, E*I]     (per-expert gate, broadcast built on HOST)
  out = act @ w2_out.T  [Tp, H]

Everything inside the compiled graph is 2D matmul + 2D elementwise. The gate
broadcast (the only reshape) is done on host and passed in as an input.
"""
import os, sys, time, traceback
os.environ.setdefault("HOME", "/home/itayetlis")
os.environ.setdefault("RANK", "0"); os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("LOCAL_RANK", "0"); os.environ.setdefault("LOCAL_WORLD_SIZE", "1")
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
import torch, torch.nn.functional as F
torch.manual_seed(0)
sys.stdout.reconfigure(line_buffering=True)
import torch_spyre
torch_spyre._autoload()
torch.spyre.set_device(0)
DEV = "spyre"; DT = torch.float16
H, I, E, TOPK = 1024, 512, 32, 8


class ExpertPiece2D(torch.nn.Module):
    def forward(self, x, gates_full, w_gate, w_up, w2_out):
        hg = F.linear(x, w_gate)          # [Tp, E*I]
        hu = F.linear(x, w_up)            # [Tp, E*I]
        act = F.silu(hg) * hu             # [Tp, E*I]
        act = act * gates_full            # [Tp, E*I]  gate applied
        return F.linear(act, w2_out)      # [Tp, H]


def cpu_ref(x, gates, w13, w2):
    T = x.shape[0]; out = torch.zeros(T, H, dtype=torch.float32)
    for e in range(E):
        h = F.linear(x, w13[e]); a, b = h.chunk(2, dim=-1)
        g = F.silu(a) * b
        out += gates[:, e:e+1].float() * F.linear(g, w2[e]).float()
    return out


def rand_gates(T):
    lg = torch.randn(T, E); tl, ti = lg.topk(TOPK, 1); tg = torch.softmax(tl, 1)
    return torch.zeros(T, E, dtype=DT).scatter_(1, ti, tg.to(DT))


if __name__ == "__main__":
    try:
        w13 = torch.randn(E, 2*I, H, dtype=DT) * 0.02
        w2 = torch.randn(E, H, I, dtype=DT) * 0.02
        w_gate = w13[:, :I, :].reshape(E*I, H).contiguous().to(DEV)
        w_up = w13[:, I:, :].reshape(E*I, H).contiguous().to(DEV)
        w2_out = w2.transpose(1, 2).reshape(E*I, H).t().contiguous().to(DEV)

        cpiece = torch.compile(ExpertPiece2D())

        T = 32
        x = torch.randn(T, H, dtype=DT); gts = rand_gates(T)
        gates_full = gts.repeat_interleave(I, dim=1)  # [T, E*I] on host
        ref = cpu_ref(x, gts, w13, w2)
        print("compiling 2D piece...", flush=True)
        t0 = time.time()
        out = cpiece(x.to(DEV), gates_full.to(DEV), w_gate, w_up, w2_out).to("cpu").float()
        print(f"  first (compile+run) {time.time()-t0:.1f}s", flush=True)
        rel = (out - ref).norm() / (ref.norm() + 1e-9)
        print(f"[COMPILED-2D correctness] rel_err={rel:.3e}  {'OK' if rel < 0.05 else 'BAD'}", flush=True)

        for T in [32, 64, 128, 256]:
            x = torch.randn(T, H, dtype=DT).to(DEV)
            gf = rand_gates(T).repeat_interleave(I, dim=1).to(DEV)
            cpiece(x, gf, w_gate, w_up, w2_out)
            try: torch.spyre.synchronize()
            except Exception: pass
            t0 = time.time(); ITER = 10
            for _ in range(ITER):
                cpiece(x, gf, w_gate, w_up, w2_out)
            try: torch.spyre.synchronize()
            except Exception: pass
            cms = (time.time()-t0)/ITER*1000
            print(f"[T={T:>3}] compiled 2D piece = {cms:6.2f}ms  | 24-layer MoE/step est = {cms*24:.0f}ms", flush=True)
        print("PROBE_2D_DONE", flush=True)
    except Exception:
        traceback.print_exc(); print("PROBE_2D_FAILED", flush=True)
