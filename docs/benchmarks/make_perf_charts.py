"""Performance charts generated FROM the measured JSON (probe_*_result.json).

No hardcoded numbers — every value is read from the raw benchmark output pulled
off the pod (dev-pf2), granite-3.0-1b-a400m, torch_spyre rev 2cb9f2a.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = os.path.dirname(os.path.abspath(__file__))
PERF = os.path.join(D, "perfdata")
OUT = os.path.join(PERF, "charts")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 13.5, "axes.titleweight": "bold",
    "figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True,
})
CPU = "#c44e52"; SPYRE = "#4c72b0"; GREEN = "#55a868"

eager = json.load(open(f"{PERF}/probe_eager_result.json"))
cpu = json.load(open(f"{PERF}/probe_cpu_moe_result.json"))
comp = json.load(open(f"{PERF}/probe_compiled2d_result.json"))

res = {r["T"]: r["per_layer_ms"] for r in eager["resident_sweep"]}
cpu_ms = {r["T"]: r["per_layer_ms"] for r in cpu["sweep"]}
comp_ms = {r["T"]: r["compiled_piece_ms"] for r in comp["sweep"]}
Ts = [1, 4, 16, 64, 256]


def bars(ax, xs):
    for b in xs:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h, f"{h:.1f}", ha="center", va="bottom",
                fontsize=9, fontweight="bold")


# P1 — MoE-layer latency: resident-Spyre vs 144-core CPU (same batched-dense math)
fig, ax = plt.subplots(figsize=(7.6, 4.5))
x = range(len(Ts)); w = 0.38
s = [res[t] for t in Ts]; c = [cpu_ms[t] for t in Ts]
b1 = ax.bar([i - w/2 for i in x], c, w, label="CPU (144-core)", color=CPU)
b2 = ax.bar([i + w/2 for i in x], s, w, label="resident Spyre", color=SPYRE)
bars(ax, b1); bars(ax, b2)
for i, t in enumerate(Ts):
    ax.text(i, max(c[i], s[i]) + 3, f"{cpu_ms[t]/res[t]:.1f}x", ha="center",
            fontsize=10, fontweight="bold", color=GREEN)
ax.set_xticks(list(x)); ax.set_xticklabels([f"T={t}" for t in Ts])
ax.set_ylabel("per-MoE-layer latency (ms, lower=better)")
ax.set_title("MoE-layer compute: resident Spyre vs CPU (same batched-dense math)")
ax.legend()
fig.tight_layout(); fig.savefig(f"{OUT}/p1_moe_layer_spyre_vs_cpu.png"); plt.close(fig)

# P2 — resident vs streamed weights (the transfer bottleneck)
fig, ax = plt.subplots(figsize=(6.4, 4.5))
st = eager["streamed"]
groups = ["T=1", "T=64"]
streamed = [st["1"], st["64"]]
resident = [res[1], res[64]]
x = range(len(groups)); w = 0.38
b1 = ax.bar([i - w/2 for i in x], streamed, w, label="streamed weights", color=CPU)
b2 = ax.bar([i + w/2 for i in x], resident, w, label="resident weights", color=SPYRE)
bars(ax, b1); bars(ax, b2)
for i, (sv, rv) in enumerate(zip(streamed, resident)):
    ax.text(i, sv + 6, f"{sv/rv:.0f}x", ha="center", fontsize=11, fontweight="bold", color=GREEN)
ax.set_xticks(list(x)); ax.set_xticklabels(groups)
ax.set_ylabel("per-MoE-layer latency (ms, lower=better)")
ax.set_title("Why resident weights: the host->device transfer was the bottleneck")
ax.legend()
fig.tight_layout(); fig.savefig(f"{OUT}/p2_resident_vs_streamed.png"); plt.close(fig)

# P3 — compiled 2D piece vs eager MoE-layer (per-layer ms across tokens)
fig, ax = plt.subplots(figsize=(7.6, 4.5))
eT = [16, 64, 256]; eV = [res[t] for t in eT]
cT = [32, 64, 128, 256]; cV = [comp_ms[t] for t in cT]
ax.plot(eT, eV, "o-", color=CPU, lw=2, label="eager MoE layer")
ax.plot(cT, cV, "s-", color=SPYRE, lw=2, label="compiled 2D piece")
for t, m in zip(cT, cV):
    ax.annotate(f"{m:.1f}", (t, m), textcoords="offset points", xytext=(0, -15), fontsize=9, color=SPYRE)
for t, m in zip(eT, eV):
    ax.annotate(f"{m:.1f}", (t, m), textcoords="offset points", xytext=(0, 7), fontsize=9, color=CPU)
ax.annotate(f"~{res[64]/comp_ms[64]:.0f}x faster\n& flat vs batch", (100, 30),
            fontsize=11, fontweight="bold", color=GREEN)
ax.set_xscale("log", base=2); ax.set_xticks(cT); ax.set_xticklabels(cT)
ax.set_xlabel("tokens per step"); ax.set_ylabel("per-layer latency (ms, lower=better)")
ax.set_title("Compiled piecewise MoE kernel vs eager (torch-spyre)")
ax.legend()
fig.tight_layout(); fig.savefig(f"{OUT}/p3_compiled_vs_eager.png"); plt.close(fig)

print("wrote charts from measured JSON:")
for f in sorted(os.listdir(OUT)):
    print(" ", f)
# echo the speedups actually plotted
print("MoE-layer Spyre-vs-CPU speedups:", {t: round(cpu_ms[t]/res[t], 1) for t in Ts})
print("streamed/resident:", {k: round(float(st[k])/res[int(k)], 1) for k in st})
print("compiled vs eager @T64:", round(res[64]/comp_ms[64], 1))
