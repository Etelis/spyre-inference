# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Spyre-specific Mixture-of-Experts layer (out-of-tree FusedMoE replacement).

Spyre cannot compile the composed MoE dataflow (topk / gather / data-dependent
expert sizes are not lowerable), so a monolithic on-device MoE is impossible.
The realizable decomposition — matching the platform's "piecewise graphs +
routing on CPU" model — is:

    - Routing (topk + softmax) runs on the HOST (CPU). topk/sort are not
      available on Spyre and the dispatch is data-dependent anyway.
    - The two expert GEMMs run EAGERLY on the Spyre device against RESIDENT
      weights (moved on-card once by the model runner's ``model.to("spyre")``).

Correctness note: this is the *batched-dense* formulation. Every expert is
evaluated for every token; the router gate (0 for non-selected experts) folds
the selection into the combine. This trades ~top_k/num_experts extra FLOPs for
a dataflow with no data-dependent shapes — the only formulation Spyre accepts.
It is numerically identical to sparse top-k (non-selected experts contribute 0).

The single decisive advantage over every prior Spyre MoE attempt: weights are
resident, so there is NO per-step host<->device weight transfer (the bottleneck
that made streaming ~34x slower). Two resident GEMMs per layer beat the CPU
baseline in the throughput / batched regime.

References:
    - Upstream layer:  vllm/model_executor/layers/fused_moe/layer.py (FusedMoE)
    - Weight layout:   w13_weight [E, 2I, H] (gate+up fused), w2_weight [E, H, I]
"""

import torch
import torch.nn.functional as F

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import FusedMoE

from .utils import convert

logger = init_logger(__name__)

_DT = torch.float16


@FusedMoE.register_oot(name="FusedMoE")
class SpyreFusedMoE(FusedMoE):
    """Eager, resident, batched-dense MoE for Spyre (TP=1, act-and-mul only).

    Inherits FusedMoE unchanged for construction and weight loading
    (``w13_weight`` / ``w2_weight`` are created and loaded by the base class,
    then moved on-card by the model runner). ``forward`` is overridden wholesale:
    at TP=1 there is no all-reduce and no shared expert, so the layer reduces to
    routing + expert compute.
    """

    def _ensure_resident_flat(self) -> None:
        """Build flat expert weights once, resident on the Spyre device.

        w13_flat: [E*2I, H]   so  x[T,H] @ w13_flat.T -> [T, E*2I]
        w2_out:   [H, E*I]    so  g[T,E*I] @ w2_out.T -> [T, H]  (combine folded in)

        Reshapes are done on CPU then moved on-card: transpose+reshape+contiguous
        on the Spyre device is unreliable (``.contiguous()`` can miss a lowering),
        whereas a plain H2D copy of an already-contiguous tensor is solid.
        """
        if getattr(self, "_spyre_ready", False):
            return

        w13 = self.w13_weight.data  # [E, 2I, H]
        w2 = self.w2_weight.data  # [E, H, I]
        E, two_i, H = w13.shape
        I = w2.shape[2]
        dev = w13.device

        w13_cpu = w13.detach().to(device="cpu", dtype=_DT)
        w2_cpu = w2.detach().to(device="cpu", dtype=_DT)

        w13_flat = w13_cpu.reshape(E * two_i, H).contiguous()
        # w2 is [E, H, I]; want [H, E*I] laid out expert-major so the flattened,
        # gate-weighted g [T, E*I] contracts against the matching expert block.
        w2_out = w2_cpu.transpose(1, 2).reshape(E * I, H).t().contiguous()

        self._w13_flat = w13_flat.to(device=dev)
        self._w2_out = w2_out.to(device=dev)
        self._E, self._I, self._H, self._two_i = E, I, H, two_i
        self._spyre_device = dev
        self._renorm = bool(getattr(self, "renormalize", True))
        self._spyre_ready = True
        logger.info(
            "SpyreFusedMoE resident: E=%d I=%d H=%d topk=%d on %s",
            E,
            I,
            H,
            self.top_k,
            dev,
        )

    def forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self._ensure_resident_flat()
        E, I, H, two_i = self._E, self._I, self._H, self._two_i

        orig_shape = hidden_states.shape
        orig_dtype = hidden_states.dtype
        x2d = hidden_states.reshape(-1, H)
        T = x2d.shape[0]

        # ---- routing on HOST (topk indices + renormalized softmax gates) ----
        rl = convert(router_logits, device="cpu").reshape(T, E).float()
        top_logits, top_idx = rl.topk(self.top_k, dim=-1)
        if self._renorm:
            top_gates = torch.softmax(top_logits, dim=-1)
        else:
            top_gates = top_logits
        gates = torch.zeros(T, E, dtype=torch.float32)
        gates.scatter_(1, top_idx, top_gates)  # dense [T, E], 0 for unselected

        # ---- expert GEMMs: two resident matmuls on Spyre, glue on host ----
        x = convert(x2d, device=self._spyre_device, dtype=_DT)
        h = F.linear(x, self._w13_flat)  # [T, E*2I] on device
        h = convert(h, device="cpu").reshape(T, E, two_i)

        a, b = h.chunk(2, dim=-1)  # SwiGLU: gate, up
        g = F.silu(a.float()) * b.float()  # [T, E, I]
        g = (g * gates.unsqueeze(-1)).reshape(T, E * I).to(_DT)  # fold combine

        g_dev = convert(g, device=self._spyre_device)
        out = F.linear(g_dev, self._w2_out)  # [T, H] on device
        out = convert(out, device="cpu").to(orig_dtype)

        return convert(out.reshape(orig_shape), device=hidden_states.device)
