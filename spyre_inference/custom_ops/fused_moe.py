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
The realizable decomposition — the platform's "piecewise graphs + routing on
CPU" model — is:

    - Routing (topk + softmax) is the PIECE BOUNDARY: it runs on the HOST (CPU).
      topk/sort are not lowerable on Spyre and the dispatch is data-dependent.
    - The expert compute (two GEMMs + SwiGLU + combine) is ONE compiled Spyre
      graph piece, evaluated against RESIDENT weights. This mirrors the attention
      backend, which likewise wraps its kernel in torch.compile (spyre_attn.py).

This is the *batched-dense* formulation: every expert is evaluated for every
token and the router gate (0 for non-selected experts) folds the selection into
the combine — a dataflow with no data-dependent shapes, the only kind Spyre
compiles. It is numerically identical to sparse top-k (0-gated experts drop out).

The token dimension is padded to ``_TOKEN_BUCKET`` so torch.compile buckets
sequence lengths instead of recompiling every decode step (same trick as
``KV_LENGTH_ALIGNMENT`` / ``QUERY_CHUNK_SIZE`` in spyre_attn.py).

``SPYRE_MOE_COMPILE=0`` forces the eager fallback (no compiled piece) for A/B
comparison; the compiled path also degrades to eager if a piece fails to build.

References:
    - Upstream layer:  vllm/model_executor/layers/fused_moe/layer.py (FusedMoE)
    - Weight layout:   w13_weight [E, 2I, H] (gate+up fused), w2_weight [E, H, I]
    - Compiled-piece precedent: spyre_inference/v1/attention/backends/spyre_attn.py
"""

import os
from functools import lru_cache

import torch
import torch.nn.functional as F

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import FusedMoE
from vllm.utils.torch_utils import direct_register_custom_op

from .utils import convert, get_layer, register_layer

logger = init_logger(__name__)

_DT = torch.float16
# When the whole model is torch.compiled (SPYRE_COMPILE=1, enforce_eager=False),
# MoE routing (host topk / .to("cpu")) can't be traced, so the layer is invoked
# through an OPAQUE custom op that dynamo treats as a black box — the compiled
# graph flows around it while attention/linears/norms compile into fast graphs.
_WHOLE_MODEL_COMPILE = os.environ.get("SPYRE_COMPILE", "0") == "1"
# Pad the token dim to this multiple so the compiled expert piece buckets shapes
# (decode batch, prefill chunk) instead of recompiling per distinct token count.
_TOKEN_BUCKET = 32
_COMPILE = os.environ.get("SPYRE_MOE_COMPILE", "1") != "0"
# Lean mode: compute experts one at a time on the ORIGINAL resident weights
# (no flat reformulation, no weight duplication). Required for very large MoE
# (e.g. Mixtral-8x7B, ~90GB of experts) where a second flat copy will not fit on
# the ~103GB card. Eager per-expert; slower per op but the only memory-feasible
# path at that scale, and fine when experts are large enough to amortize launches.
_LEAN = os.environ.get("SPYRE_MOE_LEAN", "0") != "0"
# torch-spyre rejects a matmul weight whose per-core layout span exceeds 256MB
# ("EAR overflow"). Chunk a weight along its output dim so each chunk's data stays
# under this budget (span ~2x data due to tiling). Keeps large MoE weights (Mixtral
# w13[e] = [28672,4096]) compilable without copying to fresh 2D tensors.
_SPAN_BUDGET_BYTES = 100 * 1024 * 1024


def _chunked_linear(x, w):
    """F.linear(x, w) but split along w's output rows so each piece compiles under
    the torch-spyre per-core span limit. No-op split (nch=1) for small weights."""
    rows, cols = w.shape
    nch = max(1, -(-rows * cols * 2 // _SPAN_BUDGET_BYTES))  # ceil(bytes / budget)
    if nch == 1:
        return F.linear(x, w)
    step = -(-rows // nch)  # ceil
    return torch.cat([F.linear(x, w[i : i + step]) for i in range(0, rows, step)], dim=-1)


class _ExpertPiece(torch.nn.Module):
    """The compilable expert-compute graph piece (all ops on the Spyre device).

    PURE 2D formulation — no 3D expert-dim reshape. A view to [T, E, 2I] produces
    a ``floor(d2/I)`` stick expression that the torch-spyre inductor matmul
    lowering rejects (`_check_supported_input_sticks`: expects Mod(var,64) / bare
    var). Keeping every op a 2D matmul or 2D elementwise mul compiles cleanly:

        hg  = x @ w_gate.T          [Tp, E*I]
        hu  = x @ w_up.T            [Tp, E*I]
        act = silu(hg) * hu         [Tp, E*I]
        act = act * gates_full      [Tp, E*I]   (per-expert gate, broadcast on host)
        out = act @ w2_out.T        [Tp, H]

    Weights are passed as INPUTS (not baked params, which collide across same-shape
    compiled graphs on torch-spyre). ``gates_full`` is the router gate repeated I
    times per expert — built on the host so the only reshape stays out of the graph.
    """

    def forward(self, x, gates_full, w_gate, w_up, w2_out):
        hg = F.linear(x, w_gate)          # [Tp, E*I]
        hu = F.linear(x, w_up)            # [Tp, E*I]
        act = F.silu(hg) * hu             # [Tp, E*I]
        act = act * gates_full            # [Tp, E*I]  apply per-expert gate
        return F.linear(act, w2_out)      # [Tp, H]


@FusedMoE.register_oot(name="FusedMoE")
class SpyreFusedMoE(FusedMoE):
    """Piecewise MoE for Spyre (TP=1, act-and-mul): CPU routing + compiled expert piece.

    Inherits FusedMoE for construction and weight loading (``w13_weight`` /
    ``w2_weight`` are created + loaded by the base class, then moved on-card by
    the model runner). ``forward`` is overridden wholesale: at TP=1 there is no
    all-reduce and no shared expert, so the layer reduces to routing + experts.
    """

    def _ensure_resident_flat(self) -> None:
        """Build flat resident expert weights once, plus the compiled piece.

        Split the fused gate+up weight into two flat matmul operands (2D form,
        avoids the 3D reshape the Spyre inductor rejects):
          w_gate: [E*I, H]   so  x[T,H] @ w_gate.T -> [T, E*I]  (SwiGLU gate)
          w_up:   [E*I, H]   so  x[T,H] @ w_up.T   -> [T, E*I]  (SwiGLU up)
          w2_out: [H, E*I]   so  act[T,E*I] @ w2_out.T -> [T, H] (combine folded in)

        Reshapes run on CPU then move on-card: transpose+reshape+contiguous on the
        Spyre device is unreliable (``.contiguous()`` can miss a lowering), whereas
        an H2D copy of an already-contiguous tensor is solid.
        """
        if getattr(self, "_spyre_ready", False):
            return

        E, two_i, H = self.w13_weight.shape  # [E, 2I, H] = [gate(I); up(I)] stacked
        I = self.w2_weight.shape[2]  # w2: [E, H, I]
        dev = self.w13_weight.device
        self._E, self._I, self._H = E, I, H
        self._spyre_device = dev
        self._renorm = bool(getattr(self, "renormalize", True))

        if _LEAN:
            # Memory-lean per-expert path for very large MoE (e.g. Mixtral, ~90GB).
            # Keep the loaded stacked weights AS-IS (no flats, no fresh 2D copies —
            # both double the footprint and OOM the ~103GB card). The per-core span
            # overflow from slicing the stack is handled by chunking each expert
            # matmul (`_chunked_linear`), which operates on the slice in place.
            self._compiled = False
            self._spyre_ready = True
            logger.info(
                "SpyreFusedMoE resident (LEAN per-expert, chunked): E=%d I=%d H=%d topk=%d on %s",
                E, I, H, self.top_k, dev,
            )
            return

        # Copy to host, then FREE the resident originals before allocating the flats
        # on-card. The flats are the same total size as the originals, so keeping
        # both would double the on-card footprint — fine for granite (2.4GB) but
        # OOM for a 47B MoE (Mixtral, ~90GB). vLLM never touches these params again
        # (forward is overridden), so freeing them is safe.
        w13_cpu = self.w13_weight.data.detach().to(device="cpu", dtype=_DT)
        w2_cpu = self.w2_weight.data.detach().to(device="cpu", dtype=_DT)
        # Free the resident originals. Use ``new_empty`` so the replacement keeps the
        # exact (spyre) tensor type — a plain ``torch.empty`` trips set_data's
        # "incompatible tensor type" check. Best-effort: granite fits without it.
        try:
            self.w13_weight.data = self.w13_weight.data.new_empty(0)
            self.w2_weight.data = self.w2_weight.data.new_empty(0)
        except Exception as exc:
            logger.warning("SpyreFusedMoE: could not free original expert weights (%s)", exc)

        w_gate = w13_cpu[:, :I, :].reshape(E * I, H).contiguous()
        w_up = w13_cpu[:, I:, :].reshape(E * I, H).contiguous()
        w2_out = w2_cpu.transpose(1, 2).reshape(E * I, H).t().contiguous()
        del w13_cpu, w2_cpu

        self._w_gate = w_gate.to(device=dev)
        self._w_up = w_up.to(device=dev)
        self._w2_out = w2_out.to(device=dev)
        self._E, self._I, self._H = E, I, H
        self._spyre_device = dev
        self._renorm = bool(getattr(self, "renormalize", True))

        self._piece = _ExpertPiece()
        if _COMPILE and dev.type == "spyre":
            # Compile the expert piece — the "piecewise graph". Same mechanism the
            # attention backend uses (torch.compile -> torch-spyre inductor lowering).
            self._piece = torch.compile(self._piece)
        self._compiled = _COMPILE and dev.type == "spyre"
        self._spyre_ready = True
        logger.info(
            "SpyreFusedMoE resident: E=%d I=%d H=%d topk=%d compiled=%s on %s",
            E, I, H, self.top_k, self._compiled, dev,
        )

    def _forward_lean(self, x2d: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
        """Per-expert eager compute on the ORIGINAL resident weights (no flats).

        Memory-lean path for very large MoE: only per-expert activations are
        transient; the 90GB of experts are never duplicated. Eager (not compiled),
        but each expert GEMM is large enough to amortize the launch.
        """
        T = x2d.shape[0]
        x_dev = convert(x2d.to(_DT), device=self._spyre_device, dtype=_DT)
        g_dev = convert(gates, device=self._spyre_device, dtype=_DT)  # [T, E]
        out = torch.zeros(T, self._H, dtype=_DT, device=self._spyre_device)
        for e in range(self._E):
            h = _chunked_linear(x_dev, self.w13_weight[e])  # [T, 2I]
            a, b = h.chunk(2, dim=-1)
            ge = F.silu(a) * b  # [T, I]
            ye = _chunked_linear(ge, self.w2_weight[e])  # [T, H]
            out = out + g_dev[:, e : e + 1] * ye
        return out

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Unique key so the opaque custom op can recover this instance from a string
        # (custom ops run outside the module and receive only plain args).
        self._layer_name = register_layer(self, "spyre_fused_moe")

    def forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if _WHOLE_MODEL_COMPILE:
            # Opaque boundary — dynamo does not trace the host routing inside, so
            # the surrounding attention/linears/norms still compile into one graph.
            return torch.ops.vllm.spyre_fused_moe(hidden_states, router_logits, self._layer_name)
        return self._compute_moe(hidden_states, router_logits)

    def _compute_moe(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> torch.Tensor:
        self._ensure_resident_flat()
        E, I, H = self._E, self._I, self._H

        orig_shape = hidden_states.shape
        orig_dtype = hidden_states.dtype
        x2d = hidden_states.reshape(-1, H)
        T = x2d.shape[0]

        # ---- PIECE BOUNDARY: routing on the HOST (topk + renormalized softmax) ----
        rl = convert(router_logits, device="cpu").reshape(T, E).float()
        top_logits, top_idx = rl.topk(self.top_k, dim=-1)
        top_gates = torch.softmax(top_logits, dim=-1) if self._renorm else top_logits
        gates = torch.zeros(T, E, dtype=_DT)
        gates.scatter_(1, top_idx, top_gates.to(_DT))  # dense [T, E], 0 for unselected

        if _LEAN:
            out = self._forward_lean(x2d, gates)
            out = convert(out, device="cpu")[:T].to(orig_dtype)
            return convert(out.reshape(orig_shape), device=hidden_states.device)

        # Expand to per-(token, expert-channel) gate: [T, E] -> [T, E*I]. Done on
        # host so the only reshape stays OUT of the compiled graph.
        gates_full = gates.repeat_interleave(I, dim=1)

        # ---- pad token dim to the compile bucket (bucketed shapes, no per-step recompile) ----
        Tp = ((T + _TOKEN_BUCKET - 1) // _TOKEN_BUCKET) * _TOKEN_BUCKET if self._compiled else T
        x = x2d.to(_DT)
        if Tp != T:
            x = F.pad(x, (0, 0, 0, Tp - T))
            gates_full = F.pad(gates_full, (0, 0, 0, Tp - T))

        # ---- compiled expert piece on the Spyre device ----
        x_dev = convert(x, device=self._spyre_device, dtype=_DT)
        gf_dev = convert(gates_full, device=self._spyre_device, dtype=_DT)
        try:
            out = self._piece(x_dev, gf_dev, self._w_gate, self._w_up, self._w2_out)
        except Exception as exc:  # graceful degrade: fall back to eager, once
            if self._compiled:
                logger.warning("SpyreFusedMoE compiled piece failed (%s); falling back to eager", exc)
                self._piece = _ExpertPiece()
                self._compiled = False
                out = self._piece(x_dev, gf_dev, self._w_gate, self._w_up, self._w2_out)
            else:
                raise

        out = convert(out, device="cpu")[:T].to(orig_dtype)
        return convert(out.reshape(orig_shape), device=hidden_states.device)


def _spyre_fused_moe_op(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    """Opaque custom-op body: runs the full MoE (host routing + device experts)
    outside the torch.compile graph. dynamo never traces into this."""
    return get_layer(layer_name)._compute_moe(hidden_states, router_logits)


def _spyre_fused_moe_fake(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    # MoE preserves the hidden_states shape; only used for shape inference in tracing.
    return torch.empty_like(hidden_states)


@lru_cache(maxsize=1)
def register():
    """Register the opaque spyre_fused_moe custom op (torch.ops.vllm.spyre_fused_moe)."""
    direct_register_custom_op(
        op_name="spyre_fused_moe",
        op_func=_spyre_fused_moe_op,
        mutates_args=[],
        fake_impl=_spyre_fused_moe_fake,
    )
    logger.info("Registered custom op: SpyreFusedMoE")
