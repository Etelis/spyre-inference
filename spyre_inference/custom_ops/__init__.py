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

"""This module contains all custom ops for spyre"""

import os
from functools import lru_cache

from . import logits_processor  # noqa: F401
from . import parallel_lm_head
from . import rms_norm
from . import rotary_embedding
from . import linear
from . import silu_and_mul
from . import utils
from . import vocab_parallel_embedding  # noqa: F401
from vllm.logger import init_logger

logger = init_logger(__name__)


@lru_cache(maxsize=1)
def register_all():
    logger.info("Registering custom ops for spyre_inference")
    rotary_embedding.register()
    utils.register()
    if os.environ.get("SPYRE_COMPILE") == "1":
        # Whole-model torch.compile path only: register op-dispatch fallbacks the
        # compiled (non-eager) graph needs. Inert unless SPYRE_COMPILE=1.
        _register_whole_model_compile_ops()


_spyre_compile_ops_lib = None


def _register_whole_model_compile_ops() -> None:
    """PrivateUse1 kernels the whole-model compiled graph needs on Spyre tensors.

    Eager execution falls these ops back to CPU automatically; the compiled graph
    does not, so they must be registered explicitly. Guarded by SPYRE_COMPILE=1
    and fully try/excepted so it can never affect the default (eager) path.
    """
    global _spyre_compile_ops_lib
    if _spyre_compile_ops_lib is not None:
        return
    import torch

    # (1) Route aten ops torch-spyre lacks on-device (that leak into the compiled
    #     graph) to CPU.
    def _index_put_impl_(self, indices, values, accumulate=False, unsafe=False):
        dev = self.device
        cpu_self = self.to("cpu")
        cpu_idx = [None if i is None else i.to("cpu") for i in indices]
        torch.ops.aten._index_put_impl_(
            cpu_self, cpu_idx, values.to("cpu"), accumulate, unsafe
        )
        self.copy_(cpu_self.to(dev))
        return self

    lib = torch.library.Library("aten", "IMPL")
    lib.impl("_index_put_impl_", _index_put_impl_, "PrivateUse1")
    _spyre_compile_ops_lib = lib

    # (2) Dispatch vLLM's opaque attention op on spyre tensors. opaque_attention_op()
    #     returns True under SPYRE_COMPILE, so the compiled graph flows around
    #     attention via this boundary. Import path has drifted across vLLM versions,
    #     so probe a couple of known locations.
    ual = None
    for _modpath in ("vllm.attention.layer", "vllm.model_executor.layers.attention.attention"):
        try:
            _mod = __import__(_modpath, fromlist=["unified_attention_with_output"])
            ual = _mod.unified_attention_with_output
            break
        except Exception:
            continue
    if ual is None:
        logger.warning(
            "spyre attention-op registration skipped: unified_attention_with_output not found"
        )
        return
    try:
        torch.library.impl("vllm::unified_attention_with_output", "PrivateUse1", ual)
    except Exception as exc:
        logger.warning("spyre attention-op registration skipped: %s", exc)
