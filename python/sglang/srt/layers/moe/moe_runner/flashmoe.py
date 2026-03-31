"""FlashMoE runner core — single-kernel fused dispatch-compute-combine.

Wraps FlashMoE's persistent kernel for use in SGLang's modular MoE pipeline.
Replaces the standard 3-4 kernel MoE path (dispatch, GEMM1, activation+GEMM2,
combine) with a single fused persistent kernel.

Architecture notes:
- FlashMoE uses NVSHMEM for device-initiated RDMA (real multi-GPU dispatch
  without a host-side collective).
- Expert GEMMs are handled by cuBLASDx for Blackwell-optimised tensor-core
  scheduling.
- The entire dispatch-compute-combine pipeline runs inside one CUDA kernel,
  eliminating 2-3 kernel-launch overheads and their associated global-memory
  round-trips.

Reference:
  FlashMoE: arxiv 2506.04667
  Repository: github.com/osayamenja/FlashMoE

Usage:
  Pass ``--moe-runner-backend flashmoe`` to sglang.launch_server.
  Requires a FlashMoE build that exposes a ``flashmoe`` Python package.

TODO: fill in the exact Python API call inside FlashMoERunnerCore.run() after
running ``benchmark/moe_optimization/flashmoe_blackwell_test.sh`` on a GPU with
FlashMoE installed.  The call site is clearly marked with TODO below.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import torch

from sglang.srt.layers.moe.moe_runner.base import (
    MoeQuantInfo,
    MoeRunnerConfig,
    MoeRunnerCore,
    RunnerInput,
    RunnerOutput,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend

logger = logging.getLogger(__name__)

try:
    import flashmoe  # type: ignore[import]

    FLASHMOE_AVAILABLE = True
    logger.debug("FlashMoE library found — flashmoe runner backend available")
except ImportError:
    flashmoe = None  # type: ignore[assignment]
    FLASHMOE_AVAILABLE = False
    logger.debug("FlashMoE not installed — flashmoe runner backend unavailable")


# ---------------------------------------------------------------------------
# Input / output dataclasses
# ---------------------------------------------------------------------------


@dataclass
class FlashMoERunnerInput(RunnerInput):
    """Inputs consumed by the FlashMoE persistent kernel.

    FlashMoE fuses dispatch + compute + combine, so it needs the same tensors
    that a standard SGLang runner receives from the token dispatcher.

    Fields mirror TritonRunnerInput for consistency; the sorted/aligned
    tensors (sorted_token_ids, expert_ids, num_tokens_post_padded) are
    carried along for a potential fallback but may not be consumed by the
    FlashMoE kernel itself — verify once the GPU API is confirmed.
    """

    hidden_states: torch.Tensor
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor

    # These are produced by the standard pre-permute step.  FlashMoE may
    # derive equivalent data internally; retained here so the pre-permute
    # registration below can re-use existing infrastructure.
    sorted_token_ids: Optional[torch.Tensor] = None
    expert_ids: Optional[torch.Tensor] = None
    num_tokens_post_padded: Optional[torch.Tensor] = None

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.FLASHMOE


@dataclass
class FlashMoERunnerOutput(RunnerOutput):
    """Output produced by the FlashMoE persistent kernel."""

    hidden_states: torch.Tensor

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.FLASHMOE


# ---------------------------------------------------------------------------
# Runner core
# ---------------------------------------------------------------------------


class FlashMoERunnerCore(MoeRunnerCore):
    """SGLang MoeRunnerCore that delegates to the FlashMoE persistent kernel.

    Raises RuntimeError at construction time when the ``flashmoe`` package is
    not installed so the error surfaces early (at model load) rather than at
    the first inference request.
    """

    def __init__(self, config: MoeRunnerConfig):
        if not FLASHMOE_AVAILABLE:
            raise RuntimeError(
                "FlashMoE is not installed.  Build and install the library from "
                "https://github.com/osayamenja/FlashMoE, then retry with "
                "--moe-runner-backend flashmoe."
            )
        super().__init__(config)

    def run(
        self,
        runner_input: FlashMoERunnerInput,
        quant_info: MoeQuantInfo,
        running_state: dict,
    ) -> FlashMoERunnerOutput:
        """Execute the FlashMoE fused dispatch-compute-combine kernel.

        The FlashMoE Python binding API has not yet been confirmed on hardware.
        The call site below is a placeholder that maps SGLang's runner
        interface onto what the FlashMoE library is expected to expose based
        on the paper and repository README.

        TODO: replace the stub below with the real flashmoe API call after
        running ``benchmark/moe_optimization/flashmoe_blackwell_test.sh`` on a
        Blackwell GPU.  Expected signature (subject to change):

            out = flashmoe.moe_forward(
                hidden_states=...,   # [num_tokens, hidden_size]
                w1=...,              # gate+up weights  [num_experts, 2*intermediate, hidden]
                w2=...,              # down-projection  [num_experts, hidden, intermediate]
                topk_ids=...,        # [num_tokens, top_k]
                topk_weights=...,    # [num_tokens, top_k]
            )
        """
        # Unpack inputs
        hidden_states = runner_input.hidden_states
        topk_weights = runner_input.topk_weights
        topk_ids = runner_input.topk_ids

        # Retrieve expert weight tensors from quant_info.
        # TritonMoeQuantInfo names them w13_weight / w2_weight; other quant
        # info objects may differ.  Access them via attribute lookup so this
        # works with any MoeQuantInfo subclass that carries the weights.
        w1: torch.Tensor = getattr(quant_info, "w13_weight", None)
        w2: torch.Tensor = getattr(quant_info, "w2_weight", None)

        if w1 is None or w2 is None:
            raise AttributeError(
                "FlashMoERunnerCore expects quant_info to expose "
                "w13_weight and w2_weight attributes."
            )

        # TODO: replace stub with confirmed FlashMoE API.
        # The line below will raise NotImplementedError until the API is filled
        # in, making it obvious that this path needs completing rather than
        # silently producing wrong results.
        raise NotImplementedError(
            "FlashMoE runner API placeholder — fill in the flashmoe.moe_forward() "
            "call after running flashmoe_blackwell_test.sh and confirming the "
            "Python binding signature.  See the docstring of this method for the "
            "expected interface."
        )

        # --- Placeholder call (unreachable until TODO above is resolved) ----
        # out_hidden_states = flashmoe.moe_forward(
        #     hidden_states=hidden_states,
        #     w1=w1,
        #     w2=w2,
        #     topk_ids=topk_ids,
        #     topk_weights=topk_weights,
        # )
        # return FlashMoERunnerOutput(hidden_states=out_hidden_states)

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.FLASHMOE
