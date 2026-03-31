"""Self-speculative MoE worker (IFMoE pattern).

Uses the same model with fewer active experts for drafting,
then verifies all draft tokens in one batched forward pass
with the full expert count. No separate draft model needed.

Reference: IFMoE (NeurIPS 2024 Workshop)
"""
import logging
from typing import List, Optional

import torch

logger = logging.getLogger(__name__)


class SelfMoEWorker:
    """Self-speculative MoE worker.

    Draft phase: run model with top_k=draft_top_k (e.g., 4)
    Verify phase: run model with top_k=full_top_k (e.g., 10) on all draft tokens

    Both phases use the SAME model weights and KV cache.
    """

    def __init__(
        self,
        model,
        draft_top_k: int = 4,
        full_top_k: int = 10,
        num_draft_tokens: int = 6,
    ):
        self.model = model
        self.draft_top_k = draft_top_k
        self.full_top_k = full_top_k
        self.num_draft_tokens = num_draft_tokens
        self._moe_layers = self._find_moe_layers(model)
        logger.info(
            f"SelfMoEWorker: draft_top_k={draft_top_k}, "
            f"full_top_k={full_top_k}, moe_layers={len(self._moe_layers)}"
        )

    def _find_moe_layers(self, model) -> list:
        """Find all MoE layers that have a TopK router with draft mode support."""
        moe_layers = []
        for name, module in model.named_modules():
            if hasattr(module, "topk") and hasattr(module.topk, "set_draft_mode"):
                moe_layers.append(module)
        return moe_layers

    def _set_expert_count(self, top_k: Optional[int]) -> None:
        """Switch all MoE layers between draft and full mode.

        Pass top_k=None to restore full (original) expert count.
        Pass an integer to activate draft mode with that many experts.
        """
        for layer in self._moe_layers:
            layer.topk.set_draft_mode(top_k)

    def draft(self, input_ids: torch.Tensor):
        """Generate draft tokens using reduced expert count.

        Runs self.num_draft_tokens autoregressive steps with draft_top_k
        experts active. Always restores full expert count on exit, even
        if an exception is raised.

        NOTE: self.model.forward_draft() is a placeholder. Task 4 will
        wire this into SGLang's actual TpModelWorker forward pass.
        """
        from sglang.srt.speculative.self_moe_info import SelfMoEDraftOutput

        self._set_expert_count(self.draft_top_k)
        try:
            draft_ids: List[torch.Tensor] = []
            draft_logits_list: List[torch.Tensor] = []
            current_ids = input_ids
            for _ in range(self.num_draft_tokens):
                logits = self.model.forward_draft(current_ids)
                next_token = torch.argmax(logits[:, -1, :], dim=-1)
                draft_ids.append(next_token)
                draft_logits_list.append(logits[:, -1, :])
                current_ids = next_token.unsqueeze(-1)
            return SelfMoEDraftOutput(
                draft_token_ids=torch.stack(draft_ids, dim=1),
                draft_logits=torch.stack(draft_logits_list, dim=1),
            )
        finally:
            self._set_expert_count(None)

    def verify(self, draft_output):
        """Verify draft tokens using full expert count in one batched pass.

        Runs all draft tokens through the model in a single forward pass
        (much cheaper than N separate passes) and compares greedy targets
        against the draft proposals.

        NOTE: self.model.forward_verify() is a placeholder. Task 4 will
        wire this into SGLang's actual TpModelWorker verify pass.
        """
        from sglang.srt.speculative.self_moe_info import SelfMoEVerifyOutput

        self._set_expert_count(None)
        target_logits = self.model.forward_verify(draft_output.draft_token_ids)
        target_tokens = torch.argmax(target_logits, dim=-1)
        matches = target_tokens == draft_output.draft_token_ids

        batch_size = matches.shape[0]
        num_accepted = torch.zeros(
            batch_size, dtype=torch.long, device=matches.device
        )
        for i in range(batch_size):
            for j in range(matches.shape[1]):
                if matches[i, j]:
                    num_accepted[i] += 1
                else:
                    break

        return SelfMoEVerifyOutput(
            accepted_token_ids=draft_output.draft_token_ids,
            num_accepted=num_accepted,
            target_logits=target_logits,
        )

    def step(self, input_ids: torch.Tensor):
        """One full draft-verify cycle.

        Returns a SelfMoEVerifyOutput containing accepted token ids,
        per-sequence acceptance counts, and target logits for resampling.
        """
        draft_output = self.draft(input_ids)
        return self.verify(draft_output)
