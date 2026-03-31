"""Self-speculative MoE worker (IFMoE pattern).

Uses the same model with fewer active experts for drafting,
then verifies all draft tokens in one batched forward pass
with the full expert count. No separate draft model needed.

Follows the NGRAMWorker pattern: non-overlap (v1), receives
ScheduleBatch in forward_batch_generation, delegates to the
target TpModelWorker for actual model forward calls.

Reference: IFMoE (NeurIPS 2024 Workshop)
"""

import logging
from typing import Optional

import numpy as np
import torch
from sgl_kernel.speculative import reconstruct_indices_from_tree_mask

from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.ngram_info import NgramVerifyInput
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_utils import generate_token_bitmask

logger = logging.getLogger(__name__)


class SelfMoEWorker:
    """Self-speculative MoE worker.

    Draft phase: run model with reduced top-k experts (e.g. top-4 instead of top-8).
    Verify phase: run model with full top-k in a single batched forward pass.

    Both phases use the SAME model weights and KV cache via the target worker.
    The worker follows the NGRAMWorker non-overlap (v1) interface pattern.
    """

    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        tp_rank: int,
        dp_rank: Optional[int],
        moe_ep_rank: int,
        attn_cp_rank: int,
        moe_dp_rank: int,
        nccl_port: int,
        target_worker: TpModelWorker,
    ):
        self.server_args = server_args
        self.target_worker = target_worker
        self._model_runner = target_worker.model_runner
        self.tp_rank = tp_rank
        self.page_size = server_args.page_size
        self.device = f"cuda:{gpu_id}" if gpu_id >= 0 else "cuda"

        # Self-MoE specific parameters
        self.draft_top_k: int = server_args.self_moe_draft_top_k
        self.draft_token_num: int = server_args.self_moe_num_draft_tokens

        # Find MoE layers with draft mode support on the target model
        self._moe_layers = self._find_moe_layers()

        self.max_batch_size = target_worker.max_running_requests

        # Pre-allocate tensors for tree-based verify (reuse NgramVerifyInput infra)
        self._init_preallocated_tensors()

        logger.info(
            f"SelfMoEWorker initialized: draft_top_k={self.draft_top_k}, "
            f"draft_tokens={self.draft_token_num}, "
            f"moe_layers={len(self._moe_layers)}"
        )

    @property
    def model_runner(self):
        """Expose model_runner for scheduler compatibility (e.g. disaggregation)."""
        return self._model_runner

    @property
    def model_config(self):
        """Expose model_config for scheduler compatibility."""
        return self._model_runner.model_config

    def _find_moe_layers(self) -> list:
        """Find all MoE layers that have a TopK router with draft mode support."""
        moe_layers = []
        for name, module in self.target_worker.model_runner.model.named_modules():
            if hasattr(module, "topk") and hasattr(module.topk, "set_draft_mode"):
                moe_layers.append(module)
        if not moe_layers:
            logger.warning(
                "SelfMoEWorker: no MoE layers with set_draft_mode found. "
                "Draft mode will be a no-op (same as full model)."
            )
        return moe_layers

    def _set_draft_mode(self, top_k: Optional[int]) -> None:
        """Switch all MoE layers between draft and full mode.

        Pass an integer to activate draft mode with reduced experts.
        Pass None to restore original (full) expert count.
        """
        for layer in self._moe_layers:
            layer.topk.set_draft_mode(top_k)

    def _init_preallocated_tensors(self):
        """Pre-allocate tensors for verify input construction.

        Mirrors NGRAMWorker._init_preallocated_tensors but builds a
        linear chain tree mask (each draft token depends only on the
        previous one) instead of an n-gram tree.
        """
        max_total_drafts = self.max_batch_size * self.draft_token_num
        max_total_mask_size = (
            self.max_batch_size * self.draft_token_num * self.draft_token_num
        )

        self.draft_tokens = torch.empty(
            (max_total_drafts,), dtype=torch.int64, device=self.device
        )
        self.retrieve_indexes = torch.empty(
            (self.max_batch_size, self.draft_token_num),
            dtype=torch.int64,
            device=self.device,
        )
        self.retrive_next_token = torch.empty(
            (self.max_batch_size, self.draft_token_num),
            dtype=torch.int64,
            device=self.device,
        )
        self.retrive_next_sibling = torch.empty(
            (self.max_batch_size, self.draft_token_num),
            dtype=torch.int64,
            device=self.device,
        )
        self.positions = torch.empty(
            (max_total_drafts,), dtype=torch.int64, device=self.device
        )
        self.tree_mask = torch.empty(
            (max_total_mask_size,), dtype=torch.bool, device=self.device
        )

        # Batch-indexed views (avoid re-slicing each step)
        self.draft_tokens_batch = []
        self.tree_mask_batch = []
        self.retrieve_indexes_batch = []
        self.retrive_next_token_batch = []
        self.retrive_next_sibling_batch = []
        self.positions_batch = []

        for bs in range(0, self.max_batch_size + 1):
            self.retrieve_indexes_batch.append(self.retrieve_indexes[:bs, :])
            self.retrive_next_token_batch.append(self.retrive_next_token[:bs, :])
            self.retrive_next_sibling_batch.append(self.retrive_next_sibling[:bs, :])
            self.positions_batch.append(self.positions[: bs * self.draft_token_num])
            self.draft_tokens_batch.append(
                self.draft_tokens[: bs * self.draft_token_num]
            )
            self.tree_mask_batch.append(
                self.tree_mask[: bs * self.draft_token_num * self.draft_token_num]
            )

    def clear_cache_pool(self):
        """Clear any cached state. Called by the scheduler on cache resets."""
        # SelfMoEWorker has no persistent corpus/cache like NGRAM.
        # Ensure MoE layers are in full mode.
        self._set_draft_mode(None)

    def _build_linear_chain_mask(self, bs: int) -> np.ndarray:
        """Build a linear-chain tree mask for self-speculative verify.

        For a linear chain of N draft tokens, position i can attend to
        positions 0..i (lower-triangular). This is the simplest tree
        structure -- no branching.

        Returns:
            np.ndarray of shape (bs * draft_token_num * draft_token_num,)
            with dtype bool, matching the NgramVerifyInput tree_mask layout.
        """
        n = self.draft_token_num
        # Lower-triangular mask: position i attends to 0..i
        single_mask = np.tril(np.ones((n, n), dtype=bool))
        # Tile for all sequences in batch
        mask = np.tile(single_mask.flatten(), bs)
        return mask

    def _prepare_draft_tokens_autoregressive(
        self, batch: ScheduleBatch
    ) -> np.ndarray:
        """Generate draft tokens autoregressively using reduced expert count.

        Runs `self.draft_token_num` decode steps through the target model
        with MoE layers switched to draft mode (fewer active experts).

        Returns:
            np.ndarray of shape (bs * draft_token_num,) with draft token ids.
        """
        bs = batch.batch_size()
        self._set_draft_mode(self.draft_top_k)

        try:
            all_draft_tokens = []

            for step in range(self.draft_token_num):
                # Get a model worker batch for the current decode state
                model_worker_batch = batch.get_model_worker_batch()

                # Run one decode step through the target model (with draft MoE config)
                batch_result = self.target_worker.forward_batch_generation(
                    model_worker_batch
                )

                next_token_ids = batch_result.next_token_ids
                all_draft_tokens.append(next_token_ids.cpu().numpy())

                # Advance sequence state for next draft step:
                # - Append the drafted token to each request's output_ids
                # - Increment seq_lens
                next_ids_list = next_token_ids.tolist()
                for i, req in enumerate(batch.reqs):
                    req.output_ids.append(next_ids_list[i])

                batch.seq_lens.add_(1)
                if batch.seq_lens_cpu is not None:
                    batch.seq_lens_cpu.add_(1)

            # Now roll back the tentative tokens from output_ids.
            # The verify phase will re-add accepted ones properly.
            for req in batch.reqs:
                for _ in range(self.draft_token_num):
                    req.output_ids.pop()

            batch.seq_lens.sub_(self.draft_token_num)
            if batch.seq_lens_cpu is not None:
                batch.seq_lens_cpu.sub_(self.draft_token_num)

            # Shape: (bs * draft_token_num,) in row-major order
            # Layout: [seq0_tok0, seq0_tok1, ..., seq1_tok0, seq1_tok1, ...]
            draft_array = np.stack(all_draft_tokens, axis=1).flatten()
            return draft_array

        finally:
            # Always restore full expert count
            self._set_draft_mode(None)

    def _prepare_for_speculative_decoding(self, batch: ScheduleBatch):
        """Prepare draft tokens and verify input, mirroring NGRAMWorker's pattern.

        For extend (prefill) batches, skip speculative decoding entirely.
        For decode batches, generate draft tokens and construct a NgramVerifyInput
        with a linear-chain tree mask.
        """
        if batch.forward_mode.is_extend():
            return

        bs = batch.batch_size()

        # Get pre-allocated tensor views for this batch size
        retrive_index = self.retrieve_indexes_batch[bs]
        retrive_next_token = self.retrive_next_token_batch[bs]
        retrive_next_sibling = self.retrive_next_sibling_batch[bs]
        positions = self.positions_batch[bs]
        tree_mask = self.tree_mask_batch[bs]
        draft_tokens = self.draft_tokens_batch[bs]

        # Generate draft tokens autoregressively with reduced experts
        req_drafts = self._prepare_draft_tokens_autoregressive(batch)

        # Build linear-chain tree mask
        mask = self._build_linear_chain_mask(bs)

        # Copy into pre-allocated tensors
        tree_mask.copy_(torch.from_numpy(mask), non_blocking=True)
        draft_tokens.copy_(torch.from_numpy(req_drafts), non_blocking=True)

        # Build tree indices from the mask (reuse NGRAM's kernel)
        reconstruct_indices_from_tree_mask(
            tree_mask,
            batch.seq_lens,
            positions,  # mutable
            retrive_index,  # mutable
            retrive_next_token,  # mutable
            retrive_next_sibling,  # mutable
            bs,
            self.draft_token_num,
        )

        # Build full attention mask (same approach as NGRAMWorker)
        full_tree_mask_list = []
        mask_reshaped = mask.reshape(bs, self.draft_token_num, self.draft_token_num)
        for i, req in enumerate(batch.reqs):
            seq_len = len(req.origin_input_ids) + len(req.output_ids)
            req_mask = torch.ones(
                (self.draft_token_num, seq_len - 1), device="cuda"
            )
            req_mask = torch.cat(
                (req_mask, torch.from_numpy(mask_reshaped[i]).cuda()), dim=1
            ).to(torch.bool)
            full_tree_mask_list.append(req_mask.flatten())
        full_tree_mask = torch.cat(full_tree_mask_list, dim=0)

        # Set batch state for verify pass
        batch.spec_algorithm = SpeculativeAlgorithm.NGRAM  # Reuse NGRAM verify path
        batch.forward_mode = ForwardMode.TARGET_VERIFY
        batch.spec_info = NgramVerifyInput(
            draft_tokens,
            full_tree_mask,
            positions,
            retrive_index,
            retrive_next_token,
            retrive_next_sibling,
            self.draft_token_num,
        )
        batch.spec_info.prepare_for_verify(batch, self.page_size)

    def forward_batch_generation(
        self, batch: ScheduleBatch
    ) -> GenerationBatchResult:
        """Run one full draft-verify cycle or a normal forward pass.

        For decode batches:
            1. Draft: generate tokens autoregressively with reduced experts.
            2. Verify: run all draft tokens through the full model in one pass.
            3. Accept/reject using NgramVerifyInput.verify().

        For extend (prefill) batches:
            Delegate directly to the target worker (no speculation).
        """
        self._prepare_for_speculative_decoding(batch)
        model_worker_batch = batch.get_model_worker_batch()
        spec_info = model_worker_batch.spec_info
        num_accepted_tokens = 0
        accept_lens = None

        if model_worker_batch.forward_mode.is_target_verify():
            # --- Verify phase: full expert count ---
            # MoE layers are already in full mode (restored after drafting)

            if batch.has_grammar:
                retrieve_next_token_cpu = spec_info.retrive_next_token.cpu()
                retrieve_next_sibling_cpu = spec_info.retrive_next_sibling.cpu()
                draft_tokens_cpu = spec_info.draft_token.view(
                    spec_info.retrive_next_token.shape
                ).cpu()

            batch_result = self.target_worker.forward_batch_generation(
                model_worker_batch, is_verify=True
            )
            logits_output, can_run_cuda_graph = (
                batch_result.logits_output,
                batch_result.can_run_cuda_graph,
            )

            verify_input: NgramVerifyInput = model_worker_batch.spec_info
            vocab_mask = None
            if batch.has_grammar:
                vocab_mask = generate_token_bitmask(
                    batch.reqs,
                    verify_input,
                    retrieve_next_token_cpu,
                    retrieve_next_sibling_cpu,
                    draft_tokens_cpu,
                    batch.sampling_info.vocab_size,
                )
                if vocab_mask is not None:
                    assert verify_input.grammar is not None
                    vocab_mask = vocab_mask.to(verify_input.retrive_next_token.device)
                    batch.sampling_info.vocab_mask = None

            logits_output, next_token_ids, num_accepted_tokens = verify_input.verify(
                batch, logits_output, self.page_size, vocab_mask
            )
            accept_lens = verify_input.accept_length
            batch.forward_mode = ForwardMode.DECODE

        else:
            # --- Non-decode (extend/prefill) pass: no speculation ---
            batch_result = self.target_worker.forward_batch_generation(
                model_worker_batch
            )
            logits_output, next_token_ids, can_run_cuda_graph = (
                batch_result.logits_output,
                batch_result.next_token_ids,
                batch_result.can_run_cuda_graph,
            )

        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=next_token_ids,
            num_accepted_tokens=num_accepted_tokens,
            can_run_cuda_graph=can_run_cuda_graph,
            accept_lens=accept_lens,
        )
