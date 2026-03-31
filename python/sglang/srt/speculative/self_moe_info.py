"""Data classes for self-speculative MoE decoding (IFMoE pattern)."""
from dataclasses import dataclass
import torch


@dataclass
class SelfMoEDraftInput:
    """Input for a draft step using reduced expert count."""
    input_ids: torch.Tensor          # (batch_size,) — last accepted token per sequence
    draft_top_k: int                 # reduced expert count (e.g., 4 vs normal 10)
    num_draft_tokens: int            # how many tokens to draft


@dataclass
class SelfMoEDraftOutput:
    """Output from drafting — proposed token ids and their logits."""
    draft_token_ids: torch.Tensor    # (batch_size, num_draft_tokens)
    draft_logits: torch.Tensor       # (batch_size, num_draft_tokens, vocab_size)


@dataclass
class SelfMoEVerifyInput:
    """Input for verification step using full expert count."""
    draft_token_ids: torch.Tensor    # (batch_size, num_draft_tokens)
    full_top_k: int                  # full expert count (e.g., 10)


@dataclass
class SelfMoEVerifyOutput:
    """Output from verification — accepted tokens and target logits."""
    accepted_token_ids: torch.Tensor  # (batch_size, max_accepted) — padded
    num_accepted: torch.Tensor        # (batch_size,) — count per sequence
    target_logits: torch.Tensor       # for resampling on rejection
