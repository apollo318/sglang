"""MoE-Spec expert budget capping for speculative verification.
Reference: MoE-Spec (arxiv 2602.16052)"""
import torch


def apply_expert_budget(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    budget: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cap unique experts across a batch of tokens to a fixed budget.

    Args:
        topk_ids: (num_tokens, top_k) expert indices per token
        topk_weights: (num_tokens, top_k) routing weights per token
        budget: maximum number of unique experts to keep

    Returns:
        capped_ids: same shape, dropped experts replaced with -1
        capped_weights: same shape, dropped experts get weight 0, renormalized
    """
    num_tokens, top_k = topk_ids.shape
    flat_ids = topk_ids.reshape(-1)
    unique_experts = torch.unique(flat_ids)

    if len(unique_experts) <= budget:
        return topk_ids.clone(), topk_weights.clone()

    # Compute aggregate contribution per expert across all tokens
    num_experts = int(flat_ids.max().item()) + 1
    expert_contribution = torch.zeros(num_experts, device=topk_ids.device, dtype=topk_weights.dtype)
    flat_weights = topk_weights.reshape(-1)
    expert_contribution.scatter_add_(0, flat_ids.long(), flat_weights)

    # Keep top-budget experts by aggregate contribution
    _, kept_expert_ids = torch.topk(expert_contribution, k=budget)
    kept_set = torch.zeros(num_experts, dtype=torch.bool, device=topk_ids.device)
    kept_set[kept_expert_ids] = True

    # Mask out dropped experts
    mask = kept_set[topk_ids.long()]
    capped_ids = topk_ids.clone()
    capped_weights = topk_weights.clone()
    capped_ids[~mask] = -1
    capped_weights[~mask] = 0.0

    # Renormalize weights per token
    weight_sums = capped_weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    capped_weights = capped_weights / weight_sums

    return capped_ids, capped_weights
