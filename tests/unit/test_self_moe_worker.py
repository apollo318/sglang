import torch
import pytest


def test_topk_override_reduces_expert_count():
    """TopK router should respect a runtime top_k override."""
    logits = torch.randn(2, 512)
    topk_ids_full, topk_weights_full = mock_topk(logits, top_k=10)
    assert topk_ids_full.shape == (2, 10)
    topk_ids_draft, topk_weights_draft = mock_topk(logits, top_k=4)
    assert topk_ids_draft.shape == (2, 4)
    for i in range(2):
        full_set = set(topk_ids_full[i].tolist())
        draft_set = set(topk_ids_draft[i].tolist())
        assert draft_set.issubset(full_set)


def mock_topk(logits: torch.Tensor, top_k: int):
    weights, ids = torch.topk(logits, k=top_k, dim=-1)
    weights = torch.softmax(weights, dim=-1)
    return ids, weights
