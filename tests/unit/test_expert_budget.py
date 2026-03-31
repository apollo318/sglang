import importlib.util
import pathlib
import sys
import torch
import pytest

# Load the module directly to avoid triggering the heavy sglang.srt.layers.moe
# __init__.py chain (which requires the full installed framework).
_MOE_DIR = pathlib.Path(__file__).parent.parent.parent / "python" / "sglang" / "srt" / "layers" / "moe"
_spec = importlib.util.spec_from_file_location("expert_budget", _MOE_DIR / "expert_budget.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
apply_expert_budget = _mod.apply_expert_budget


def test_budget_caps_unique_experts():
    topk_ids = torch.tensor([
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        [10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
        [0, 1, 20, 21, 22, 23, 24, 25, 26, 27],
        [30, 31, 32, 33, 34, 35, 36, 37, 38, 39],
        [0, 1, 2, 40, 41, 42, 43, 44, 45, 46],
        [50, 51, 52, 53, 54, 55, 56, 57, 58, 59],
    ])
    topk_weights = torch.ones_like(topk_ids, dtype=torch.float32) / 10
    capped_ids, capped_weights = apply_expert_budget(topk_ids, topk_weights, budget=20)
    unique_experts = set(capped_ids[capped_ids >= 0].tolist())
    assert len(unique_experts) <= 20


def test_budget_preserves_high_weight_experts():
    topk_ids = torch.tensor([
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        [10, 11, 0, 1, 14, 15, 16, 17, 18, 19],
    ])
    topk_weights = torch.tensor([
        [0.3, 0.2, 0.1, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.1],
        [0.1, 0.1, 0.25, 0.15, 0.05, 0.05, 0.05, 0.05, 0.1, 0.1],
    ])
    capped_ids, capped_weights = apply_expert_budget(topk_ids, topk_weights, budget=5)
    all_kept = set(capped_ids[capped_ids >= 0].tolist())
    assert 0 in all_kept
    assert 1 in all_kept


def test_budget_no_op_when_within_limit():
    topk_ids = torch.tensor([
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    ])
    topk_weights = torch.ones_like(topk_ids, dtype=torch.float32) / 10
    capped_ids, capped_weights = apply_expert_budget(topk_ids, topk_weights, budget=20)
    assert torch.equal(capped_ids, topk_ids)
