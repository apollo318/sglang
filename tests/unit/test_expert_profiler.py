import torch
import numpy as np
import tempfile
import json
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../benchmark/moe_optimization'))
from profile_expert_activations import ExpertActivationProfiler

def test_profiler_records_activations():
    profiler = ExpertActivationProfiler(num_layers=2, num_experts=16)
    topk_ids = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]])
    profiler.record(layer_idx=0, topk_ids=topk_ids)
    assert profiler.total_tokens == 2
    assert profiler.activation_counts[0, 0] == 1
    assert profiler.activation_counts[0, 4] == 1
    assert profiler.activation_counts[1, 0] == 0  # layer 1 not recorded

def test_profiler_identifies_super_experts():
    profiler = ExpertActivationProfiler(num_layers=1, num_experts=16)
    # Expert 0 fires on every token, others fire once
    for i in range(100):
        topk_ids = torch.tensor([[0, i % 15 + 1]])
        profiler.record(0, topk_ids)
    supers = profiler.get_super_experts(percentile=90.0)
    super_ids = [eid for eid, _ in supers[0]]
    assert 0 in super_ids  # Expert 0 should be super (100 activations)

def test_profiler_saves_to_disk():
    profiler = ExpertActivationProfiler(num_layers=1, num_experts=8)
    profiler.record(0, torch.tensor([[0, 1, 2, 3]]))
    with tempfile.TemporaryDirectory() as tmpdir:
        profiler.save(tmpdir)
        assert os.path.exists(os.path.join(tmpdir, "activation_counts.npy"))
        assert os.path.exists(os.path.join(tmpdir, "super_experts.json"))
        with open(os.path.join(tmpdir, "super_experts.json")) as f:
            data = json.load(f)
        assert data["total_tokens"] == 1
