import importlib.util
import pathlib
import torch
import pytest

# Load the module directly to avoid triggering the heavy sglang.srt.layers.moe
# __init__.py chain (which requires the full installed framework).
_MOE_DIR = pathlib.Path(__file__).parent.parent.parent / "python" / "sglang" / "srt" / "layers" / "moe"
_spec = importlib.util.spec_from_file_location("expert_cache", _MOE_DIR / "expert_cache.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
LeastStaleExpertCache = _mod.LeastStaleExpertCache


def test_cache_hit():
    cache = LeastStaleExpertCache(capacity=5, expert_size_bytes=1024, device="cpu")
    weight = torch.randn(32, 32)
    cache.put(expert_id=42, layer_idx=0, weight=weight)
    hit, cached_weight = cache.get(expert_id=42, layer_idx=0)
    assert hit is True
    assert torch.equal(cached_weight, weight)


def test_cache_miss():
    cache = LeastStaleExpertCache(capacity=5, expert_size_bytes=1024, device="cpu")
    hit, _ = cache.get(expert_id=99, layer_idx=0)
    assert hit is False


def test_least_stale_eviction():
    cache = LeastStaleExpertCache(capacity=3, expert_size_bytes=1024, device="cpu")
    for i in range(3):
        cache.put(expert_id=i, layer_idx=0, weight=torch.randn(4, 4))
    for _ in range(10):
        cache.get(expert_id=0, layer_idx=0)
    cache.get(expert_id=1, layer_idx=0)
    cache.put(expert_id=99, layer_idx=0, weight=torch.randn(4, 4))
    hit_0, _ = cache.get(expert_id=0, layer_idx=0)
    hit_99, _ = cache.get(expert_id=99, layer_idx=0)
    hit_2, _ = cache.get(expert_id=2, layer_idx=0)
    assert hit_0 is True
    assert hit_99 is True
    assert hit_2 is False


def test_pinned_experts_never_evicted():
    cache = LeastStaleExpertCache(capacity=3, expert_size_bytes=1024, device="cpu")
    cache.pin(expert_id=0, layer_idx=0, weight=torch.randn(4, 4))
    cache.put(expert_id=1, layer_idx=0, weight=torch.randn(4, 4))
    cache.put(expert_id=2, layer_idx=0, weight=torch.randn(4, 4))
    cache.put(expert_id=3, layer_idx=0, weight=torch.randn(4, 4))
    hit_0, _ = cache.get(expert_id=0, layer_idx=0)
    assert hit_0 is True
