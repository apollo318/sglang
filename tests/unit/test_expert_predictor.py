import importlib.util
import pathlib
import sys

import torch
import pytest

# Load the module directly to avoid triggering the heavy sglang.srt.layers.moe
# __init__.py chain (which requires the full installed framework).
_MOE_DIR = (
    pathlib.Path(__file__).parent.parent.parent
    / "python"
    / "sglang"
    / "srt"
    / "layers"
    / "moe"
)
_spec = importlib.util.spec_from_file_location(
    "expert_predictor", _MOE_DIR / "expert_predictor.py"
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
CrossLayerExpertPredictor = _mod.CrossLayerExpertPredictor


def test_predictor_returns_top_k_predictions():
    predictor = CrossLayerExpertPredictor(num_experts=512, predict_top_k=12)
    gate_input = torch.randn(2, 4096)
    predictions = predictor.predict(gate_input=gate_input, current_layer_idx=5)
    assert predictions.shape == (2, 12)
    assert predictions.dtype == torch.long
    assert (predictions >= 0).all()
    assert (predictions < 512).all()


def test_predictor_updates_from_actuals():
    predictor = CrossLayerExpertPredictor(num_experts=512, predict_top_k=12)
    gate_input = torch.randn(1, 4096)
    actual_experts = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]])
    predictor.update(gate_input=gate_input, actual_expert_ids=actual_experts, layer_idx=5)
    predictions = predictor.predict(gate_input, current_layer_idx=4)
    # After update for layer 5, predicting from layer 4 should use stored logits for layer 5
    assert predictions.shape == (1, 12)


def test_predictor_uses_stored_logits():
    predictor = CrossLayerExpertPredictor(num_experts=16, predict_top_k=4)
    actual = torch.tensor([[0, 1, 2, 3]])
    predictor.update(gate_input=torch.randn(1, 64), actual_expert_ids=actual, layer_idx=5)
    # Predict for layer 4 -> should predict layer 5 experts
    preds = predictor.predict(gate_input=torch.randn(1, 64), current_layer_idx=4)
    pred_set = set(preds[0].tolist())
    actual_set = set(actual[0].tolist())
    # The stored logits should cause the predictor to return the actual experts
    assert actual_set.issubset(pred_set)


# ---------------------------------------------------------------------------
# Additional tests for robustness
# ---------------------------------------------------------------------------

def test_random_fallback_shape_and_range():
    """predict() with no history must still return a valid tensor."""
    predictor = CrossLayerExpertPredictor(num_experts=64, predict_top_k=8)
    gate_input = torch.randn(4, 128)
    preds = predictor.predict(gate_input=gate_input, current_layer_idx=0)
    assert preds.shape == (4, 8)
    assert preds.dtype == torch.long
    assert (preds >= 0).all()
    assert (preds < 64).all()


def test_update_then_predict_multiple_layers():
    """Storing data for two different layers should be independent."""
    predictor = CrossLayerExpertPredictor(num_experts=32, predict_top_k=4)

    experts_layer3 = torch.tensor([[0, 1, 2, 3]])
    experts_layer7 = torch.tensor([[28, 29, 30, 31]])

    predictor.update(torch.randn(1, 64), experts_layer3, layer_idx=3)
    predictor.update(torch.randn(1, 64), experts_layer7, layer_idx=7)

    preds_for_3 = predictor.predict(torch.randn(1, 64), current_layer_idx=2)
    preds_for_7 = predictor.predict(torch.randn(1, 64), current_layer_idx=6)

    assert set(experts_layer3[0].tolist()).issubset(set(preds_for_3[0].tolist()))
    assert set(experts_layer7[0].tolist()).issubset(set(preds_for_7[0].tolist()))


def test_accuracy_tracking():
    predictor = CrossLayerExpertPredictor(num_experts=16, predict_top_k=4)
    assert predictor.accuracy == 0.0

    # Perfect hit: predictions contain all actuals
    preds = torch.tensor([[0, 1, 2, 3]])
    actuals = torch.tensor([[0, 1]])
    predictor.record_accuracy(preds, actuals)
    assert predictor.accuracy == 1.0


def test_batch_size_mismatch_larger_stored():
    """predict() handles a stored batch larger than the current batch."""
    predictor = CrossLayerExpertPredictor(num_experts=16, predict_top_k=4)
    # Store with batch=4
    predictor.update(
        gate_input=torch.randn(4, 64),
        actual_expert_ids=torch.zeros(4, 4, dtype=torch.long),
        layer_idx=2,
    )
    # Predict with batch=2
    preds = predictor.predict(torch.randn(2, 64), current_layer_idx=1)
    assert preds.shape == (2, 4)


def test_batch_size_mismatch_smaller_stored():
    """predict() handles a stored batch smaller than the current batch."""
    predictor = CrossLayerExpertPredictor(num_experts=16, predict_top_k=4)
    # Store with batch=1
    predictor.update(
        gate_input=torch.randn(1, 64),
        actual_expert_ids=torch.tensor([[0, 1, 2, 3]]),
        layer_idx=2,
    )
    # Predict with batch=3
    preds = predictor.predict(torch.randn(3, 64), current_layer_idx=1)
    assert preds.shape == (3, 4)
