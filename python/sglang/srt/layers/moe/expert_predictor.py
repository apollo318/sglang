"""Cross-layer expert prediction (Fate pattern).

Predicts which experts will fire in layer L+1 using gate inputs from layer L.
Exploits residual connection similarity across adjacent layers.
Runs on CPU in parallel with GPU compute.
Reference: Fate (arxiv 2502.12224)
"""
import threading

import torch


class CrossLayerExpertPredictor:
    """Predicts expert routing for layer L+1 from gate inputs at layer L.

    The key insight from Fate is that hidden states passed through residual
    connections are similar across adjacent layers, so the routing decision
    at layer L is a useful predictor of routing at layer L+1.

    This implementation stores the *actual* expert IDs observed at each layer
    (encoded as logits) during the previous forward pass, then uses those
    stored logits as predictions for the current pass.

    Thread-safe: update() acquires a lock so that a CPU prefetch thread
    can write without racing the main inference thread.

    Args:
        num_experts: Total number of experts in the MoE layer.
        predict_top_k: Number of expert IDs to return per token.
        device: Device on which logit tensors are stored ("cpu" recommended
                so prediction runs off the critical GPU path).
    """

    def __init__(
        self,
        num_experts: int = 512,
        predict_top_k: int = 12,
        device: str = "cpu",
    ) -> None:
        self.num_experts = num_experts
        self.predict_top_k = predict_top_k
        self.device = device

        # Maps layer_idx -> (batch_size, num_experts) logit tensor.
        # Populated by update(); consumed by predict().
        self._last_gate_logits: dict[int, torch.Tensor] = {}

        self._lock = threading.Lock()

        # Accuracy tracking
        self._correct_predictions: int = 0
        self._total_predictions: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(
        self,
        gate_input: torch.Tensor,
        current_layer_idx: int,
    ) -> torch.Tensor:
        """Predict which experts layer (current_layer_idx + 1) will use.

        Uses logits stored for layer (current_layer_idx + 1) from the
        previous forward pass.  Falls back to random sampling when no
        history is available (e.g. the very first forward pass).

        Args:
            gate_input: (batch_size, hidden_dim) gate inputs at the
                        current layer.  Not used for the prediction itself
                        but kept in the signature for future learned models.
            current_layer_idx: Index of the layer currently being computed.

        Returns:
            Tensor of shape (batch_size, predict_top_k), dtype torch.long,
            containing predicted expert IDs for layer (current_layer_idx + 1).
            All values are in [0, num_experts).
        """
        batch_size = gate_input.shape[0]
        next_layer_idx = current_layer_idx + 1

        with self._lock:
            stored = self._last_gate_logits.get(next_layer_idx)

        if stored is None:
            # No history: return a random spread so callers always get
            # a valid tensor of the right shape.
            return self._random_predictions(batch_size)

        # stored shape: (stored_batch, num_experts)
        # If batch sizes differ (e.g. different decode step), broadcast or
        # re-sample as needed.
        stored_batch = stored.shape[0]
        if stored_batch == batch_size:
            logits = stored
        elif stored_batch > batch_size:
            logits = stored[:batch_size]
        else:
            # Repeat to fill batch — rare edge case (e.g. batch grew)
            repeats = (batch_size + stored_batch - 1) // stored_batch
            logits = stored.repeat(repeats, 1)[:batch_size]

        # Select top-k experts per token
        k = min(self.predict_top_k, self.num_experts)
        _, top_indices = torch.topk(logits, k=k, dim=-1, sorted=False)
        return top_indices.to(dtype=torch.long)

    def update(
        self,
        gate_input: torch.Tensor,
        actual_expert_ids: torch.Tensor,
        layer_idx: int,
    ) -> None:
        """Record actual routing decisions for later cross-layer prediction.

        Builds a one-hot-ish logit tensor from actual_expert_ids and stores
        it under layer_idx.  The next call to predict(current_layer_idx =
        layer_idx - 1) will return these experts.

        Args:
            gate_input: (batch_size, hidden_dim) — kept for API symmetry /
                        future use (e.g. training a lightweight linear
                        predictor on top).
            actual_expert_ids: (batch_size, num_selected) expert IDs that
                               were actually routed to.
            layer_idx: Index of the layer these decisions belong to.
        """
        batch_size = actual_expert_ids.shape[0]

        # Build a logit tensor: 1.0 for activated experts, 0.0 otherwise.
        logits = torch.zeros(
            batch_size,
            self.num_experts,
            dtype=torch.float32,
            device=self.device,
        )
        expert_ids_cpu = actual_expert_ids.to(device=self.device, dtype=torch.long)
        # Clamp to valid range defensively
        expert_ids_cpu = expert_ids_cpu.clamp(0, self.num_experts - 1)
        logits.scatter_(1, expert_ids_cpu, 1.0)

        with self._lock:
            self._last_gate_logits[layer_idx] = logits

    # ------------------------------------------------------------------
    # Accuracy tracking
    # ------------------------------------------------------------------

    def record_accuracy(
        self,
        predictions: torch.Tensor,
        actual_expert_ids: torch.Tensor,
    ) -> None:
        """Optional: record prediction accuracy for monitoring.

        Args:
            predictions: (batch_size, predict_top_k) predicted expert IDs.
            actual_expert_ids: (batch_size, num_selected) ground-truth IDs.
        """
        batch_size = predictions.shape[0]
        correct = 0
        for i in range(batch_size):
            pred_set = set(predictions[i].tolist())
            actual_set = set(actual_expert_ids[i].tolist())
            if actual_set & pred_set:
                correct += 1

        with self._lock:
            self._correct_predictions += correct
            self._total_predictions += batch_size

    @property
    def accuracy(self) -> float:
        """Fraction of tokens for which at least one predicted expert was correct."""
        with self._lock:
            if self._total_predictions == 0:
                return 0.0
            return self._correct_predictions / self._total_predictions

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _random_predictions(self, batch_size: int) -> torch.Tensor:
        k = min(self.predict_top_k, self.num_experts)
        # torch.randperm per row — straightforward for moderate num_experts
        rows = [
            torch.randperm(self.num_experts, device=self.device)[:k]
            for _ in range(batch_size)
        ]
        return torch.stack(rows, dim=0).to(dtype=torch.long)
