"""Profile expert activation frequencies across MoE layers.

Hooks into SGLang's MoE layers to record which experts fire
on each token. Outputs activation counts and identifies
Super Experts (top 5% by activation frequency).

Usage:
    python profile_expert_activations.py \
        --model-path trohrbaugh/Qwen3.5-397B-A17B-heretic \
        --prompts-file prompts.jsonl \
        --output-dir ./expert_profiles/ \
        --tp 3
"""
import argparse
import json
import os
from collections import defaultdict

import torch
import numpy as np


class ExpertActivationProfiler:
    """Records expert activation patterns across forward passes."""

    def __init__(self, num_layers: int, num_experts: int):
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.activation_counts = np.zeros((num_layers, num_experts), dtype=np.int64)
        self.total_tokens = 0

    def record(self, layer_idx: int, topk_ids: torch.Tensor) -> None:
        """Record expert activations for one layer.
        Args:
            layer_idx: which MoE layer (0-indexed)
            topk_ids: (num_tokens, top_k) expert indices
        """
        ids = topk_ids.cpu().numpy()
        num_tokens = ids.shape[0]
        self.total_tokens += num_tokens
        for token_idx in range(num_tokens):
            experts = ids[token_idx]
            for expert_id in experts:
                if expert_id >= 0:
                    self.activation_counts[layer_idx, expert_id] += 1

    def get_super_experts(self, percentile: float = 95.0) -> dict:
        """Identify Super Experts in the top percentile of activations."""
        super_experts = {}
        for layer_idx in range(self.num_layers):
            counts = self.activation_counts[layer_idx]
            nonzero = counts[counts > 0]
            if len(nonzero) == 0:
                super_experts[layer_idx] = []
                continue
            threshold = np.percentile(nonzero, percentile)
            supers = [
                (int(eid), int(counts[eid]))
                for eid in range(self.num_experts)
                if counts[eid] >= threshold
            ]
            supers.sort(key=lambda x: x[1], reverse=True)
            super_experts[layer_idx] = supers
        return super_experts

    def save(self, output_dir: str) -> None:
        os.makedirs(output_dir, exist_ok=True)
        np.save(os.path.join(output_dir, "activation_counts.npy"), self.activation_counts)
        super_experts = self.get_super_experts()
        with open(os.path.join(output_dir, "super_experts.json"), "w") as f:
            json.dump({
                "total_tokens": self.total_tokens,
                "num_layers": self.num_layers,
                "num_experts": self.num_experts,
                "super_experts": {str(k): v for k, v in super_experts.items()},
            }, f, indent=2)
        total_activations = self.activation_counts.sum()
        super_count = sum(len(v) for v in super_experts.values())
        print(f"Profiled {self.total_tokens} tokens across {self.num_layers} layers")
        print(f"Total expert activations: {total_activations:,}")
        print(f"Super Experts (top 5%): {super_count} across all layers")
        print(f"Saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Profile MoE expert activation frequencies")
    parser.add_argument("--model-path", type=str, required=True, help="Path or HF repo of the model")
    parser.add_argument("--prompts-file", type=str, required=True, help="JSONL file with prompts (one per line)")
    parser.add_argument("--output-dir", type=str, default="./expert_profiles/", help="Directory to save results")
    parser.add_argument("--tp", type=int, default=1, help="Tensor parallelism degree")
    args = parser.parse_args()

    print(f"Model: {args.model_path}")
    print(f"Prompts: {args.prompts_file}")
    print(f"Output: {args.output_dir}")
    print(f"TP degree: {args.tp}")
    print("Note: Hook into SGLang MoE layers and call profiler.record() per layer per forward pass.")
