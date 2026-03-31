"""Benchmark FlashMoE on Blackwell GPUs.

Compares FlashMoE's fused kernel against SGLang's standard MoE dispatch.
Run on a B200/B300 instance after flashmoe_blackwell_test.sh succeeds.

Usage:
    python bench_flashmoe_blackwell.py --num-experts 512 --top-k 10 --hidden-dim 4096
"""
import argparse
import time
import torch


def bench_standard_moe(hidden_states, w1, w2, topk_ids, topk_weights,
                       num_iters=100, warmup=10):
    """Benchmark standard (unfused) MoE dispatch."""
    batch_size, hidden_dim = hidden_states.shape
    top_k = topk_ids.shape[1]

    # Warmup
    for _ in range(warmup):
        # Simple permute -> GEMM -> unpermute simulation
        expanded = hidden_states.unsqueeze(1).expand(-1, top_k, -1).reshape(-1, hidden_dim)
        # Gate up projection (simulated)
        gate_up = torch.mm(expanded, w1.t())
        # SiLU + down projection (simulated)
        intermediate_size = gate_up.shape[1] // 2
        gate = torch.nn.functional.silu(gate_up[:, :intermediate_size])
        up = gate_up[:, intermediate_size:]
        activated = gate * up
        output = torch.mm(activated, w2.t())

    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(num_iters):
        expanded = hidden_states.unsqueeze(1).expand(-1, top_k, -1).reshape(-1, hidden_dim)
        gate_up = torch.mm(expanded, w1.t())
        intermediate_size = gate_up.shape[1] // 2
        gate = torch.nn.functional.silu(gate_up[:, :intermediate_size])
        up = gate_up[:, intermediate_size:]
        activated = gate * up
        output = torch.mm(activated, w2.t())
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return elapsed / num_iters * 1000  # ms per iteration


def bench_flashmoe(hidden_states, w1, w2, topk_ids, topk_weights,
                   num_iters=100, warmup=10):
    """Benchmark FlashMoE fused kernel."""
    try:
        import flashmoe
        # Adapt based on actual FlashMoE API discovered in test script
        print("FlashMoE benchmark: API discovery needed")
        print("Run flashmoe_blackwell_test.sh first to discover the API")
        return None
    except ImportError:
        print("FlashMoE not installed")
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-experts", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--hidden-dim", type=int, default=4096)
    parser.add_argument("--intermediate-dim", type=int, default=11008)
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Number of tokens (1 for single-user decode)")
    parser.add_argument("--num-iters", type=int, default=100)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Compute capability: {torch.cuda.get_device_capability(0)}")

    # Create test tensors
    hidden_states = torch.randn(args.batch_size, args.hidden_dim, device=device)
    # Simplified weight matrices (one expert's worth)
    w1 = torch.randn(args.intermediate_dim * 2, args.hidden_dim, device=device) * 0.01
    w2 = torch.randn(args.hidden_dim, args.intermediate_dim, device=device) * 0.01
    topk_ids = torch.randint(0, args.num_experts, (args.batch_size, args.top_k), device=device)
    topk_weights = torch.softmax(torch.randn(args.batch_size, args.top_k, device=device), dim=-1)

    print(f"\nConfig: batch={args.batch_size}, experts={args.num_experts}, "
          f"top_k={args.top_k}, hidden={args.hidden_dim}")

    # Standard MoE
    std_time = bench_standard_moe(hidden_states, w1, w2, topk_ids, topk_weights,
                                   args.num_iters)
    print(f"Standard MoE: {std_time:.3f} ms/iter")

    # FlashMoE
    flash_time = bench_flashmoe(hidden_states, w1, w2, topk_ids, topk_weights,
                                 args.num_iters)
    if flash_time is not None:
        print(f"FlashMoE:     {flash_time:.3f} ms/iter")
        print(f"Speedup:      {std_time / flash_time:.2f}x")


if __name__ == "__main__":
    main()
