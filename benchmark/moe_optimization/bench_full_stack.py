"""End-to-end benchmark for all MoE optimization techniques.

Generates server launch commands for testing each technique:
1. Baseline (no optimizations)
2. Self-speculative decode only
3. Self-spec + expert budget capping
4. Self-spec + budget + expert cache + prediction
5. All of above + FlashMoE kernel (if available)

Usage:
    python bench_full_stack.py \
        --model-path trohrbaugh/Qwen3.5-397B-A17B-heretic \
        --tp 3 \
        --num-prompts 20

For each config, the script prints:
  1. The server launch command
  2. The benchmark command to run against it
  3. Expected results format
"""
import argparse
import json
import sys

CONFIGS = [
    {
        "name": "1_baseline",
        "description": "No optimizations — vanilla SGLang serving",
        "flags": [],
    },
    {
        "name": "2_self_spec_top4",
        "description": "Self-speculative MoE: draft with top-4, verify with top-10",
        "flags": [
            "--speculative-algorithm", "SELF_MOE",
            "--self-moe-draft-top-k", "4",
            "--self-moe-num-draft-tokens", "6",
        ],
    },
    {
        "name": "3_self_spec_top4_budget20",
        "description": "Self-spec + expert budget capping at 20 experts/layer",
        "flags": [
            "--speculative-algorithm", "SELF_MOE",
            "--self-moe-draft-top-k", "4",
            "--self-moe-num-draft-tokens", "6",
            "--expert-budget-cap", "20",
        ],
    },
    {
        "name": "4_self_spec_budget_cache_predict",
        "description": "Self-spec + budget + 5% VRAM expert cache + cross-layer prediction",
        "flags": [
            "--speculative-algorithm", "SELF_MOE",
            "--self-moe-draft-top-k", "4",
            "--self-moe-num-draft-tokens", "6",
            "--expert-budget-cap", "20",
            "--expert-cache-budget-pct", "5.0",
            "--enable-expert-prediction",
        ],
    },
    {
        "name": "5_full_stack_flashmoe",
        "description": "All optimizations + FlashMoE fused kernel",
        "flags": [
            "--speculative-algorithm", "SELF_MOE",
            "--self-moe-draft-top-k", "4",
            "--self-moe-num-draft-tokens", "6",
            "--expert-budget-cap", "20",
            "--expert-cache-budget-pct", "5.0",
            "--enable-expert-prediction",
            "--moe-runner-backend", "flashmoe",
        ],
    },
]

# Parameter sweep configs for tuning
SWEEP_CONFIGS = [
    # Draft top-k sweep
    {"name": "sweep_topk2", "flags": ["--speculative-algorithm", "SELF_MOE", "--self-moe-draft-top-k", "2", "--self-moe-num-draft-tokens", "6"]},
    {"name": "sweep_topk3", "flags": ["--speculative-algorithm", "SELF_MOE", "--self-moe-draft-top-k", "3", "--self-moe-num-draft-tokens", "6"]},
    {"name": "sweep_topk4", "flags": ["--speculative-algorithm", "SELF_MOE", "--self-moe-draft-top-k", "4", "--self-moe-num-draft-tokens", "6"]},
    {"name": "sweep_topk6", "flags": ["--speculative-algorithm", "SELF_MOE", "--self-moe-draft-top-k", "6", "--self-moe-num-draft-tokens", "6"]},
    # Draft token count sweep
    {"name": "sweep_draft4", "flags": ["--speculative-algorithm", "SELF_MOE", "--self-moe-draft-top-k", "4", "--self-moe-num-draft-tokens", "4"]},
    {"name": "sweep_draft6", "flags": ["--speculative-algorithm", "SELF_MOE", "--self-moe-draft-top-k", "4", "--self-moe-num-draft-tokens", "6"]},
    {"name": "sweep_draft8", "flags": ["--speculative-algorithm", "SELF_MOE", "--self-moe-draft-top-k", "4", "--self-moe-num-draft-tokens", "8"]},
    # Budget sweep
    {"name": "sweep_budget15", "flags": ["--speculative-algorithm", "SELF_MOE", "--self-moe-draft-top-k", "4", "--self-moe-num-draft-tokens", "6", "--expert-budget-cap", "15"]},
    {"name": "sweep_budget20", "flags": ["--speculative-algorithm", "SELF_MOE", "--self-moe-draft-top-k", "4", "--self-moe-num-draft-tokens", "6", "--expert-budget-cap", "20"]},
    {"name": "sweep_budget30", "flags": ["--speculative-algorithm", "SELF_MOE", "--self-moe-draft-top-k", "4", "--self-moe-num-draft-tokens", "6", "--expert-budget-cap", "30"]},
]


def print_config(model_path: str, tp: int, config: dict, port: int,
                 num_prompts: int, input_len: int, output_len: int):
    """Print server + benchmark commands for one configuration."""
    server_cmd = [
        "python", "-m", "sglang.launch_server",
        "--model-path", model_path,
        "--tp", str(tp),
        "--port", str(port),
        "--quantization", "fp8",
    ] + config["flags"]

    bench_cmd = [
        "python", "-m", "sglang.bench_serving",
        "--backend", "sglang",
        "--port", str(port),
        "--dataset-name", "random",
        "--num-prompts", str(num_prompts),
        "--random-input-len", str(input_len),
        "--random-output-len", str(output_len),
    ]

    desc = config.get("description", config["name"])
    print(f"\n{'='*70}")
    print(f"  {config['name']}: {desc}")
    print(f"{'='*70}")
    print(f"\n  Server:")
    print(f"    {' '.join(server_cmd)}")
    print(f"\n  Benchmark:")
    print(f"    {' '.join(bench_cmd)}")
    print(f"\n  Record: tok/s, TTFT (ms), TPOT (ms), acceptance rate (if spec decode)")


def main():
    parser = argparse.ArgumentParser(
        description="Generate benchmark commands for MoE optimization techniques"
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--tp", type=int, default=3)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--num-prompts", type=int, default=20)
    parser.add_argument("--input-len", type=int, default=128)
    parser.add_argument("--output-len", type=int, default=256)
    parser.add_argument("--sweep", action="store_true",
                        help="Include parameter sweep configs")
    parser.add_argument("--output", type=str, default=None,
                        help="Save config list as JSON")
    args = parser.parse_args()

    configs = CONFIGS.copy()
    if args.sweep:
        configs.extend(SWEEP_CONFIGS)

    print(f"MoE Optimization Benchmark Suite")
    print(f"Model: {args.model_path}")
    print(f"TP: {args.tp}, Prompts: {args.num_prompts}")
    print(f"Input/Output: {args.input_len}/{args.output_len} tokens")
    print(f"Configs: {len(configs)}")

    for config in configs:
        print_config(args.model_path, args.tp, config, args.port,
                     args.num_prompts, args.input_len, args.output_len)

    print(f"\n{'='*70}")
    print(f"  Workflow: start server -> run benchmark -> kill server -> next config")
    print(f"  Baseline: 79 tok/s on 3x H200 via ik_llama.cpp")
    print(f"  Target:   240+ tok/s (3x baseline)")
    print(f"{'='*70}")

    if args.output:
        with open(args.output, "w") as f:
            json.dump(configs, f, indent=2)
        print(f"\nConfigs saved to {args.output}")


if __name__ == "__main__":
    main()
