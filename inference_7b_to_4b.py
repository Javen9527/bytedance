"""
======================================================================
7B → 4B 端侧推理部署全管线
======================================================================

完整管线: Prune → Distill → Quantize → Optimize → Deploy → Benchmark

使用方法:
    # 完整管线
    python inference_7b_to_4b.py --model Qwen/Qwen2.5-7B-Instruct --hardware jetson_orin_nano

    # 仅推理加速 (已有压缩模型)
    python inference_7b_to_4b.py --model ./models/distilled_4b/final --skip-compress

    # Benchmark 模式
    python inference_7b_to_4b.py --model ./models/distilled_4b/final --benchmark-only
"""

import os
import sys
import time
import json
import gc
import argparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import torch

from inference import InferenceConfig, InferenceEngine, create_edge_engine
from inference.attention.flash import detect_attention_backend, print_attention_backend_info

# Optional imports
try:
    from distill import DistillConfig, MinitronDistiller, DistillTrainer, inject_lora, merge_lora
    HAS_DISTILL = True
except ImportError:
    HAS_DISTILL = False

try:
    from quant import QuantConfig, GPTQQuantizer, AWQQuantizer, QuantInferenceEngine
    HAS_QUANT = True
except ImportError:
    HAS_QUANT = False

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    HAS_HF = True
except ImportError:
    HAS_HF = False


# ═══════════════════════════════════════════════════════════════════
# Stage 1: Model Loading
# ═══════════════════════════════════════════════════════════════════
def load_model(model_id: str, dtype: torch.dtype = torch.float16):
    """Load a HuggingFace model for inference."""
    if not HAS_HF:
        raise ImportError("transformers required for model loading")
    print(f"\n[Stage 1] Loading model: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=dtype, device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    print(f"  Loaded: {params/1e9:.2f}B params")
    return model, tokenizer


# ═══════════════════════════════════════════════════════════════════
# Stage 2: Inference Acceleration
# ═══════════════════════════════════════════════════════════════════
def setup_inference_engine(model, tokenizer, hardware: str) -> InferenceEngine:
    """Create and configure the inference engine."""
    print(f"\n[Stage 2] Setting up inference engine for: {hardware}")
    print_attention_backend_info()

    engine = create_edge_engine(model, tokenizer, hardware)
    engine.warmup()
    print(engine.summary())
    return engine


# ═══════════════════════════════════════════════════════════════════
# Stage 3: Benchmark
# ═══════════════════════════════════════════════════════════════════
def run_benchmark(engine: InferenceEngine, tokenizer, num_runs: int = 10):
    """Benchmark the inference engine with standard test prompts."""
    print(f"\n[Stage 3] Benchmark ({num_runs} runs)")

    test_prompts = [
        "Explain the concept of artificial intelligence in simple terms.",
        "Write a Python function to find prime numbers up to N.",
        "What are the key challenges in deploying AI models on edge devices?",
        "Summarize the transformer architecture and its attention mechanism.",
    ]

    results = []
    for i, prompt in enumerate(test_prompts):
        t0 = time.perf_counter()
        result = engine.generate(prompt, max_new_tokens=128)
        dt = time.perf_counter() - t0

        results.append({
            "prompt": prompt[:50] + "...",
            "tokens": result["generated_tokens"],
            "time_s": dt,
            "tok_per_s": result["tokens_per_second"],
            "ttft_ms": result.get("ttft_ms", 0),
        })
        print(f"  [{i+1}/{len(test_prompts)}] {len(prompt)}→{result['generated_tokens']} tokens, "
              f"{dt:.1f}s, {result['tokens_per_second']:.1f} tok/s")

    # Summary
    avg_tps = sum(r["tok_per_s"] for r in results) / len(results)
    avg_ttft = sum(r["ttft_ms"] for r in results) / len(results)
    print(f"\n  Average: {avg_tps:.1f} tok/s, TTFT: {avg_ttft:.0f}ms")
    return results


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="7B → 4B Inference Pipeline")
    parser.add_argument("--model", type=str, required=True,
                        help="Model ID or local path")
    parser.add_argument("--hardware", type=str, default="jetson_orin_nano",
                        choices=["jetson_orin_nano", "jetson_thor", "snapdragon_8gen3",
                                 "ryzen_ai", "apple_ane", "generic_edge_cpu", "datacenter_gpu"],
                        help="Target hardware platform")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--interactive", action="store_true",
                        help="Enter interactive chat mode")
    parser.add_argument("--output", type=str, default="./inference_output",
                        help="Output directory for reports")
    args = parser.parse_args()

    print("=" * 60)
    print("7B → 4B 推理加速全管线")
    print("=" * 60)
    print(f"  Model:    {args.model}")
    print(f"  Hardware: {args.hardware}")
    print(f"  Device:   {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    if torch.cuda.is_available():
        print(f"  GPU:      {torch.cuda.get_device_name(0)} "
              f"({torch.cuda.get_device_properties(0).total_memory/1024**3:.0f}GB)")
    print("=" * 60)

    # Load model
    model, tokenizer = load_model(args.model)

    # Setup inference engine
    engine = setup_inference_engine(model, tokenizer, args.hardware)

    # Benchmark
    benchmark_results = run_benchmark(engine, tokenizer)

    # Interactive mode
    if args.interactive:
        print("\n" + "=" * 60)
        print("Interactive mode (type 'quit' to exit)")
        print("=" * 60)
        while True:
            try:
                prompt = input("\n> ")
                if prompt.lower() in ("quit", "exit", "q"):
                    break
                result = engine.generate(prompt, max_new_tokens=args.max_new_tokens,
                                         temperature=args.temperature)
                print(f"\n{result['text']}")
                print(f"\n[{result['generated_tokens']} tokens, "
                      f"{result['tokens_per_second']:.1f} tok/s]")
            except (EOFError, KeyboardInterrupt):
                break

    # Save report
    os.makedirs(args.output, exist_ok=True)
    report = {
        "model": args.model,
        "hardware": args.hardware,
        "benchmark": benchmark_results,
        "engine_stats": engine.stats(),
    }
    report_path = os.path.join(args.output, "inference_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"\n{'='*60}")
    print(f"Report saved to: {report_path}")
    print(f"{'='*60}")

    # Cleanup
    engine.shutdown()


if __name__ == "__main__":
    main()
