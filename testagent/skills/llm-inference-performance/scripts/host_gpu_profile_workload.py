#!/usr/bin/env python3
"""单个 BS worker：加载一次模型，串行运行 context/decode 矩阵。

默认保留 vLLM CUDA Graph；本程序没有 eager 开关。外层程序用 NSYS 的
CUDA graph 粗粒度模式记录每个 NVTX 场景区间的 Host/GPU 时间。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def int_list(value: str) -> list[int]:
    values = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not values or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--input-lens", type=int_list, required=True)
    parser.add_argument("--output-lens", type=int_list, required=True)
    parser.add_argument("--warmup-iters", type=int, default=1)
    parser.add_argument("--profile-iters", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--json-out", type=Path, required=True)
    return parser.parse_args()


def prompts_for(tokenizer, batch_size: int, input_len: int):
    seed = "The quick brown fox jumps over the lazy dog. Host GPU profiling. "
    ids = tokenizer.encode(seed, add_special_tokens=False)
    if not ids:
        ids = [tokenizer.eos_token_id or 0]
    prompt = (ids * (input_len // len(ids) + 1))[:input_len]
    return [{"prompt_token_ids": list(prompt)} for _ in range(batch_size)]


def main() -> int:
    args = parse_args()
    if max(args.input_lens) + max(args.output_lens) > args.max_model_len:
        raise SystemExit("max(input_lens) + max(output_lens) exceeds max_model_len")

    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    model = args.model.resolve()
    tokenizer = AutoTokenizer.from_pretrained(
        model, trust_remote_code=True, local_files_only=True
    )
    print(
        f"[worker] GPU={os.environ.get('CUDA_VISIBLE_DEVICES', '')} "
        f"BS={args.batch_size} 正在加载模型并捕获 CUDA Graph",
        flush=True,
    )
    llm = LLM(
        model=str(model),
        dtype=args.dtype,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        # 不设置 enforce_eager：保留 vLLM 默认 CUDA Graph 路径。
        trust_remote_code=True,
        # 关闭前缀缓存，与整模型基线保持一致。
        enable_prefix_caching=False,
        max_num_seqs=args.batch_size,
    )

    scenarios = [
        (input_len, output_len)
        for input_len in args.input_lens
        for output_len in args.output_lens
    ]
    records = []
    for scenario_index, (input_len, output_len) in enumerate(scenarios, 1):
        label = f"BS={args.batch_size} context={input_len} decode={output_len}"
        prompts = prompts_for(tokenizer, args.batch_size, input_len)
        sampling = SamplingParams(
            max_tokens=output_len, temperature=0.0, ignore_eos=True
        )
        print(
            f"[scenario {scenario_index}/{len(scenarios)}] {label} 开始预热",
            flush=True,
        )
        for warmup in range(args.warmup_iters):
            llm.generate(prompts, sampling, use_tqdm=False)
            torch.cuda.synchronize()
            print(
                f"[scenario {scenario_index}/{len(scenarios)}] {label} "
                f"预热 {warmup + 1}/{args.warmup_iters} 完成",
                flush=True,
            )

        for iteration in range(args.profile_iters):
            range_name = (
                f"profile_generate_bs{args.batch_size}_in{input_len}_out{output_len}"
                f"_iter{iteration}"
            )
            print(
                f"[scenario {scenario_index}/{len(scenarios)}] {label} "
                f"正式测量 {iteration + 1}/{args.profile_iters} 开始",
                flush=True,
            )
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_push(range_name)
            started = time.perf_counter()
            outputs = llm.generate(prompts, sampling, use_tqdm=False)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            torch.cuda.nvtx.range_pop()
            generated = sum(len(item.outputs[0].token_ids) for item in outputs)
            records.append(
                {
                    "batch_size": args.batch_size,
                    "input_len": input_len,
                    "output_len": output_len,
                    "profile_iter": iteration,
                    "latency_seconds": elapsed,
                    "generated_tokens": generated,
                }
            )
            print(
                f"[scenario {scenario_index}/{len(scenarios)}] {label} "
                f"正式测量完成，耗时={elapsed:.3f}s，tokens={generated}",
                flush=True,
            )

    result = {
        "status": "completed",
        "model": str(model),
        "batch_size": args.batch_size,
        "input_lens": args.input_lens,
        "output_lens": args.output_lens,
        "warmup_iters": args.warmup_iters,
        "profile_iters": args.profile_iters,
        "cuda_graph_enabled": True,
        "enable_prefix_caching": False,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "records": records,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[worker] BS={args.batch_size} 的 {len(scenarios)} 个场景全部完成", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
