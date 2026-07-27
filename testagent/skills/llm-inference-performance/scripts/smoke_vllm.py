#!/usr/bin/env python3
"""Minimal, reproducible vLLM generation smoke test."""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import torch
import vllm
from vllm import LLM, SamplingParams


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--max-model-len", type=int, default=256)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    started_at = datetime.now().astimezone().isoformat()
    init_start = time.perf_counter()
    llm = LLM(
        model=str(args.model),
        tokenizer=str(args.model),
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,
        enable_prefix_caching=False,
        trust_remote_code=True,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    init_seconds = time.perf_counter() - init_start

    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        ignore_eos=True,
    )
    generate_start = time.perf_counter()
    outputs = llm.generate([args.prompt], sampling, use_tqdm=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    generate_seconds = time.perf_counter() - generate_start

    completion = outputs[0].outputs[0]
    result = {
        "status": "passed",
        "started_at": started_at,
        "model": str(args.model.resolve()),
        "environment": {
            "python": platform.python_version(),
            "vllm": vllm.__version__,
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None,
            "dtype": "bfloat16",
        },
        "settings": {
            "max_model_len": args.max_model_len,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "enforce_eager": True,
            "max_tokens": args.max_tokens,
            "temperature": 0.0,
        },
        "timing_seconds": {
            "engine_init": init_seconds,
            "generate": generate_seconds,
        },
        "input": {"prompt": args.prompt},
        "output": {
            "text": completion.text,
            "token_ids": list(completion.token_ids),
            "num_tokens": len(completion.token_ids),
            "finish_reason": completion.finish_reason,
        },
    }

    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
