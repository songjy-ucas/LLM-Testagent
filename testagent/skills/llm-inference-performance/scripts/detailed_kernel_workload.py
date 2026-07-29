#!/usr/bin/env python3
"""Dedicated eager vLLM workload for whole-inference CUDA kernel discovery."""

from __future__ import annotations

import argparse
import functools
import json
import os
import time
from pathlib import Path
from typing import Any

from logical_operator_ranges import (
    current_phase,
    install_logical_operator_ranges,
    reset_phase,
    set_phase,
)

FORWARD_INDEX = 0
PENDING_LOGITS_CALL: tuple[str, int, int] | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--context-len", type=int, required=True)
    parser.add_argument("--decode-len", type=int, required=True)
    parser.add_argument("--warmup-iters", type=int, default=1)
    parser.add_argument("--profile-iters", type=int, default=3)
    parser.add_argument("--max-model-len", type=int, required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--json-out", type=Path, required=True)
    return parser.parse_args()


def install_phase_ranges(requested_batch: int) -> list[str]:
    """Wrap only the decoder model forward; the outer scenario covers all work."""

    import torch

    patched: list[str] = []
    candidates = (
        ("vllm.model_executor.models.llama", "LlamaModel"),
        ("vllm.model_executor.models.qwen2", "Qwen2Model"),
        ("vllm.model_executor.models.qwen2_moe", "Qwen2MoeModel"),
    )
    for module_name, class_name in candidates:
        try:
            module = __import__(module_name, fromlist=[class_name])
            cls = getattr(module, class_name)
        except (ImportError, AttributeError):
            continue
        if getattr(cls, "_detailed_kernel_patched", False):
            continue
        original = cls.forward

        @functools.wraps(original)
        def wrapped(self, *args, __original=original, **kwargs):
            global FORWARD_INDEX, PENDING_LOGITS_CALL
            input_ids = kwargs.get("input_ids")
            if input_ids is None:
                input_ids = kwargs.get("inputs_embeds")
            if input_ids is None:
                input_ids = next(
                    (item for item in args if isinstance(item, torch.Tensor)),
                    None,
                )
            token_count = (
                int(input_ids.shape[0])
                if input_ids is not None and input_ids.ndim
                else 0
            )
            phase = "decode" if token_count <= requested_batch else "prefill"
            call_index = FORWARD_INDEX
            FORWARD_INDEX += 1
            PENDING_LOGITS_CALL = (phase, call_index, token_count)
            token = set_phase(phase)
            torch.cuda.nvtx.range_push(
                f"detailed_phase_{phase}_call{call_index}_tokens{token_count}"
            )
            try:
                return __original(self, *args, **kwargs)
            finally:
                torch.cuda.nvtx.range_pop()
                reset_phase(token)

        cls.forward = wrapped
        cls._detailed_kernel_patched = True
        patched.append(f"{module_name}.{class_name}:phase")
    return patched


def install_module_and_lm_head_ranges() -> list[str]:
    """Add module ranges and carry the preceding phase into compute_logits."""

    import torch

    patched: list[str] = []
    module_candidates = (
        ("vllm.model_executor.models.llama", "LlamaAttention", "attention"),
        ("vllm.model_executor.models.llama", "LlamaMLP", "mlp"),
        ("vllm.model_executor.models.qwen2", "Qwen2Attention", "attention"),
        ("vllm.model_executor.models.qwen2", "Qwen2MLP", "mlp"),
        (
            "vllm.model_executor.models.qwen2_moe",
            "Qwen2MoeAttention",
            "attention",
        ),
        ("vllm.model_executor.models.qwen2_moe", "Qwen2MoeMLP", "mlp"),
    )
    for module_name, class_name, module_kind in module_candidates:
        try:
            module = __import__(module_name, fromlist=[class_name])
            cls = getattr(module, class_name)
        except (ImportError, AttributeError):
            continue
        if getattr(cls, "_detailed_kernel_module_patched", False):
            continue
        original = cls.forward

        @functools.wraps(original)
        def module_forward(
            self,
            *args,
            __original=original,
            __module_kind=module_kind,
            **kwargs,
        ):
            phase = current_phase()
            if phase not in {"prefill", "decode"}:
                return __original(self, *args, **kwargs)
            torch.cuda.nvtx.range_push(
                f"detailed_module_{phase}_{__module_kind}"
            )
            try:
                return __original(self, *args, **kwargs)
            finally:
                torch.cuda.nvtx.range_pop()

        cls.forward = module_forward
        cls._detailed_kernel_module_patched = True
        patched.append(f"{module_name}.{class_name}:module_{module_kind}")

    causal_candidates = (
        ("vllm.model_executor.models.llama", "LlamaForCausalLM"),
        ("vllm.model_executor.models.qwen2", "Qwen2ForCausalLM"),
        ("vllm.model_executor.models.qwen2_moe", "Qwen2MoeForCausalLM"),
    )
    for module_name, class_name in causal_candidates:
        try:
            module = __import__(module_name, fromlist=[class_name])
            cls = getattr(module, class_name)
        except (ImportError, AttributeError):
            continue
        if getattr(cls, "_detailed_kernel_lm_head_patched", False):
            continue
        original = cls.compute_logits

        @functools.wraps(original)
        def compute_logits(self, *args, __original=original, **kwargs):
            global PENDING_LOGITS_CALL
            state = PENDING_LOGITS_CALL
            if state is None:
                return __original(self, *args, **kwargs)
            phase, call_index, model_tokens = state
            hidden_states = kwargs.get("hidden_states")
            if hidden_states is None:
                hidden_states = next(
                    (
                        item
                        for item in args
                        if isinstance(item, torch.Tensor)
                    ),
                    None,
                )
            logits_tokens = (
                int(hidden_states.shape[0])
                if hidden_states is not None and hidden_states.ndim
                else 0
            )
            phase_token = set_phase(phase)
            torch.cuda.nvtx.range_push(
                f"detailed_phase_{phase}_lm_head_call{call_index}_"
                f"tokens{model_tokens}"
            )
            torch.cuda.nvtx.range_push(
                f"detailed_module_{phase}_lm_head_call{call_index}_"
                f"tokens{logits_tokens}"
            )
            try:
                return __original(self, *args, **kwargs)
            finally:
                torch.cuda.nvtx.range_pop()
                torch.cuda.nvtx.range_pop()
                reset_phase(phase_token)
                PENDING_LOGITS_CALL = None

        cls.compute_logits = compute_logits
        cls._detailed_kernel_lm_head_patched = True
        patched.append(f"{module_name}.{class_name}:module+logical_lm_head")
    return patched


def unique_prompts(
    tokenizer: Any,
    batch_size: int,
    context_len: int,
) -> list[dict[str, list[int]]]:
    seed = "The quick brown fox jumps over the lazy dog. Detailed kernel profiling. "
    seed_ids = tokenizer.encode(seed, add_special_tokens=False)
    if not seed_ids:
        seed_ids = [tokenizer.eos_token_id or 0]
    base = (seed_ids * (context_len // len(seed_ids) + 1))[:context_len]
    vocab_size = int(getattr(tokenizer, "vocab_size", 0) or len(tokenizer))
    special = set(int(value) for value in tokenizer.all_special_ids)
    markers = [
        token
        for token in range(vocab_size)
        if token not in special and token != base[0]
    ][:batch_size]
    if len(markers) != batch_size:
        raise RuntimeError("Tokenizer does not have enough unique token IDs")
    prompts = []
    for marker in markers:
        current = list(base)
        current[0] = marker
        prompts.append({"prompt_token_ids": current})
    return prompts


def main() -> int:
    args = parse_args()
    if args.batch_size <= 0 or args.context_len <= 0 or args.decode_len <= 0:
        raise SystemExit("batch-size/context-len/decode-len must be positive")
    if args.context_len + args.decode_len > args.max_model_len:
        raise SystemExit("context-len + decode-len exceeds max-model-len")
    if args.profile_iters < 1:
        raise SystemExit("profile-iters must be >=1")

    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    model = args.model.expanduser().resolve()
    patched = install_phase_ranges(args.batch_size)
    patched.extend(install_logical_operator_ranges())
    patched.extend(install_module_and_lm_head_ranges())
    if not patched:
        raise RuntimeError(
            "Detailed kernel phase instrumentation supports Llama, Qwen2 and Qwen2-MoE"
        )
    tokenizer = AutoTokenizer.from_pretrained(
        model,
        trust_remote_code=True,
        local_files_only=True,
    )
    prompts = unique_prompts(tokenizer, args.batch_size, args.context_len)
    sampling = SamplingParams(
        max_tokens=args.decode_len,
        temperature=0.0,
        ignore_eos=True,
    )
    llm = LLM(
        model=str(model),
        dtype=args.dtype,
        max_model_len=args.max_model_len,
        max_num_seqs=args.batch_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
        enable_prefix_caching=False,
        enforce_eager=True,
    )
    print(f"[detailed-kernel] instrumentation={patched}", flush=True)
    for index in range(args.warmup_iters):
        llm.generate(prompts, sampling, use_tqdm=False)
        torch.cuda.synchronize()
        print(f"[detailed-kernel] warmup {index + 1}/{args.warmup_iters}", flush=True)

    records = []
    for iteration in range(args.profile_iters):
        range_name = (
            f"detailed_scenario_bs{args.batch_size}_ctx{args.context_len}_"
            f"decode{args.decode_len}_iter{iteration}"
        )
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_push(range_name)
        started = time.perf_counter()
        outputs = llm.generate(prompts, sampling, use_tqdm=False)
        torch.cuda.synchronize()
        latency = time.perf_counter() - started
        torch.cuda.nvtx.range_pop()
        generated_tokens = sum(
            len(request.outputs[0].token_ids) for request in outputs
        )
        records.append({
            "profile_iter": iteration,
            "latency_seconds": latency,
            "generated_tokens": generated_tokens,
        })
        print(
            f"[detailed-kernel] iteration {iteration + 1}/{args.profile_iters}: "
            f"{latency:.6f}s, generated_tokens={generated_tokens}",
            flush=True,
        )

    payload = {
        "status": "completed",
        "design": "detailed_kernel_nsys_v1",
        "instrumentation_contract": "attention_mlp_lm_head_v2",
        "model": str(model),
        "batch_size": args.batch_size,
        "context_len": args.context_len,
        "decode_len": args.decode_len,
        "warmup_iters": args.warmup_iters,
        "profile_iters": args.profile_iters,
        "execution_mode": "eager_whole_inference_kernel_timeline",
        "enforce_eager": True,
        "enable_prefix_caching": False,
        "instrumentation": patched,
        "records": records,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
