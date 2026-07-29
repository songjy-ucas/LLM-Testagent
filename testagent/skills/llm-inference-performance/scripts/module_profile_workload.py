#!/usr/bin/env python3
"""Run one BS shard with eager module NVTX instrumentation."""

from __future__ import annotations

import argparse
import contextvars
import functools
import json
import os
import re
import time
from pathlib import Path


CURRENT_CALL: contextvars.ContextVar[tuple[str, int, int] | None] = contextvars.ContextVar(
    "module_profile_call", default=None
)
PENDING_LOGITS_CALL: contextvars.ContextVar[
    tuple[str, int, int] | None
] = contextvars.ContextVar("module_profile_pending_logits_call", default=None)
CALL_INDEX = 0


def int_list(value: str) -> list[int]:
    values = [int(item) for item in value.split(",") if item.strip()]
    if not values or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def args_parser() -> argparse.Namespace:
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


def safe_label(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def current_module_label(kind: str, name: str = "") -> str:
    """Build an NVTX module label tied to the current prefill/decode model call."""
    state = CURRENT_CALL.get()
    if state is None:
        phase, call, tokens = "unknown", -1, 0
    else:
        phase, call, tokens = state
    suffix = f"_{safe_label(name)}" if name else ""
    return f"module_{kind}_{phase}_call{call}_tokens{tokens}{suffix}"


def patch_qwen2_moe_block() -> list[str]:
    """Patch Qwen2-MoE block with router and fused-MoE NVTX boundaries.

    vLLM implements Qwen2-MoE routing in Python (`self.gate`) and then passes
    the selected routing logits into a fused MoE runner.  Dispatch/combine are
    inside fused/custom kernels, so this Python-level attribution exposes the
    reliable boundaries: router and fused MoE.  Kernel-level dispatch/combine
    analysis is handled downstream from NCU kernel names.
    """
    import torch

    try:
        from vllm.model_executor.models.qwen2_moe import Qwen2MoeSparseMoeBlock
    except (ImportError, AttributeError):
        return []
    cls = Qwen2MoeSparseMoeBlock
    if getattr(cls, "_module_profile_moe_patched", False):
        return []

    original_init = cls.__init__

    @functools.wraps(original_init)
    def wrapped_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        prefix = kwargs.get("prefix", "")
        self._module_profile_name = safe_label(str(prefix or self.__class__.__name__))

    cls.__init__ = wrapped_init

    @functools.wraps(cls.forward)
    def moe_forward(self, hidden_states):
        name = getattr(self, "_module_profile_name", self.__class__.__name__)
        orig_shape = hidden_states.shape
        hidden_dim = hidden_states.shape[-1]
        flattened = hidden_states.view(-1, hidden_dim)

        torch.cuda.nvtx.range_push(current_module_label("router", name))
        try:
            router_logits, _ = self.gate(flattened)
        finally:
            torch.cuda.nvtx.range_pop()

        torch.cuda.nvtx.range_push(current_module_label("moe", name))
        try:
            final_hidden_states = self.experts(
                hidden_states=flattened,
                router_logits=router_logits,
            )
        finally:
            torch.cuda.nvtx.range_pop()
        return final_hidden_states.view(orig_shape)

    cls.forward = moe_forward
    cls._module_profile_moe_patched = True
    return ["vllm.model_executor.models.qwen2_moe.Qwen2MoeSparseMoeBlock:router+moe"]


def patch_lm_head_module() -> list[str]:
    """Attribute compute_logits/lm_head after the decoder model forward."""

    import torch

    candidates = (
        ("vllm.model_executor.models.llama", "LlamaForCausalLM"),
        ("vllm.model_executor.models.qwen2", "Qwen2ForCausalLM"),
        ("vllm.model_executor.models.qwen2_moe", "Qwen2MoeForCausalLM"),
    )
    patched: list[str] = []
    for module_name, class_name in candidates:
        try:
            module = __import__(module_name, fromlist=[class_name])
            cls = getattr(module, class_name)
        except (ImportError, AttributeError):
            continue
        if getattr(cls, "_module_profile_lm_head_patched", False):
            continue
        original = cls.compute_logits

        @functools.wraps(original)
        def compute_logits(self, *args, __original=original, **kwargs):
            state = PENDING_LOGITS_CALL.get()
            if state is None:
                return __original(self, *args, **kwargs)
            phase, call, tokens = state
            call_token = CURRENT_CALL.set(state)
            phase_name = (
                f"module_phase_{phase}_call{call}_tokens{tokens}_lm_head"
            )
            torch.cuda.nvtx.range_push(phase_name)
            torch.cuda.nvtx.range_push(
                current_module_label("lm_head", "compute_logits")
            )
            try:
                return __original(self, *args, **kwargs)
            finally:
                torch.cuda.nvtx.range_pop()
                torch.cuda.nvtx.range_pop()
                CURRENT_CALL.reset(call_token)
                PENDING_LOGITS_CALL.set(None)

        cls.compute_logits = compute_logits
        cls._module_profile_lm_head_patched = True
        patched.append(f"{module_name}.{class_name}:lm_head")
    return patched


def install_instrumentation(batch_size: int) -> list[str]:
    """Patch supported vLLM model classes before LLM construction."""
    import torch

    patched: list[str] = []
    patched.extend(patch_qwen2_moe_block())
    patched.extend(patch_lm_head_module())
    candidates = [
        ("vllm.model_executor.models.llama", "LlamaModel", "phase"),
        ("vllm.model_executor.models.llama", "LlamaAttention", "attention"),
        ("vllm.model_executor.models.llama", "LlamaMLP", "mlp"),
        ("vllm.model_executor.models.qwen2", "Qwen2Model", "phase"),
        ("vllm.model_executor.models.qwen2", "Qwen2Attention", "attention"),
        ("vllm.model_executor.models.qwen2", "Qwen2MLP", "mlp"),
        ("vllm.model_executor.models.qwen2_moe", "Qwen2MoeModel", "phase"),
        ("vllm.model_executor.models.qwen2_moe", "Qwen2MoeAttention", "attention"),
        ("vllm.model_executor.models.qwen2_moe", "Qwen2MoeMLP", "shared_mlp"),
    ]
    for module_name, class_name, kind in candidates:
        try:
            module = __import__(module_name, fromlist=[class_name])
            cls = getattr(module, class_name)
        except (ImportError, AttributeError):
            continue
        if getattr(cls, "_module_profile_patched", False):
            continue

        original_init = cls.__init__

        @functools.wraps(original_init)
        def wrapped_init(self, *args, __original=original_init, **kwargs):
            __original(self, *args, **kwargs)
            prefix = kwargs.get("prefix", "")
            self._module_profile_name = safe_label(str(prefix or self.__class__.__name__))

        cls.__init__ = wrapped_init
        original_forward = cls.forward
        if kind == "phase":
            @functools.wraps(original_forward)
            def phase_forward(self, *args, __original=original_forward, **kwargs):
                global CALL_INDEX
                tensor = kwargs.get("input_ids")
                if tensor is None:
                    tensor = kwargs.get("inputs_embeds")
                if tensor is None:
                    tensor = next((item for item in args if isinstance(item, torch.Tensor)), None)
                tokens = int(tensor.shape[0]) if tensor is not None and tensor.ndim else 0
                phase = "decode" if tokens <= batch_size else "prefill"
                call = CALL_INDEX
                CALL_INDEX += 1
                PENDING_LOGITS_CALL.set((phase, call, tokens))
                token = CURRENT_CALL.set((phase, call, tokens))
                torch.cuda.nvtx.range_push(f"module_phase_{phase}_call{call}_tokens{tokens}")
                try:
                    return __original(self, *args, **kwargs)
                finally:
                    torch.cuda.nvtx.range_pop()
                    CURRENT_CALL.reset(token)
            cls.forward = phase_forward
        else:
            @functools.wraps(original_forward)
            def module_forward(self, *args, __original=original_forward, __kind=kind, **kwargs):
                name = getattr(self, "_module_profile_name", self.__class__.__name__)
                label = current_module_label(__kind, name)
                torch.cuda.nvtx.range_push(label)
                try:
                    return __original(self, *args, **kwargs)
                finally:
                    torch.cuda.nvtx.range_pop()
            cls.forward = module_forward
        cls._module_profile_patched = True
        patched.append(f"{module_name}.{class_name}:{kind}")
    return patched


def prompts_for(tokenizer, batch_size: int, input_len: int):
    seed = "The quick brown fox jumps over the lazy dog. Module profiling. "
    ids = tokenizer.encode(seed, add_special_tokens=False) or [tokenizer.eos_token_id or 0]
    prompt = (ids * (input_len // len(ids) + 1))[:input_len]
    return [{"prompt_token_ids": list(prompt)} for _ in range(batch_size)]


def main() -> int:
    args = args_parser()
    if max(args.input_lens) + max(args.output_lens) > args.max_model_len:
        raise SystemExit("max(input_lens)+max(output_lens) exceeds max_model_len")
    import torch
    patched = install_instrumentation(args.batch_size)
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    model = args.model.resolve()
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True, local_files_only=True)
    print(f"[worker] instrumentation={patched}", flush=True)
    llm = LLM(
        model=str(model), dtype=args.dtype, max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization, trust_remote_code=True,
        enable_prefix_caching=False, max_num_seqs=args.batch_size,
        enforce_eager=True,
    )
    records = []
    scenarios = [(i, o) for i in args.input_lens for o in args.output_lens]
    for scenario_index, (input_len, output_len) in enumerate(scenarios, 1):
        prompts = prompts_for(tokenizer, args.batch_size, input_len)
        sampling = SamplingParams(max_tokens=output_len, temperature=0.0, ignore_eos=True)
        label = f"BS={args.batch_size} context={input_len} decode={output_len}"
        print(f"[scenario {scenario_index}/{len(scenarios)}] {label} 预热", flush=True)
        for _ in range(args.warmup_iters):
            llm.generate(prompts, sampling, use_tqdm=False)
            torch.cuda.synchronize()
        for iteration in range(args.profile_iters):
            range_name = f"profile_module_bs{args.batch_size}_in{input_len}_out{output_len}_iter{iteration}"
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_push(range_name)
            started = time.perf_counter()
            outputs = llm.generate(prompts, sampling, use_tqdm=False)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            torch.cuda.nvtx.range_pop()
            records.append({
                "batch_size": args.batch_size, "input_len": input_len,
                "output_len": output_len, "profile_iter": iteration,
                "latency_seconds": elapsed,
                "generated_tokens": sum(len(x.outputs[0].token_ids) for x in outputs),
            })
            print(f"[scenario {scenario_index}/{len(scenarios)}] {label} 完成 {elapsed:.3f}s", flush=True)
    result = {
        "status": "completed", "model": str(model), "batch_size": args.batch_size,
        "input_lens": args.input_lens, "output_lens": args.output_lens,
        "warmup_iters": args.warmup_iters, "profile_iters": args.profile_iters,
        "execution_mode": "eager_module_attribution", "enforce_eager": True,
        "enable_prefix_caching": False, "instrumentation": patched, "records": records,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
