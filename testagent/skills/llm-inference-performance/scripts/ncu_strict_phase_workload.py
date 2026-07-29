#!/usr/bin/env python3
"""NCU workload for metadata-validated Prefill and Decode module work.

Decode constructs per-request KV state and profiles exactly one synchronized
single-token forward.  Prefill profiles every chunk needed to consume one cold
batch of complete prompts, then validates that the chunks cover every expected
token position exactly once.  Both phases share the same model configuration,
prompt construction, instrumentation and module boundary.
"""

from __future__ import annotations

import argparse
import ctypes
import functools
import json
import os
import traceback
from pathlib import Path
from typing import Any

from logical_operator_ranges import (
    LOGICAL_OPERATORS,
    install_logical_operator_ranges,
    reset_phase,
    set_phase,
)

TARGET_ACTIVE = False
TARGET_ARMED = False
STATE: dict[str, Any] = {
    "target_seen": 0,
    "target_forward": None,
    "target_forwards": [],
    "module_range_count": 0,
    "armed_forward_diagnostics": [],
    "pending_lm_head_target": False,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--context-len", type=int, default=512)
    parser.add_argument("--prior-decode-tokens", type=int, default=1)
    parser.add_argument("--phase", choices=("prefill", "decode"), default="decode")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--module",
        choices=("attention", "mlp", "router", "moe", "shared_mlp"),
    )
    target.add_argument("--logical-operator", choices=LOGICAL_OPERATORS)
    parser.add_argument("--layer-index", type=int, default=0)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--json-out", type=Path, required=True)
    return parser.parse_args()


def profiler(start: bool) -> None:
    cudart = ctypes.CDLL("libcudart.so")
    function = cudart.cudaProfilerStart if start else cudart.cudaProfilerStop
    status = int(function())
    if status != 0:
        raise RuntimeError(f"cudaProfiler{'Start' if start else 'Stop'} failed: {status}")


def tensor_values(tensor: Any, limit: int | None = None) -> list[int]:
    if tensor is None:
        return []
    value = tensor.detach()
    if limit is not None:
        value = value[:limit]
    return [int(item) for item in value.to("cpu").tolist()]


def first_attention_metadata() -> Any:
    from vllm.forward_context import get_forward_context

    metadata = get_forward_context().attn_metadata
    if isinstance(metadata, list):
        dictionaries = [item for item in metadata if item]
        if len(dictionaries) != 1:
            raise RuntimeError(
                "Strict workload does not support DBO/multiple attention microbatches"
            )
        metadata = dictionaries[0]
    if not isinstance(metadata, dict) or not metadata:
        raise RuntimeError("Forward context has no attention metadata")
    return next(iter(metadata.values()))


def inspect_forward(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    import torch

    input_ids = kwargs.get("input_ids")
    positions = kwargs.get("positions")
    if input_ids is None:
        tensors = [item for item in args if isinstance(item, torch.Tensor)]
        input_ids = tensors[0] if tensors else None
        positions = positions if positions is not None else (
            tensors[1] if len(tensors) > 1 else None
        )
    metadata = first_attention_metadata()
    seq_lens = tensor_values(getattr(metadata, "seq_lens", None))
    num_reqs = len(seq_lens)
    query_start_loc = tensor_values(
        getattr(metadata, "query_start_loc", None), num_reqs + 1
    )
    query_lens = [
        query_start_loc[index + 1] - query_start_loc[index]
        for index in range(max(len(query_start_loc) - 1, 0))
    ]
    num_actual_tokens = int(
        getattr(
            metadata,
            "num_actual_tokens",
            int(input_ids.numel()) if input_ids is not None else 0,
        )
    )
    position_values = tensor_values(positions, num_actual_tokens)
    return {
        "input_token_count": int(input_ids.numel()) if input_ids is not None else 0,
        "num_actual_tokens": num_actual_tokens,
        "actual_batch_size": num_reqs,
        "max_query_len": int(getattr(metadata, "max_query_len", max(query_lens, default=0))),
        "max_seq_len": int(getattr(metadata, "max_seq_len", max(seq_lens, default=0))),
        "query_start_loc": query_start_loc,
        "query_lens": query_lens,
        "sequence_lengths": seq_lens,
        "positions": position_values,
    }


def summarize_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    def bounds(values: list[int]) -> dict[str, Any]:
        return {
            "count": len(values),
            "min": min(values) if values else None,
            "max": max(values) if values else None,
            "unique": sorted(set(values))[:16],
        }

    return {
        "input_token_count": snapshot["input_token_count"],
        "num_actual_tokens": snapshot["num_actual_tokens"],
        "actual_batch_size": snapshot["actual_batch_size"],
        "max_query_len": snapshot["max_query_len"],
        "max_seq_len": snapshot["max_seq_len"],
        "query_lens": bounds(snapshot["query_lens"]),
        "sequence_lengths": bounds(snapshot["sequence_lengths"]),
        "positions": bounds(snapshot["positions"]),
    }


def is_exact_decode_target(
    snapshot: dict[str, Any], requested_batch: int, target_sequence_length: int
) -> bool:
    target_position = target_sequence_length - 1
    return (
        snapshot["input_token_count"] == requested_batch
        and snapshot["num_actual_tokens"] == requested_batch
        and snapshot["actual_batch_size"] == requested_batch
        and snapshot["max_query_len"] == 1
        and len(snapshot["query_lens"]) == requested_batch
        and all(value == 1 for value in snapshot["query_lens"])
        and len(snapshot["sequence_lengths"]) == requested_batch
        and all(value == target_sequence_length for value in snapshot["sequence_lengths"])
        and len(snapshot["positions"]) == requested_batch
        and all(value == target_position for value in snapshot["positions"])
    )


def validate_prefill_targets(
    snapshots: list[dict[str, Any]], requested_batch: int, context_len: int
) -> dict[str, Any]:
    """Validate complete cold-prefill coverage across one or more chunks."""
    expected_tokens = requested_batch * context_len
    failures: list[str] = []
    if not snapshots:
        failures.append("no prefill forwards were observed")

    total_actual_tokens = sum(int(item["num_actual_tokens"]) for item in snapshots)
    total_query_tokens = sum(sum(item["query_lens"]) for item in snapshots)
    positions = [value for item in snapshots for value in item["positions"]]
    if total_actual_tokens != expected_tokens:
        failures.append(
            f"actual tokens {total_actual_tokens} != expected {expected_tokens}"
        )
    if total_query_tokens != expected_tokens:
        failures.append(
            f"query tokens {total_query_tokens} != expected {expected_tokens}"
        )
    if len(positions) != expected_tokens:
        failures.append(
            f"position count {len(positions)} != expected {expected_tokens}"
        )

    position_counts = [0] * context_len
    out_of_range_positions: list[int] = []
    for value in positions:
        if 0 <= value < context_len:
            position_counts[value] += 1
        else:
            out_of_range_positions.append(value)
    bad_position_counts = [
        position
        for position, count in enumerate(position_counts)
        if count != requested_batch
    ]
    if out_of_range_positions:
        failures.append(
            f"positions outside [0, {context_len - 1}]: "
            f"{sorted(set(out_of_range_positions))[:16]}"
        )
    if bad_position_counts:
        failures.append(
            "positions do not occur exactly BS times: "
            f"{bad_position_counts[:16]}"
        )

    for index, snapshot in enumerate(snapshots):
        query_lens = snapshot["query_lens"]
        seq_lens = snapshot["sequence_lengths"]
        chunk_positions = snapshot["positions"]
        actual_tokens = int(snapshot["num_actual_tokens"])
        if int(snapshot["actual_batch_size"]) != len(query_lens):
            failures.append(f"chunk {index}: batch size/query_lens count mismatch")
        if len(seq_lens) != len(query_lens):
            failures.append(f"chunk {index}: sequence/query count mismatch")
        if sum(query_lens) != actual_tokens:
            failures.append(f"chunk {index}: query token sum mismatch")
        if any(value <= 0 for value in query_lens):
            failures.append(f"chunk {index}: non-positive query length")
        if any(query > sequence for query, sequence in zip(query_lens, seq_lens)):
            failures.append(f"chunk {index}: query length exceeds sequence length")
        if any(sequence > context_len for sequence in seq_lens):
            failures.append(f"chunk {index}: sequence length exceeds context")
        position_offset = 0
        for request_index, (query, sequence) in enumerate(
            zip(query_lens, seq_lens)
        ):
            actual = chunk_positions[position_offset : position_offset + query]
            expected = list(range(sequence - query, sequence))
            if actual != expected:
                failures.append(
                    f"chunk {index}/request {request_index}: positions are not "
                    "the expected contiguous sequence tail"
                )
            position_offset += query
        if position_offset != len(chunk_positions):
            failures.append(f"chunk {index}: position/query partition mismatch")

    return {
        "passed": not failures,
        "failures": failures,
        "forward_count": len(snapshots),
        "expected_prompt_tokens": expected_tokens,
        "total_actual_tokens": total_actual_tokens,
        "total_query_tokens": total_query_tokens,
        "position_count": len(positions),
        "position_min": min(positions) if positions else None,
        "position_max": max(positions) if positions else None,
        "positions_with_wrong_multiplicity": len(bad_position_counts),
        "position_multiplicity_expected": requested_batch,
        "single_forward": len(snapshots) == 1,
        "chunk_actual_tokens": [
            int(snapshot["num_actual_tokens"]) for snapshot in snapshots
        ],
        "chunk_actual_batch_sizes": [
            int(snapshot["actual_batch_size"]) for snapshot in snapshots
        ],
        "chunk_query_len_min": [
            min(snapshot["query_lens"], default=0) for snapshot in snapshots
        ],
        "chunk_query_len_max": [
            max(snapshot["query_lens"], default=0) for snapshot in snapshots
        ],
    }


def install_instrumentation(
    requested_batch: int,
    target_sequence_length: int,
    phase: str,
    selected: str,
    layer_index: int,
    model_type: str,
    logical_operator: str | None = None,
) -> list[str]:
    import torch

    if model_type == "qwen2_moe":
        from vllm.model_executor.models.qwen2_moe import (
            Qwen2MoeForCausalLM,
            Qwen2MoeAttention,
            Qwen2MoeModel,
            Qwen2MoeSparseMoeBlock,
        )
        model_cls = Qwen2MoeModel
        causal_cls = Qwen2MoeForCausalLM
        module_cls = Qwen2MoeAttention if selected == "attention" else Qwen2MoeSparseMoeBlock
    elif model_type == "qwen2":
        from vllm.model_executor.models.qwen2 import (
            Qwen2Attention,
            Qwen2ForCausalLM,
            Qwen2MLP,
            Qwen2Model,
        )
        if logical_operator is None and selected not in {"attention", "mlp"}:
            raise RuntimeError(f"Module {selected} is only supported for MoE models")
        model_cls = Qwen2Model
        causal_cls = Qwen2ForCausalLM
        module_cls = Qwen2Attention if selected == "attention" else Qwen2MLP
    else:
        from vllm.model_executor.models.llama import (
            LlamaAttention,
            LlamaForCausalLM,
            LlamaMLP,
            LlamaModel,
        )
        if logical_operator is None and selected not in {"attention", "mlp"}:
            raise RuntimeError(f"Module {selected} is only supported for MoE models")
        model_cls = LlamaModel
        causal_cls = LlamaForCausalLM
        module_cls = LlamaAttention if selected == "attention" else LlamaMLP

    original_model = model_cls.forward
    lm_head_target = logical_operator == "lm_head"

    @functools.wraps(original_model)
    def model_forward(self, *args, **kwargs):
        global TARGET_ACTIVE
        target = False
        phase_token = None
        if TARGET_ARMED:
            snapshot = inspect_forward(args, kwargs)
            STATE["armed_forward_diagnostics"].append(summarize_snapshot(snapshot))
            STATE["armed_forward_diagnostics"] = STATE["armed_forward_diagnostics"][-16:]
            target = phase == "prefill" or is_exact_decode_target(
                snapshot, requested_batch, target_sequence_length
            )
            if target:
                if phase == "decode" and STATE["target_seen"]:
                    raise RuntimeError("More than one strict target forward was observed")
                if phase == "decode" and not lm_head_target:
                    torch.cuda.synchronize()
                    profiler(True)
                STATE["target_seen"] += 1
                STATE["target_forward"] = snapshot
                STATE["target_forwards"].append(snapshot)
                if lm_head_target:
                    STATE["pending_lm_head_target"] = True
                else:
                    TARGET_ACTIVE = True
                    phase_token = set_phase(phase)
                    torch.cuda.nvtx.range_push(
                        f"ncu_strict_target_{phase}"
                    )
        try:
            return original_model(self, *args, **kwargs)
        finally:
            if target and not lm_head_target:
                torch.cuda.nvtx.range_pop()
                TARGET_ACTIVE = False
                if phase_token is not None:
                    reset_phase(phase_token)
                if phase == "decode":
                    torch.cuda.synchronize()
                    profiler(False)

    model_cls.forward = model_forward
    patched = [f"{model_cls.__name__}:strict_metadata_validated_target"]

    if logical_operator is not None:
        def logical_range_seen(operator: str, actual_layer: int) -> None:
            if operator == logical_operator and actual_layer == layer_index:
                STATE["module_range_count"] += 1

        patched.extend(install_logical_operator_ranges(
            range_prefix="ncu_logical",
            selected_operator=logical_operator,
            selected_layer=layer_index,
            active_predicate=lambda: TARGET_ACTIVE,
            range_callback=logical_range_seen,
        ))
        patched.append(
            f"logical_operator:{phase}:{logical_operator}:layer{layer_index}"
        )
        if lm_head_target:
            original_compute_logits = causal_cls.compute_logits

            @functools.wraps(original_compute_logits)
            def compute_logits(self, *args, **kwargs):
                global TARGET_ACTIVE
                if not STATE["pending_lm_head_target"]:
                    return original_compute_logits(self, *args, **kwargs)
                phase_token = None
                profiler_started = False
                try:
                    if phase == "decode":
                        torch.cuda.synchronize()
                        profiler(True)
                        profiler_started = True
                    TARGET_ACTIVE = True
                    phase_token = set_phase(phase)
                    torch.cuda.nvtx.range_push(
                        f"ncu_strict_target_{phase}"
                    )
                    return original_compute_logits(self, *args, **kwargs)
                finally:
                    torch.cuda.nvtx.range_pop()
                    TARGET_ACTIVE = False
                    STATE["pending_lm_head_target"] = False
                    if phase_token is not None:
                        reset_phase(phase_token)
                    if profiler_started:
                        torch.cuda.synchronize()
                        profiler(False)

            causal_cls.compute_logits = compute_logits
            patched.append(
                f"{causal_cls.__name__}:strict_{phase}_lm_head"
            )
        return patched

    cls = module_cls
    original_init = cls.__init__

    @functools.wraps(original_init)
    def module_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._ncu_strict_module_prefix = str(kwargs.get("prefix", ""))

    cls.__init__ = module_init
    original_module = cls.forward

    @functools.wraps(original_module)
    def module_forward(self, *args, **kwargs):
        prefix = getattr(self, "_ncu_strict_module_prefix", "")
        if not TARGET_ACTIVE or f"layers.{layer_index}." not in prefix:
            return original_module(self, *args, **kwargs)
        range_name = (
            f"ncu_strict_{selected}"
            if phase == "decode"
            else f"ncu_strict_prefill_{selected}"
        )
        STATE["module_range_count"] += 1
        torch.cuda.nvtx.range_push(range_name)
        try:
            return original_module(self, *args, **kwargs)
        finally:
            torch.cuda.nvtx.range_pop()

    @functools.wraps(original_module)
    def qwen2_moe_block_forward(self, hidden_states):
        prefix = getattr(self, "_ncu_strict_module_prefix", "")
        if not TARGET_ACTIVE or f"layers.{layer_index}." not in prefix:
            return original_module(self, hidden_states)
        orig_shape = hidden_states.shape
        hidden_dim = hidden_states.shape[-1]
        flattened = hidden_states.view(-1, hidden_dim)
        if selected == "router":
            range_name = (
                "ncu_strict_router"
                if phase == "decode"
                else "ncu_strict_prefill_router"
            )
            STATE["module_range_count"] += 1
            torch.cuda.nvtx.range_push(range_name)
            try:
                router_logits, _ = self.gate(flattened)
            finally:
                torch.cuda.nvtx.range_pop()
            final_hidden_states = self.experts(
                hidden_states=flattened,
                router_logits=router_logits,
            )
            return final_hidden_states.view(orig_shape)
        if selected in {"moe", "shared_mlp"}:
            router_logits, _ = self.gate(flattened)
            range_name = (
                f"ncu_strict_{selected}"
                if phase == "decode"
                else f"ncu_strict_prefill_{selected}"
            )
            STATE["module_range_count"] += 1
            torch.cuda.nvtx.range_push(range_name)
            try:
                final_hidden_states = self.experts(
                    hidden_states=flattened,
                    router_logits=router_logits,
                )
            finally:
                torch.cuda.nvtx.range_pop()
            return final_hidden_states.view(orig_shape)
        return module_forward(self, hidden_states)

    if model_type == "qwen2_moe" and selected in {"router", "moe", "shared_mlp"}:
        cls.forward = qwen2_moe_block_forward
    else:
        cls.forward = module_forward
    patched.append(
        f"{cls.__name__}:ncu_strict_{phase}_{selected}:layer{layer_index}"
    )
    return patched


def unique_prompts(tokenizer: Any, batch_size: int, input_len: int) -> list[list[int]]:
    seed = "The quick brown fox jumps over the lazy dog. Strict NCU phase profiling. "
    seed_ids = tokenizer.encode(seed, add_special_tokens=False)
    if not seed_ids:
        seed_ids = [tokenizer.eos_token_id or 0]
    base = (seed_ids * (input_len // len(seed_ids) + 1))[:input_len]
    vocab_size = int(getattr(tokenizer, "vocab_size", 0) or len(tokenizer))
    special = set(int(value) for value in tokenizer.all_special_ids)
    markers = [
        token for token in range(vocab_size)
        if token not in special and token != base[0]
    ][:batch_size]
    if len(markers) != batch_size:
        raise RuntimeError("Tokenizer does not have enough unique non-special token IDs")
    output = []
    for marker in markers:
        prompt = list(base)
        prompt[0] = marker
        output.append(prompt)
    return output


def prompt_objects(prompts: list[list[int]]) -> list[dict[str, list[int]]]:
    return [{"prompt_token_ids": list(prompt)} for prompt in prompts]


def output_token_ids(outputs: list[Any]) -> list[list[int]]:
    return [list(item.outputs[0].token_ids) for item in outputs]


def write_result(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> int:
    args = parse_args()
    model_config = json.loads((args.model / "config.json").read_text(encoding="utf-8"))
    model_type = str(model_config.get("model_type", ""))
    if args.phase == "decode" and args.prior_decode_tokens < 1:
        raise SystemExit("prior-decode-tokens must be at least 1")
    target_sequence_length = (
        args.context_len + args.prior_decode_tokens
        if args.phase == "decode"
        else args.context_len
    )
    target_prefix_length = target_sequence_length - 1
    if target_sequence_length + 1 > args.max_model_len:
        raise SystemExit("target sequence plus sampled token exceeds max_model_len")
    if args.max_num_batched_tokens < args.batch_size:
        raise SystemExit("max-num-batched-tokens must be at least batch-size")

    result: dict[str, Any] = {
        "status": "running",
        "design": (
            "strict_phase_logical_operator_v1"
            if args.logical_operator
            else "strict_phase_modules_v1"
        ),
        "model": str(args.model.resolve()),
        "phase": args.phase,
        "phase_scope": (
            "complete_cold_prompt_prefill_all_chunks"
            if args.phase == "prefill"
            else "one_exact_synchronized_decode_forward"
        ),
        "batch_size": args.batch_size,
        "context_len": args.context_len,
        "prior_decode_tokens": args.prior_decode_tokens,
        "target_prefix_length": target_prefix_length,
        "target_sequence_length": target_sequence_length,
        "profiled_output_token_index": (
            args.prior_decode_tokens + 1 if args.phase == "decode" else 1
        ),
        "module": args.module,
        "logical_operator": args.logical_operator,
        "layer_index": args.layer_index,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "enable_prefix_caching": True,
        "unique_prefixes": True,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    }
    try:
        patched = install_instrumentation(
            args.batch_size,
            target_sequence_length,
            args.phase,
            args.logical_operator or args.module,
            args.layer_index,
            model_type,
            args.logical_operator,
        )
        import torch
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        model = args.model.resolve()
        tokenizer = AutoTokenizer.from_pretrained(
            model, trust_remote_code=True, local_files_only=True
        )
        prompts = unique_prompts(tokenizer, args.batch_size, args.context_len)
        llm = LLM(
            model=str(model),
            dtype=args.dtype,
            max_model_len=args.max_model_len,
            max_num_batched_tokens=args.max_num_batched_tokens,
            gpu_memory_utilization=args.gpu_memory_utilization,
            trust_remote_code=True,
            enable_prefix_caching=True,
            max_num_seqs=args.batch_size,
            enforce_eager=True,
            async_scheduling=False,
        )

        global TARGET_ARMED
        if args.phase == "prefill":
            # A fresh engine plus exact position coverage proves this is a cold
            # full-prompt prefill. Prefix caching remains enabled so Prefill and
            # Decode use the same engine configuration.
            profiler_started = False
            TARGET_ARMED = True
            try:
                torch.cuda.synchronize()
                profiler(True)
                profiler_started = True
                target_outputs = llm.generate(
                    prompt_objects(prompts),
                    SamplingParams(max_tokens=1, temperature=0.0, ignore_eos=True),
                    use_tqdm=False,
                )
                torch.cuda.synchronize()
            finally:
                TARGET_ARMED = False
                if profiler_started:
                    profiler(False)

            generated = output_token_ids(target_outputs)
            if any(len(tokens) != 1 for tokens in generated):
                raise RuntimeError("Prefill did not produce one token per request")
            validation = validate_prefill_targets(
                STATE["target_forwards"], args.batch_size, args.context_len
            )
            if not validation["passed"]:
                raise RuntimeError(
                    "Strict prefill validation failed: "
                    + "; ".join(validation["failures"])
                )
            # vLLM may split a large cold prefill into multiple scheduler
            # forwards even when every request fits in one prompt chunk.  Each
            # forward has its own compute_logits()/LM Head invocation, so all
            # selected operators, including LM Head, must produce one range per
            # validated forward.
            expected_module_ranges = validation["forward_count"]
            if STATE["module_range_count"] != expected_module_ranges:
                raise RuntimeError(
                    "Selected module range count does not equal prefill forward count: "
                    f"{STATE['module_range_count']} != {expected_module_ranges}"
                )
            result.update({
                "status": "completed",
                "instrumentation": patched,
                "target_validation_passed": True,
                "prefill_validation": validation,
                "target_forward": (
                    STATE["target_forward"] if validation["single_forward"] else None
                ),
                "target_forwards": STATE["target_forwards"],
                "module_range_count": STATE["module_range_count"],
                "cache_prime_bridge_mismatches": 0,
                "target_bridge_mismatches": 0,
                "armed_forward_diagnostics": STATE["armed_forward_diagnostics"],
            })
        else:
            history_outputs = llm.generate(
                prompt_objects(prompts),
                SamplingParams(
                    max_tokens=args.prior_decode_tokens,
                    temperature=0.0,
                    ignore_eos=True,
                ),
                use_tqdm=False,
            )
            histories = output_token_ids(history_outputs)
            if any(len(tokens) != args.prior_decode_tokens for tokens in histories):
                raise RuntimeError(
                    "Not every request generated the requested history length"
                )

            replay_prefixes = [
                prompt + generated[: args.prior_decode_tokens - 1]
                for prompt, generated in zip(prompts, histories)
            ]
            if any(len(prefix) != target_prefix_length for prefix in replay_prefixes):
                raise RuntimeError("Replay prefix length construction failed")
            expected_bridge_tokens = [
                generated[args.prior_decode_tokens - 1] for generated in histories
            ]

            prime_outputs = llm.generate(
                prompt_objects(replay_prefixes),
                SamplingParams(max_tokens=1, temperature=0.0, ignore_eos=True),
                use_tqdm=False,
            )
            prime_tokens = output_token_ids(prime_outputs)
            prime_mismatches = sum(
                not tokens or tokens[0] != expected
                for tokens, expected in zip(prime_tokens, expected_bridge_tokens)
            )
            if prime_mismatches:
                raise RuntimeError(
                    f"Cache-prime deterministic bridge mismatch: {prime_mismatches}"
                )

            TARGET_ARMED = True
            try:
                target_outputs = llm.generate(
                    prompt_objects(replay_prefixes),
                    SamplingParams(max_tokens=2, temperature=0.0, ignore_eos=True),
                    use_tqdm=False,
                )
            finally:
                TARGET_ARMED = False
            torch.cuda.synchronize()

            target_tokens = output_token_ids(target_outputs)
            bridge_mismatches = sum(
                len(tokens) != 2 or tokens[0] != expected
                for tokens, expected in zip(target_tokens, expected_bridge_tokens)
            )
            if bridge_mismatches:
                raise RuntimeError(
                    f"Target replay deterministic bridge mismatch: {bridge_mismatches}"
                )
            if STATE["target_seen"] != 1 or STATE["target_forward"] is None:
                raise RuntimeError(
                    "No exact full-batch target forward observed; see armed diagnostics"
                )
            if STATE["module_range_count"] != 1:
                raise RuntimeError(
                    "Strict decode must profile exactly one selected module range"
                )

            result.update({
                "status": "completed",
                "instrumentation": patched,
                "history_generated_tokens": sum(map(len, histories)),
                "cache_prime_bridge_mismatches": prime_mismatches,
                "target_bridge_mismatches": bridge_mismatches,
                "target_validation_passed": True,
                "target_forward": STATE["target_forward"],
                "target_forwards": STATE["target_forwards"],
                "module_range_count": STATE["module_range_count"],
                "armed_forward_diagnostics": STATE["armed_forward_diagnostics"],
            })

        write_result(args.json_out, result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return 0
    except Exception as error:
        result.update({
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
            "target_validation_passed": False,
            "target_seen": STATE["target_seen"],
            "target_forward": STATE["target_forward"],
            "target_forwards": STATE["target_forwards"],
            "module_range_count": STATE["module_range_count"],
            "armed_forward_diagnostics": STATE["armed_forward_diagnostics"],
        })
        write_result(args.json_out, result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
