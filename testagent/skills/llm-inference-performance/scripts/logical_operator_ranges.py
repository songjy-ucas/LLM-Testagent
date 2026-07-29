#!/usr/bin/env python3
"""Stable logical-operator NVTX ranges for vLLM decoder models.

The ranges describe model call sites rather than concrete CUDA functions.  A
logical operator can therefore select different cuBLASLt/CUTLASS/FlashAttention
kernels for different shapes while retaining one stable identity.
"""

from __future__ import annotations

import contextvars
import functools
import inspect
import re
from typing import Any, Callable


LOGICAL_OPERATORS = (
    "qkv_proj",
    "rotary_embedding",
    "attention",
    "o_proj",
    "gate_up_proj",
    "activation",
    "down_proj",
    "lm_head",
)
CURRENT_PHASE: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "logical_operator_phase", default=None
)

_RANGE_PREFIX = "logical_op"
_SELECTED_OPERATOR: str | None = None
_SELECTED_LAYER: int | None = None
_ACTIVE_PREDICATE: Callable[[], bool] = lambda: True
_RANGE_CALLBACK: Callable[[str, int], None] | None = None


def set_phase(phase: str) -> contextvars.Token[str | None]:
    return CURRENT_PHASE.set(phase)


def reset_phase(token: contextvars.Token[str | None]) -> None:
    CURRENT_PHASE.reset(token)


def current_phase() -> str | None:
    return CURRENT_PHASE.get()


def logical_range_name(
    phase: str,
    logical_operator: str,
    layer_index: int,
    *,
    prefix: str = "logical_op",
) -> str:
    return f"{prefix}_{phase}_{logical_operator}_layer{layer_index}"


def parse_layer_index(prefix: str) -> int:
    match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", prefix)
    return int(match.group(1)) if match else -1


def _wrap_component(
    component: Any,
    *,
    logical_operator: str,
    layer_index: int,
) -> None:
    import torch

    if component is None or getattr(component, "_logical_operator_patched", False):
        return
    original = component.forward

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        phase = CURRENT_PHASE.get()
        selected = (
            phase in {"prefill", "decode"}
            and (_SELECTED_OPERATOR is None or _SELECTED_OPERATOR == logical_operator)
            and (_SELECTED_LAYER is None or _SELECTED_LAYER == layer_index)
            and _ACTIVE_PREDICATE()
        )
        if not selected:
            return original(*args, **kwargs)
        name = logical_range_name(
            str(phase), logical_operator, layer_index, prefix=_RANGE_PREFIX
        )
        if _RANGE_CALLBACK is not None:
            _RANGE_CALLBACK(logical_operator, layer_index)
        torch.cuda.nvtx.range_push(name)
        try:
            return original(*args, **kwargs)
        finally:
            torch.cuda.nvtx.range_pop()

    component.forward = wrapped
    component._logical_operator_patched = True


def _patch_block(
    cls: type[Any],
    components: tuple[tuple[str, str], ...],
) -> bool:
    if getattr(cls, "_logical_operator_init_patched", False):
        return False
    original_init = cls.__init__

    @functools.wraps(original_init)
    def wrapped_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        try:
            bound = inspect.signature(original_init).bind_partial(
                self, *args, **kwargs
            )
            prefix = str(bound.arguments.get("prefix", ""))
        except (TypeError, ValueError):
            prefix = str(kwargs.get("prefix", ""))
        layer_index = parse_layer_index(prefix)
        for attribute, logical_operator in components:
            _wrap_component(
                getattr(self, attribute, None),
                logical_operator=logical_operator,
                layer_index=layer_index,
            )

    cls.__init__ = wrapped_init
    cls._logical_operator_init_patched = True
    return True


def _patch_lm_head(cls: type[Any]) -> bool:
    """Wrap compute_logits because vLLM calls quant_method.apply directly."""

    import torch

    if getattr(cls, "_logical_operator_lm_head_patched", False):
        return False
    original = cls.compute_logits

    @functools.wraps(original)
    def compute_logits(self, *args, **kwargs):
        phase = CURRENT_PHASE.get()
        selected = (
            phase in {"prefill", "decode"}
            and (_SELECTED_OPERATOR is None or _SELECTED_OPERATOR == "lm_head")
            and (_SELECTED_LAYER is None or _SELECTED_LAYER == 0)
            and _ACTIVE_PREDICATE()
        )
        if not selected:
            return original(self, *args, **kwargs)
        name = logical_range_name(
            str(phase), "lm_head", 0, prefix=_RANGE_PREFIX
        )
        if _RANGE_CALLBACK is not None:
            _RANGE_CALLBACK("lm_head", 0)
        torch.cuda.nvtx.range_push(name)
        try:
            return original(self, *args, **kwargs)
        finally:
            torch.cuda.nvtx.range_pop()

    cls.compute_logits = compute_logits
    cls._logical_operator_lm_head_patched = True
    return True


def install_logical_operator_ranges(
    *,
    range_prefix: str = "logical_op",
    selected_operator: str | None = None,
    selected_layer: int | None = None,
    active_predicate: Callable[[], bool] | None = None,
    range_callback: Callable[[str, int], None] | None = None,
) -> list[str]:
    """Patch supported model blocks before the vLLM model is constructed."""

    if selected_operator is not None and selected_operator not in LOGICAL_OPERATORS:
        raise ValueError(f"Unsupported logical operator: {selected_operator}")
    global _RANGE_PREFIX, _SELECTED_OPERATOR, _SELECTED_LAYER
    global _ACTIVE_PREDICATE, _RANGE_CALLBACK
    _RANGE_PREFIX = range_prefix
    _SELECTED_OPERATOR = selected_operator
    _SELECTED_LAYER = selected_layer
    _ACTIVE_PREDICATE = active_predicate or (lambda: True)
    _RANGE_CALLBACK = range_callback

    candidates = (
        (
            "vllm.model_executor.models.llama",
            "LlamaAttention",
            (
                ("qkv_proj", "qkv_proj"),
                ("rotary_emb", "rotary_embedding"),
                ("attn", "attention"),
                ("o_proj", "o_proj"),
            ),
        ),
        (
            "vllm.model_executor.models.llama",
            "LlamaMLP",
            (
                ("gate_up_proj", "gate_up_proj"),
                ("act_fn", "activation"),
                ("down_proj", "down_proj"),
            ),
        ),
        (
            "vllm.model_executor.models.qwen2",
            "Qwen2Attention",
            (
                ("qkv_proj", "qkv_proj"),
                ("rotary_emb", "rotary_embedding"),
                ("attn", "attention"),
                ("o_proj", "o_proj"),
            ),
        ),
        (
            "vllm.model_executor.models.qwen2",
            "Qwen2MLP",
            (
                ("gate_up_proj", "gate_up_proj"),
                ("act_fn", "activation"),
                ("down_proj", "down_proj"),
            ),
        ),
    )
    patched: list[str] = []
    for module_name, class_name, components in candidates:
        try:
            module = __import__(module_name, fromlist=[class_name])
            cls = getattr(module, class_name)
        except (ImportError, AttributeError):
            continue
        if _patch_block(cls, components):
            patched.append(f"{module_name}.{class_name}:logical_operators")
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
        if _patch_lm_head(cls):
            patched.append(f"{module_name}.{class_name}:logical_lm_head")
    return patched
