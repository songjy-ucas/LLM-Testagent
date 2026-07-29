"""Deterministic static analysis for vLLM-style model source files.

The report intentionally describes the model's Python-level structure and
semantic operators.  It does not claim that a source-level operator maps to one
fixed CUDA kernel; that mapping remains a runtime profiling question.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


CONFIG_KEYS = (
    "architectures",
    "model_type",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "hidden_act",
    "rms_norm_eps",
    "vocab_size",
    "max_position_embeddings",
    "torch_dtype",
)


@dataclass(frozen=True)
class ModelSourceAnalysisResult:
    result_dir: Path
    report_path: Path
    operator_csv_path: Path
    structure_json_path: Path
    manifest_path: Path
    source_path: Path
    class_count: int
    operator_count: int


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _call_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    if isinstance(node, ast.Subscript):
        return _call_name(node.value)
    return ""


def _self_attributes(target: ast.AST) -> list[str]:
    if (
        isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id == "self"
    ):
        return [target.attr]
    if isinstance(target, (ast.Tuple, ast.List)):
        result: list[str] = []
        for item in target.elts:
            result.extend(_self_attributes(item))
        return result
    return []


def _safe_unparse(node: ast.AST, *, max_chars: int = 180) -> str:
    try:
        text = ast.unparse(node)
    except (AttributeError, ValueError):
        return ""
    text = " ".join(text.split())
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


def _operator_category(constructor: str, attribute: str, call: str = "") -> str:
    text = " ".join((constructor, attribute, call)).lower()
    constructor_lower = constructor.lower()
    attribute_lower = attribute.lower()
    call_lower = call.lower()
    if "ppmissinglayer" in constructor_lower:
        return "流水线占位层"
    if any(token in text for token in ("rmsnorm", "layernorm", "norm")):
        return "归一化"
    if call and any(
        call_lower.endswith(f".{token}")
        for token in ("split", "reshape", "view", "transpose")
    ):
        return "张量变换"
    if (
        attribute_lower in {"attn", "self_attn"}
        or "attention" in constructor_lower
        or constructor_lower == "attn_cls"
        or call_lower == "self.attn"
    ):
        return "注意力"
    if attribute_lower == "mlp" or constructor_lower.endswith("mlp"):
        return "MLP 模块"
    if attribute_lower == "layers" and "make_layers" in constructor_lower:
        return "Decoder 层堆叠"
    if attribute_lower == "model" and (
        "model" in constructor_lower or "_init_model" in constructor_lower
    ):
        return "模型主干"
    if any(token in text for token in ("qkv", "linear", "proj", "lm_head")):
        return "线性层 / GEMM"
    if any(token in text for token in ("attention", ".attn", "paged_attn")):
        return "注意力"
    if any(token in text for token in ("rotary", "rope")):
        return "位置编码"
    if any(token in text for token in ("silu", "gelu", "relu", "activation", "act_fn")):
        return "激活 / 逐元素"
    if any(token in text for token in ("embedding", "embed_tokens", "vocabparallel")):
        return "词嵌入"
    if any(token in text for token in ("sampler", "sampling")):
        return "采样"
    if any(token in text for token in ("logits", "logits_processor")):
        return "Logits 处理"
    if any(token in text for token in ("all_reduce", "all_gather", "reduce_scatter")):
        return "张量并行通信"
    if any(token in text for token in ("split", "reshape", "view", "transpose")):
        return "张量变换"
    return "框架模块 / 其他"


def _operator_semantics(category: str, constructor: str, attribute: str) -> tuple[str, str]:
    name = constructor or attribute
    if category == "线性层 / GEMM":
        if "qkv" in f"{constructor} {attribute}".lower():
            semantic = "Q/K/V 投影：计算 X·Wᵀ，然后将输出拆分为 Query、Key 和 Value。"
        elif "gate_up" in f"{constructor} {attribute}".lower():
            semantic = "合并的 MLP Gate/Up 投影：在同一权重布局中完成两路线性变换。"
        elif "down" in attribute.lower():
            semantic = "MLP Down 投影：将中间层维度映射回隐藏层维度。"
        elif "o_proj" in attribute.lower():
            semantic = "Attention 输出投影：将注意力结果映射回隐藏层维度。"
        else:
            semantic = "稠密线性变换 X·Wᵀ，可选择附加 Bias。"
        runtime = (
            "非量化 CUDA 场景通常分派到 cuBLAS/cuBLASLt GEMM/GEMV；"
            "具体 Kernel 取决于 M/N/K、数据类型、布局、TP 和 Workspace。"
        )
    elif category == "注意力":
        semantic = "对 Q/K/V 执行因果注意力计算，包含运行时 KV Cache 路径。"
        runtime = (
            "由后端选择 Flash/Paged Attention Kernel；Prefill 与 Decode "
            "可能使用不同实现。"
        )
    elif category == "归一化":
        semantic = "对隐藏状态进行归一化，并可能与残差加法融合。"
        runtime = "可能对应自定义或融合的归一化/逐元素 CUDA Kernel。"
    elif category == "位置编码":
        semantic = "对 Query/Key 张量应用旋转位置编码（RoPE）。"
        runtime = "由 RoPE 实现选择自定义或融合的逐元素 CUDA Kernel。"
    elif category == "激活 / 逐元素":
        semantic = "执行配置的激活函数，并可包含门控逐元素乘法。"
        runtime = "对应逐元素或融合激活 CUDA Kernel。"
    elif category == "词嵌入":
        semantic = "将输入 Token ID 映射为隐藏状态向量。"
        runtime = "对应 Embedding Gather，并可能包含张量并行通信 Kernel。"
    elif category == "采样":
        semantic = "从处理后的 Logits 中选择输出 Token ID。"
        runtime = "可能包含归约、排序、概率计算和随机采样 Kernel。"
    elif category == "Logits 处理":
        semantic = "将隐藏状态转换为 Logits，并执行解码阶段的变换。"
        runtime = "可能包含 GEMM、逐元素以及归约 CUDA Kernel。"
    elif category == "张量并行通信":
        semantic = "在不同张量并行 Rank 之间交换局部张量。"
        runtime = "通常对应 NCCL 或平台集合通信 Kernel。"
    elif category == "张量变换":
        semantic = "改变张量视图、布局或拆分逻辑输出。"
        runtime = "可能只是元数据操作，也可能启动复制/转置 Kernel。"
    elif category == "MLP 模块":
        semantic = "Transformer 前馈模块，由 Gate/Up 投影、激活和 Down 投影组成。"
        runtime = "展开后包含 GEMM 和融合/逐元素激活 Kernel。"
    elif category == "Decoder 层堆叠":
        semantic = "按照模型配置的层数重复构造 Decoder Layer。"
        runtime = "展开后包含各层的注意力、归一化、MLP 和通信 Kernel。"
    elif category == "模型主干":
        semantic = "由因果语言模型封装层调用的 Decoder-only 模型主干。"
        runtime = "展开后包含词嵌入、重复 Decoder Layer 和最终归一化。"
    elif category == "流水线占位层":
        semantic = "当当前流水线 Rank 不持有真实层时使用的占位模块。"
        runtime = "在占位 Rank 上不属于实际模型算术算子。"
    else:
        semantic = f"由 `{name}` 表示的框架模块或辅助逻辑。"
        runtime = "需要继续分析被引用实现及运行时后端才能确定。"
    return semantic, runtime


class _ForwardCallVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def visit_Call(self, node: ast.Call) -> None:
        name = _call_name(node.func)
        if name.startswith("self.") or name == "layer" or (
            isinstance(node.func, ast.Attribute)
            and node.func.attr in {"split", "reshape", "view", "transpose"}
        ):
            self.calls.append({
                "call": name,
                "line": node.lineno,
                "expression": _safe_unparse(node),
            })
        self.generic_visit(node)


def _module_assignments(
    class_node: ast.ClassDef,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for method in (
        item for item in class_node.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
    ):
        for node in ast.walk(method):
            value: ast.AST | None = None
            targets: Iterable[ast.AST] = ()
            if isinstance(node, ast.Assign):
                value = node.value
                targets = node.targets
            elif isinstance(node, ast.AnnAssign):
                value = node.value
                targets = (node.target,)
            if not isinstance(value, ast.Call):
                continue
            attributes: list[str] = []
            for target in targets:
                attributes.extend(_self_attributes(target))
            if not attributes:
                continue
            constructor = _call_name(value.func)
            if constructor in {
                "bool",
                "dict",
                "float",
                "getattr",
                "int",
                "len",
                "list",
                "max",
                "min",
                "set",
                "str",
                "tuple",
            }:
                continue
            arguments = [_safe_unparse(arg) for arg in value.args]
            arguments.extend(
                f"{keyword.arg}={_safe_unparse(keyword.value)}"
                for keyword in value.keywords
                if keyword.arg
            )
            for attribute in attributes:
                if attribute in {"start_layer", "end_layer"}:
                    continue
                if attribute.startswith("make_empty_"):
                    continue
                if constructor.startswith(f"self.{attribute}."):
                    continue
                category = _operator_category(constructor, attribute)
                semantic, runtime = _operator_semantics(
                    category, constructor, attribute
                )
                rows.append({
                    "class_name": class_node.name,
                    "method": method.name,
                    "attribute": attribute,
                    "constructor": constructor,
                    "category": category,
                    "arguments": ", ".join(filter(None, arguments)),
                    "line": node.lineno,
                    "semantic": semantic,
                    "possible_runtime_implementation": runtime,
                    "evidence": f"{class_node.name}.{method.name}:{node.lineno}",
                })
    return sorted(rows, key=lambda row: (row["line"], row["attribute"]))


def _class_summaries(tree: ast.Module) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        methods = [
            item for item in node.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        execution_calls: list[dict[str, Any]] = []
        for method in methods:
            if method.name not in {"forward", "compute_logits", "sample"}:
                continue
            visitor = _ForwardCallVisitor()
            visitor.visit(method)
            execution_calls.extend(
                {**call, "method": method.name}
                for call in visitor.calls
            )
        summaries.append({
            "name": node.name,
            "bases": [_safe_unparse(base) for base in node.bases],
            "line": node.lineno,
            "end_line": getattr(node, "end_lineno", node.lineno),
            "methods": [method.name for method in methods],
            "modules": _module_assignments(node),
            "forward_calls": [
                call for call in execution_calls if call["method"] == "forward"
            ],
            "execution_calls": execution_calls,
        })
    return summaries


def _functional_operator_rows(classes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    assigned = {
        (item["class_name"], f"self.{item['attribute']}")
        for current in classes
        for item in current["modules"]
    }
    for current in classes:
        for call in current["execution_calls"]:
            call_name = str(call["call"])
            base = ".".join(call_name.split(".")[:2])
            if (current["name"], base) in assigned:
                continue
            category = _operator_category("", "", call_name)
            if category == "框架模块 / 其他":
                continue
            semantic, runtime = _operator_semantics(category, call_name, call_name)
            rows.append({
                "class_name": current["name"],
                "method": str(call["method"]),
                "attribute": call_name,
                "constructor": "",
                "category": category,
                "arguments": str(call["expression"]),
                "line": int(call["line"]),
                "semantic": semantic,
                "possible_runtime_implementation": runtime,
                "evidence": (
                    f"{current['name']}.{call['method']}:{call['line']}"
                ),
            })
    return rows


def _load_config(config_path: Path | None) -> tuple[Path | None, dict[str, Any]]:
    if config_path is None:
        return None, {}
    resolved = config_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"model config does not exist: {resolved}")
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    return resolved, {
        key: payload[key]
        for key in CONFIG_KEYS
        if key in payload
    }


def _slug(value: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9._-]+", "-", value).strip("-._")
    return normalized.lower() or "model"


def _mermaid(classes: list[dict[str, Any]]) -> list[str]:
    lines = ["```mermaid", "flowchart TD"]
    seen: set[tuple[str, str, str]] = set()
    for current in classes:
        if not current["modules"]:
            continue
        parent_id = re.sub(r"\W+", "_", current["name"])
        lines.append(f'  {parent_id}["{current["name"]}"]')
        for index, module in enumerate(current["modules"]):
            child_id = f"{parent_id}_{index}"
            label = f"{module['attribute']}: {module['constructor'] or '动态模块'}"
            edge = (parent_id, child_id, label)
            if edge in seen:
                continue
            seen.add(edge)
            lines.append(f'  {child_id}["{label}"]')
            lines.append(f"  {parent_id} --> {child_id}")
    lines.append("```")
    return lines


def _architecture_overview(
    config: dict[str, Any],
    classes: list[dict[str, Any]],
) -> list[str]:
    if not any("llama" in str(item["name"]).lower() for item in classes):
        return []
    layer_count = config.get("num_hidden_layers", "L")
    return [
        "### Llama 模型级框架",
        "",
        "```mermaid",
        "flowchart LR",
        '  IDs["输入 Token ID"] --> EMB["VocabParallelEmbedding 词嵌入"]',
        f'  EMB --> DEC["LlamaDecoderLayer × {layer_count}"]',
        '  DEC --> NORM["最终 RMSNorm"]',
        '  NORM --> HEAD["ParallelLMHead / LogitsProcessor"]',
        '  HEAD --> LOGITS["输出 Logits"]',
        '  DEC -. 每层 .-> ATTN["RMSNorm → QKV 投影 → RoPE → Attention/KV Cache → O 投影"]',
        '  DEC -. 每层 .-> MLP["RMSNorm → Gate/Up 投影 → SiLUAndMul → Down 投影"]',
        "```",
        "",
    ]


def _shape_section(config: dict[str, Any], classes: list[dict[str, Any]]) -> list[str]:
    class_names = {str(item["name"]).lower() for item in classes}
    is_llama = any("llama" in name for name in class_names)
    if not is_llama:
        return [
            "## Shape 相关的运行时分派",
            "",
            "线性算子的计算语义保持不变，但展平后的 Token 维度 `M` 会随调度器输出、"
            "Batch Size 和阶段而变化，因此无法通过静态分析确定具体 CUDA 实现。",
        ]
    hidden = config.get("hidden_size", "H")
    intermediate = config.get("intermediate_size", "I")
    heads = config.get("num_attention_heads", "A")
    kv_heads = config.get("num_key_value_heads", "KV")
    head_dim = config.get("head_dim")
    if head_dim is None and isinstance(hidden, int) and isinstance(heads, int) and heads:
        head_dim = hidden // heads
    head_dim = head_dim or "D"
    q_width = hidden
    kv_width: int | str
    if isinstance(kv_heads, int) and isinstance(head_dim, int):
        kv_width = kv_heads * head_dim
    else:
        kv_width = "KV×D"
    if isinstance(q_width, int) and isinstance(kv_width, int):
        qkv_width: int | str = q_width + 2 * kv_width
    else:
        qkv_width = "H+2×KV×D"
    return [
        "## Llama 算子理论 Shape",
        "",
        "`T` 表示当前 Forward 处理的展平 Token 数量，它是运行时变量。"
        "Decode 阶段通常近似为活跃序列数量；Prefill 阶段则是调度器本轮安排的 "
        "Prompt/Chunk Token 数量。",
        "",
        "| 逻辑算子 | Shape 模板（TP=1） | 固定量与动态量 |",
        "|---|---|---|",
        f"| QKV 投影 | `[T,{hidden}] × [{hidden},{qkv_width}] → [T,{qkv_width}]` | `T` 动态；模型宽度固定 |",
        f"| Attention 输出投影 | `[T,{hidden}] × [{hidden},{hidden}] → [T,{hidden}]` | `T` 动态 |",
        f"| Gate/Up 投影 | `[T,{hidden}] × [{hidden},{2 * intermediate if isinstance(intermediate, int) else '2×I'}]` | `T` 动态 |",
        f"| MLP Down 投影 | `[T,{intermediate}] × [{intermediate},{hidden}] → [T,{hidden}]` | `T` 动态 |",
        f"| Attention Head | Q Head={heads}，KV Head={kv_heads}，Head Dim={head_dim} | 由配置固定 |",
        "",
        "张量并行会按 Rank 切分部分固定维度，并可能引入集合通信。只要 `T`、数据类型、"
        "布局、对齐或 Workspace 发生变化，cuBLASLt 或其他后端就可能选择不同的 GEMM Kernel。",
    ]


def _render_report(
    *,
    source_path: Path,
    source_hash: str,
    config_path: Path | None,
    config: dict[str, Any],
    classes: list[dict[str, Any]],
    operators: list[dict[str, Any]],
) -> str:
    lines = [
        f"# 模型源码静态分析：{source_path.name}",
        "",
        "## 分析范围与证据",
        "",
        f"- 源码：`{source_path}`",
        f"- 源码 SHA256：`{source_hash}`",
        f"- 模型配置：`{config_path}`" if config_path else "- 模型配置：未提供",
        f"- 解析到的类数量：{len(classes)}",
        f"- 算子/模块记录数量：{len(operators)}",
        "",
        "> 本报告属于源码级理论分析，用于识别模型结构、语义算子和 Shape 模板；"
        "不代表已经确定具体 CUDA Kernel，也不包含实测耗时。运行时 Kernel 证据仍需"
        "单独使用 NSYS/NCU 获取。",
        "",
    ]
    if config:
        lines.extend([
            "## 模型配置",
            "",
            "| 配置项 | 数值 |",
            "|---|---|",
        ])
        for key, value in config.items():
            lines.append(f"| `{key}` | `{json.dumps(value, ensure_ascii=False)}` |")
        lines.append("")
    lines.extend([
        "## 模型结构框架",
        "",
        *_architecture_overview(config, classes),
        "### 源码类组成关系",
        "",
        *_mermaid(classes),
        "",
    ])
    for current in classes:
        if not current["modules"] and not current["forward_calls"]:
            continue
        bases = ", ".join(current["bases"]) or "object"
        lines.extend([
            f"### {current['name']}",
            "",
            f"- 定义位置：第 {current['line']}–{current['end_line']} 行；基类：`{bases}`",
        ])
        if current["modules"]:
            lines.append("- 组成模块：")
            for module in current["modules"]:
                lines.append(
                    f"  - `{module['attribute']}` → `{module['constructor'] or '动态模块'}` "
                    f"（{module['category']}），第 {module['line']} 行"
                )
        by_method: dict[str, list[dict[str, Any]]] = {}
        for call in current["execution_calls"]:
            by_method.setdefault(str(call["method"]), []).append(call)
        for method, calls in by_method.items():
            ordered_calls = " → ".join(f"`{call['call']}`" for call in calls)
            lines.append(f"- `{method}` 调用顺序：{ordered_calls}")
        lines.append("")
    lines.extend([
        "## 算子清单",
        "",
        "| 类 / 属性 | 分类 | 源码证据 | 语义作用 | 可能的运行时实现 |",
        "|---|---|---|---|---|",
    ])
    for row in operators:
        identity = f"{row['class_name']}.{row['attribute']}"
        semantic = str(row["semantic"]).replace("|", "\\|")
        runtime = str(row["possible_runtime_implementation"]).replace("|", "\\|")
        lines.append(
            f"| `{identity}` | {row['category']} | `{row['evidence']}` | "
            f"{semantic} | {runtime} |"
        )
    lines.extend(["", *_shape_section(config, classes), ""])
    lines.extend([
        "## 分析边界",
        "",
        "- Python 源码与 `config.json` 决定逻辑架构、固定模型维度和理论算子 Shape。",
        "- 运行时 Batch/序列调度决定动态张量 Shape。",
        "- vLLM、PyTorch 及后端分派共同决定算子融合方式和具体 CUDA Kernel。",
        "- 因此不能假设某个 Shape 下由 NSYS 观察到的 Candidate 一定存在于另一个 Shape；"
        "执行 NCU 前应先对每个目标场景分别采集。",
        "",
    ])
    return "\n".join(lines)


def analyze_model_source(
    *,
    source_path: Path,
    output_root: Path,
    config_path: Path | None = None,
    model_id: str | None = None,
    timestamp: str | None = None,
) -> ModelSourceAnalysisResult:
    """Parse a Python model implementation and write auditable static reports."""

    source = source_path.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"model source does not exist: {source}")
    if source.suffix != ".py":
        raise ValueError(f"model source must be a Python file: {source}")
    source_text = source.read_text(encoding="utf-8")
    try:
        tree = ast.parse(source_text, filename=str(source))
    except SyntaxError as error:
        raise ValueError(f"cannot parse Python source {source}: {error}") from error

    resolved_config, config = _load_config(config_path)
    classes = _class_summaries(tree)
    component_rows = [
        module
        for current in classes
        for module in current["modules"]
    ]
    operators = [
        row
        for row in component_rows
        if row["category"] not in {
            "框架模块 / 其他",
            "流水线占位层",
        }
    ]
    operators.extend(_functional_operator_rows(classes))
    operators.sort(key=lambda row: (row["line"], row["class_name"], row["attribute"]))

    now = timestamp or datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    label = _slug(model_id or source.stem)
    result_dir = output_root.expanduser().resolve() / f"{label}_{now}"
    result_dir.mkdir(parents=True, exist_ok=False)

    source_hash = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
    structure = {
        "schema_version": 1,
        "analysis_kind": "static_model_source",
        "source_path": str(source),
        "source_sha256": source_hash,
        "config_path": str(resolved_config) if resolved_config else None,
        "model_id": model_id,
        "config": config,
        "classes": classes,
        "operators": operators,
        "limitations": [
            "静态分析不测量 CUDA Kernel 或运行耗时。",
            "运行时张量 Shape、后端分派和融合方式可能随场景变化。",
        ],
    }
    structure_path = result_dir / "model_structure.json"
    structure_path.write_text(
        json.dumps(structure, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    operator_path = result_dir / "operator_catalog.csv"
    fieldnames = [
        "class_name",
        "method",
        "attribute",
        "constructor",
        "category",
        "arguments",
        "line",
        "semantic",
        "possible_runtime_implementation",
        "evidence",
    ]
    with operator_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(operators)

    report_path = result_dir / "model_structure.md"
    report_path.write_text(
        _render_report(
            source_path=source,
            source_hash=source_hash,
            config_path=resolved_config,
            config=config,
            classes=classes,
            operators=operators,
        ),
        encoding="utf-8",
    )
    manifest_path = result_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "analysis_kind": "static_model_source",
                "created_at": datetime.now().astimezone().isoformat(),
                "model_id": model_id,
                "source_path": str(source),
                "source_sha256": source_hash,
                "config_path": str(resolved_config) if resolved_config else None,
                "artifacts": {
                    "report": str(report_path),
                    "structure": str(structure_path),
                    "operators": str(operator_path),
                },
                "class_count": len(classes),
                "operator_count": len(operators),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return ModelSourceAnalysisResult(
        result_dir=result_dir,
        report_path=report_path,
        operator_csv_path=operator_path,
        structure_json_path=structure_path,
        manifest_path=manifest_path,
        source_path=source,
        class_count=len(classes),
        operator_count=len(operators),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model-id")
    args = parser.parse_args(argv)
    result = analyze_model_source(
        source_path=args.source,
        output_root=args.output_root,
        config_path=args.config,
        model_id=args.model_id,
    )
    print(
        json.dumps(
            {
                "result_dir": str(result.result_dir),
                "report": str(result.report_path),
                "operators": str(result.operator_csv_path),
                "structure": str(result.structure_json_path),
                "class_count": result.class_count,
                "operator_count": result.operator_count,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
