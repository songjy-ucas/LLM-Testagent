# TestAgent

TestAgent 是一个由 LLM 驱动的本地推理性能测试 Agent。用户通过自然语言说明研究问题；LLM 负责多轮理解、选择 Skill 和制定实验计划，本地安全执行器负责环境预检、命令构造、GPU 采集、结果验证和分析，最后再由 LLM 基于已验证证据解释结果。

```text
用户对话
  → LLM 理解目标、追问必要信息、选择测试层级
  → 本地 guard 校验模型 / GPU / 参数 / Skill 边界
  → 用户确认计划
  → preflight + dry-run
  → 用户确认正式 GPU 实验
  → Skill 采集 + validity gate + 确定性分析
  → LLM 解释已验证结果并提出最小追加实验
```

LLM 不能生成或执行任意 Shell。它只能返回结构化决策；实际命令始终由 `llm-inference-performance` Skill 适配器构造。

## 代码框架结构

```text
TestAgent/
├── README.md                         # 项目说明、运行方法和框架结构
├── pyproject.toml                    # Python 包配置，安装后提供 testagent 命令
├── .gitignore                        # 忽略 runs/results/.env/cache/pycache 等产物
├── PerformanceTestAgent.py           # 学习友好的根目录启动入口
├── LLM_client.py                     # 学习版 OpenAI-compatible Chat Completions 客户端
├── testagent/                        # 正式 Agent Python 包
│   ├── .env                          # 本地 API 配置，已被 .gitignore 忽略
│   ├── __main__.py                   # 支持 python -m testagent
│   ├── cli.py                        # 命令行入口：chat/skills/plan/preview/run/status
│   ├── api.py                        # API 配置读取、.env 加载、Key 隐藏和错误提示
│   ├── reasoning.py                  # LLM 规划和结果解释；支持 Responses 与 Chat JSON fallback
│   ├── chat.py                       # 对话式 Agent 主循环和用户确认门
│   ├── tool_executor.py              # ToolRegistry/ToolExecutor，统一校验并执行 LLM 选择的工具
│   ├── tools.py                      # Agent 可调用的受控本地工具
│   ├── analysis_ui.py                # 包内交互式结果绘图 UI
│   ├── models.py                     # Pydantic 数据模型和本地 guard 校验
│   ├── environment.py                # 本地模型发现、GPU 状态采集和环境快照
│   ├── registry.py                   # Skill 发现，并把计划翻译为确定性命令
│   ├── executor.py                   # preflight/dry-run/execute/validate/analyze 状态机
│   ├── state.py                      # run 状态、事件和错误持久化
│   ├── report.py                     # 根据状态和产物生成本地 Markdown 报告
│   └── skills/
│       └── llm-inference-performance/
│           ├── SKILL.md              # 性能测试 Skill 的边界、阶段选择和安全规则
│           ├── references/           # 实验契约、验证规则、各 profiler 说明
│           └── scripts/              # Agent 内置的确定性采集/分析脚本
├── tests/
│   └── test_framework.py             # 框架、guard、命令生成和 LLM fallback 单元测试
├── runs/                             # 每次 Agent 对话和计划产物，git 忽略
└── results/                          # 正式实验结果，git 忽略
```

### 核心模块职责

- `PerformanceTestAgent.py` 是最简单的启动方式，会把命令行里的自然语言目标转给 `testagent.cli`。
- `LLM_client.py` 是学习版客户端，方便单独理解 `.env`、OpenAI-compatible API 和 JSON 回复解析。
- `testagent/api.py` 会读取 `OPENAI_*` 或 `LLM_*` 配置；`LLM_*` 适合 DeepSeek 这类 Chat Completions 兼容端点。
- `testagent/reasoning.py` 是 LLM 边界：LLM 只返回 `ChatDecision` 或 `RunInterpretation` 这类结构化对象。
- `testagent/chat.py` 是完整对话流程：发现环境、把工具目录交给 LLM、执行工具调用、请求用户确认、解释结果。
- `testagent/tool_executor.py` 是通用工具执行器：LLM 只能选择已注册工具，本地代码统一校验工具名和参数。
- `testagent/tools.py` 是 Agent 可调用的受控工具集合，例如工作区扫描和交互式分析 UI 启动。
- `testagent/analysis_ui.py` 是包内绘图 UI，不再依赖 `week2/code` 下的脚本。
- `testagent/models.py` 是安全核心之一：所有 LLM 草案都会被 Pydantic 和领域规则重新校验。
- `testagent/registry.py` 是安全核心之二：它把合法计划转换成固定命令，LLM 不能自由写 shell。
- `testagent/executor.py` 是执行状态机：负责 `preflight -> dry-run -> execute -> validate -> analyze -> report`。
- `testagent/skills/llm-inference-performance/scripts/` 里是真正运行模型测试、NSYS/NCU profiling、结果验证和分析的脚本。

## Agent 工作流程

```text
用户自然语言目标
  → Agent 发现模型 / GPU / 环境
  → LLM 输出结构化决策：模型、阶段、BS、长度、GPU
  → 本地 guard 校验模型 / GPU / 参数 / Skill 边界
  → 生成 ExperimentPlan
  → 用户确认 dry-run
  → preflight + dry-run
  → 用户确认正式 GPU 实验
  → 执行 smoke / benchmark / profiler
  → validate_results 硬门控
  → analysis 脚本生成 CSV / SVG / Markdown 报告
  → LLM 只基于已验证证据解释结果
```

其中最重要的设计原则是：LLM 负责“理解、规划、解释”，本地代码负责“校验、执行、验证”。只要验证失败，结果就不会进入性能结论。

Agent 是持续终端对话模式：一次 dry-run、正式实验、分析成功或失败后都不会自动退出，
而是把刚刚的 run 路径、计划和状态留在对话历史里，继续等待下一条用户指令。你可以
继续输入“分析刚刚的结果”“解释刚刚为什么失败”“换一个模型再测”等后续任务。

## ReAct 式交互

终端中会显示接近 ReAct 的工作循环：

```text
╭ Thinking ──────────────────────────────────────────────────────────╮
│ Thought: 我需要先确认模型和最小充分测试阶段。                      │
│ Action: ProposePlan[model=Llama-3.2-3B; stages=benchmark]           │
╰────────────────────────────────────────────────────────────────────╯
Agent> 建议先做端到端基线。
╭ Thinking ──────────────────────────────────────────────────────────╮
│ 实验计划                                                           │
│ ...                                                                │
│ Action: PreflightDryRun[20260721_xxx]                              │
╰────────────────────────────────────────────────────────────────────╯
╭ Thinking ──────────────────────────────────────────────────────────╮
│ Observation: preflight + dry-run 已通过；计划文件 runs/.../plan.json。 │
│ Action: ExecuteExperiment[20260721_xxx]                            │
│ Observation: 实验、验证和确定性分析已完成；run=runs/...。            │
│ Action: InterpretResults[20260721_xxx]                             │
╰────────────────────────────────────────────────────────────────────╯
Agent> ...
建议的最小追加实验：...
是否按这个建议继续？[y/N]
```

这里所有中间过程都会放进 `Thinking` 框；框外的 `Agent>` 是面向用户的结果或问题。
`Thought` 是可展示的简短工作理由，不是让模型输出冗长隐式推理。`Action`
表示 LLM 从工具目录中选择的受控工具或状态机动作；真正执行的命令仍由本地
`ToolExecutor`、`ExperimentPlan` 和 `PerformanceSkillAdapter` 校验后生成。`Observation` 会写回对话历史，
所以用户继续说“分析刚刚的结果”或选择 `yes` 接受建议时，LLM 能知道上一轮完成了
什么测试、结果目录在哪里、哪些验证通过或失败。

每轮规划时，Agent 会把当前可用工具目录传给 LLM。LLM 需要本地能力时输出
`tool_call + tool_name + arguments`，本地 `ToolExecutor` 再执行：

- `InspectWorkspace`：扫描当前项目文件、`runs/` 和 `results/`，总结已有 run、测试状态、验证结果和主要产物。
- `LaunchAnalysisUI`：启动 `testagent.analysis_ui` 包内交互式分析 UI，用户可以在浏览器里自主选择结果目录和绘图类型。
- `ProposeExperimentPlan`：根据自然语言目标生成并本地校验 `ExperimentPlan`，只生成计划，不直接执行 GPU 实验。
- `InterpretLatestRun`：读取最近一次 run 的验证产物和报告，再让 LLM 只基于证据解释结果。

## Agent 可用 Tool 与底层 Python 程序

TestAgent 里有两层“工具”概念，需要分开理解：

1. **LLM 可直接选择的 Tool**：在对话循环中暴露给 LLM，由 `ToolExecutor` 校验工具名和参数；
2. **实验 Skill 的确定性 stage**：LLM 不能直接写 shell，而是先生成 `ExperimentPlan`，再由 `PerformanceSkillAdapter` 把计划翻译成固定的 Python 脚本命令。
3. **辅助命令与本地状态机**：不直接暴露给 LLM 选择，但会在确认计划后自动执行，例如 preflight、dry-run、validate、analyze 和 report。

最核心的边界是：**LLM 只选择工具和填写结构化参数，本地 Python 代码负责真正执行**。所以 Agent 不会让 LLM 自己拼 shell 命令，也不会允许 LLM 调用未注册的工具。

### LLM 可直接选择的 Tool

这些工具在 `testagent/chat.py` 的 `_build_tool_executor()` 中注册，统一由
`testagent/tool_executor.py` 执行。LLM 只能从这里列出的工具名中选择，不能虚构工具。

| Tool 名称 | 主要用途 | 注册/执行入口 | 直接相关 Python 程序 |
|---|---|---|---|
| `ProposeExperimentPlan` | 把用户自然语言测试目标转换成结构化实验计划，包含模型、阶段、BS、context/decode、GPU、profile 参数等；只生成计划，不直接跑 GPU。端到端 Roofline 需要 prefill proxy 时，可设置 `include_decode1_prefill_probe=true` 自动补测 `decode=1`。 | `testagent/chat.py` → `build_plan_from_decision()` | `testagent/chat.py`、`testagent/models.py`、`testagent/environment.py` |
| `InspectWorkspace` | 扫描 TestAgent 工作目录、`runs/`、`results/`，总结目前有哪些 run、哪些阶段验证通过、有哪些 CSV/SVG/报告产物。 | `testagent/chat.py` → `summarize_workspace()` | `testagent/tools.py` |
| `LaunchAnalysisUI` | 启动包内交互式分析 UI，让用户自主选择结果目录、CSV 和图像类型。 | `testagent/chat.py` → `launch_interactive_analysis_ui()` | `testagent/tools.py`、`testagent/analysis_ui.py` |
| `InterpretLatestRun` | 读取最近一次 run 的状态、验证 JSON 和报告摘要，让 LLM 只基于已验证证据解释结果。 | `testagent/chat.py` 内按当前 run 动态注册 | `testagent/chat.py`、`testagent/report.py` |

这些 Tool 的调用链如下：

| 调用阶段 | 负责程序 | 说明 |
|---|---|---|
| 工具目录生成 | `testagent/chat.py` | 每轮对话都会把当前可用 Tool schema 传给 LLM。 |
| 工具名校验 | `testagent/tool_executor.py` | 检查 `tool_name` 必须存在、`arguments` 必须是 JSON object、必填参数不能缺。 |
| 工具实际执行 | `testagent/chat.py`、`testagent/tools.py` | 执行受控 Python 函数，返回 `Observation`。 |
| 观察写回 | `testagent/chat.py` | 把工具结果写回对话历史，供 LLM 下一轮继续规划。 |

对应关系可以理解为：

```text
LLM 输出 tool_call
  → ToolExecutor 校验 tool_name / arguments
  → testagent/chat.py 中注册的 handler
  → 本地 Python 函数执行
  → Observation 写回对话历史
```

### 实验执行阶段与底层脚本

正式性能实验不是由 LLM 直接执行 Tool 完成，而是：

```text
ProposeExperimentPlan
  → ExperimentPlan
  → PerformanceSkillAdapter
  → scripts/run_stage.py <stage>
  → 具体采集 / 验证 / 分析脚本
```

统一入口是：

```text
testagent/skills/llm-inference-performance/scripts/run_stage.py
```

它根据 stage 名称分发到具体 Python 程序。dense 模型可以使用通用 stage；MoE 模型可以使用 `moe-*` stage 别名，让 LLM 在规划时明确“这是 MoE 专用路径”。`moe-*` 别名最终仍会映射到同一批确定性采集脚本，但会在计划层、验证层和结果解释中保留 MoE 语义。

| Stage | 作用 | `run_stage.py` 调用的 Python 程序 | 主要输出 |
|---|---|---|---|
| `smoke` | 最小 vLLM 加载和生成测试，确认模型、tokenizer、GPU、vLLM 环境能工作。 | `scripts/smoke_vllm.py` | `results/<run-id>/smoke/<model>.json` |
| `benchmark` | CUDA Graph 端到端吞吐、延迟测试，覆盖 BS/input/output 矩阵。 | `scripts/benchmark_all_models.py` | `single_model_<model>_cuda_graph_test/summary.csv` |
| `host-gpu` | 使用 NSYS 分析端到端区间中的 GPU busy、Host/framework overhead 近似。 | `scripts/profile_host_gpu.py`，子 workload 为 `scripts/host_gpu_profile_workload.py` | `single_model_<model>_host_GPU_test/host_gpu_summary.csv` |
| `module-nsys` | eager 模式下用 NVTX 标记模块边界，分析 Prefill/Decode 的模块级 GPU activity。dense 模型为 Attention/MLP；Qwen2-MoE 为 Attention/router/fused-MoE/shared-MLP。 | `scripts/profile_modules.py`，子 workload 为 `scripts/module_profile_workload.py` | `single_model_<model>_module_test/module_summary.csv` |
| `strict-ncu` | 用 NCU 对 metadata-validated 的代表性 phase/module 抓取硬件计数器。dense 为 Attention/MLP；Qwen2-MoE 为 Attention/router/fused-MoE，并用 kernel role 辅助解释 dispatch/combine。 | `scripts/profile_ncu_strict_phases.py`，子 workload 为 `scripts/ncu_strict_phase_workload.py`，指标聚合为 `scripts/ncu_metrics.py` | `single_model_<model>_module_test/ncu_strict_phase_summary.csv`、`ncu_strict_phase_kernels.csv` |
| `moe-benchmark` | MoE 端到端吞吐、延迟测试；计划层明确该阶段用于 MoE 模型。 | 映射到 `scripts/benchmark_all_models.py` | `single_model_<model>_cuda_graph_test/summary.csv` |
| `moe-host-gpu` | MoE Host/GPU NSYS 时间分解。 | 映射到 `scripts/profile_host_gpu.py`，子 workload 为 `scripts/host_gpu_profile_workload.py` | `single_model_<model>_host_GPU_test/host_gpu_summary.csv` |
| `moe-module-nsys` | MoE 模块级 NSYS attribution，重点观察 Attention/router/fused-MoE/shared-MLP。 | 映射到 `scripts/profile_modules.py`，子 workload 为 `scripts/module_profile_workload.py` | `single_model_<model>_module_test/module_summary.csv` |
| `moe-strict-ncu` | MoE strict NCU profiling，重点把 kernel 归类到 router/dispatch/combine/expert compute 等角色。 | 映射到 `scripts/profile_ncu_strict_phases.py`、`scripts/ncu_strict_phase_workload.py`、`scripts/ncu_metrics.py` | `single_model_<model>_module_test/ncu_strict_phase_summary.csv`、`ncu_strict_phase_kernels.csv` |

`smoke` 不是 LLM 计划里显式填写的 stage，而是由 `ExperimentPolicy.run_smoke=true` 自动插入。也就是说，正式实验通常会先跑一次 `smoke_vllm.py`，再进入 benchmark/profiler 阶段。

每个采集 stage 后都会调用统一验证脚本：

| 验证对象 | Python 程序 | 说明 |
|---|---|---|
| `benchmark` / `moe-benchmark` | `scripts/validate_results.py benchmark` | 检查 summary 行数、场景是否完整、生成 token 是否匹配、执行模式是否一致。 |
| `host-gpu` / `moe-host-gpu` | `scripts/validate_results.py host-gpu` | 检查 NSYS 结果、Host/GPU 时间分解、baseline 对齐和场景完整性。 |
| `module-nsys` / `moe-module-nsys` | `scripts/validate_results.py module-nsys` | 检查模块 attribution 结果是否存在，dense/MoE 会使用不同模块集合。 |
| `strict-ncu` / `moe-strict-ncu` | `scripts/validate_results.py strict-ncu` | 检查 strict NCU summary、kernel 明细和 metadata 是否可用于硬件结论。 |

注意：`moe-*` stage 在验证时会去掉前缀，例如 `moe-strict-ncu` 会调用 `validate_results.py strict-ncu`。这样可以复用同一套硬门控逻辑，同时让 LLM 在计划里明确选择 MoE 工具。

验证通过后，Agent 会按 stage 调用确定性分析脚本：

| Analysis stage | 作用 | Python 程序 | 主要输出 |
|---|---|---|---|
| `analyze-benchmark` | 分析端到端吞吐、延迟、BS 趋势，并生成端到端/prefill/decode Roofline proxy。 | `scripts/model_analysis.py` | `analysis/analysis_report.md`、`throughput_latency_vs_bs.svg`、`end_to_end_roofline.svg`、`prefill_roofline.svg`、`decode_roofline.svg`、`phase_statistics.csv` |
| `analyze-host-gpu` | 分析 Host/GPU 时间分解，并与端到端 baseline 对齐。 | `scripts/host_gpu_analysis.py` | `analysis/analysis_report.md`、`host_gpu_time_vs_bs_*.svg` |
| `analyze-module` | 分析 NSYS module attribution。dense 输出 Attention/MLP 趋势；MoE 输出 Attention/router/moe/shared-MLP 趋势。 | `scripts/module_analysis.py` | `analysis/analysis_report.md`、`module_time_vs_bs_*.svg` |
| `analyze-strict-ncu` | 分析 strict NCU summary/kernels，按 kernel role 汇总 MoE operator 证据。 | `scripts/strict_ncu_analysis.py` | `ncu_strict_analysis/analysis_report.md`、`ncu_kernel_role_summary.csv`、`ncu_kernel_role_duration.svg` |

stage 到 analysis 的映射由 `testagent/registry.py` 的 `ANALYSIS_STAGE` 定义：

| 采集 Stage | 分析 Stage | 分析脚本 |
|---|---|---|
| `benchmark` / `moe-benchmark` | `analyze-benchmark` | `scripts/model_analysis.py` |
| `host-gpu` / `moe-host-gpu` | `analyze-host-gpu` | `scripts/host_gpu_analysis.py` |
| `module-nsys` / `moe-module-nsys` | `analyze-module` | `scripts/module_analysis.py` |
| `strict-ncu` / `moe-strict-ncu` | `analyze-strict-ncu` | `scripts/strict_ncu_analysis.py` |

### 辅助脚本和配置脚本

除了采集、验证、分析脚本，还有一些辅助程序：

| 程序 | 作用 | 是否由 LLM 直接选择 |
|---|---|---|
| `testagent/environment.py` | 发现本地模型、读取 GPU 状态、生成环境快照；每次规划前会把环境信息交给 LLM。 | 否，Agent 自动调用 |
| `scripts/preflight.py` | 正式运行前的只读环境检查：模型文件、tokenizer、权重、Python/vLLM/Torch、GPU、NSYS/NCU、磁盘空间。 | 否，确认计划后自动调用 |
| `scripts/testagent_paths.py` | 统一解析 workspace、model root、results root，保证 Skill 从 TestAgent 包内运行，不依赖 `week2/code`。 | 否，脚本内部依赖 |
| `testagent/registry.py` | 将 `ExperimentPlan` 翻译为 `run_stage.py`、`preflight.py`、`validate_results.py` 的确定性命令。 | 否，本地 adapter 自动调用 |
| `testagent/executor.py` | 执行 `preflight -> dry-run -> smoke/collection -> validate -> analyze -> report` 状态机。 | 否，用户确认后自动调用 |
| `testagent/state.py` | 记录 run 状态、事件日志、阶段状态和错误。 | 否，状态机自动调用 |
| `testagent/report.py` | 根据 run 状态、验证 JSON 和分析产物生成本地 `report.md`。 | 否，状态机自动调用 |
| `testagent/terminal_input.py` | 提供终端边框输入框；非 TTY 时回退到普通 `input()`。 | 否，交互界面自动调用 |
| `testagent/api.py` | 读取 `.env`、展示当前 LLM API、支持 `/API` 和 `/changeapi`。 | 否，命令处理自动调用 |

完整脚本索引：

| Python 程序 | 所属能力 | 说明 |
|---|---|---|
| `scripts/run_stage.py` | stage 分发入口 | 所有采集和分析 stage 的统一命令入口。 |
| `scripts/smoke_vllm.py` | smoke | 最小化加载模型并生成 token，用来提前发现模型/vLLM/GPU 配置问题。 |
| `scripts/benchmark_all_models.py` | benchmark / moe-benchmark | 运行端到端 CUDA Graph benchmark，生成 `summary.csv`。 |
| `scripts/profile_host_gpu.py` | host-gpu / moe-host-gpu | 启动 NSYS Host/GPU profiling。 |
| `scripts/host_gpu_profile_workload.py` | host-gpu workload | 真正执行被 NSYS 包裹的 vLLM workload。 |
| `scripts/profile_modules.py` | module-nsys / moe-module-nsys | 启动模块级 NSYS profiling，并解析 NVTX/SQLite 结果。 |
| `scripts/module_profile_workload.py` | module-nsys workload | 给 dense/MoE 模块打 NVTX 标记，MoE 包含 router、moe、shared_mlp。 |
| `scripts/profile_ncu_strict_phases.py` | strict-ncu / moe-strict-ncu | 启动 metadata-validated NCU profiling。 |
| `scripts/ncu_strict_phase_workload.py` | strict-ncu workload | 为 NCU 构造 prefill/decode 代表性 phase/module。 |
| `scripts/ncu_metrics.py` | strict-ncu metrics | 解析 NCU 指标，并为 MoE kernel 标注 `moe_kernel_role`。 |
| `scripts/validate_results.py` | validity gate | 统一硬门控，失败结果不能支持性能结论。 |
| `scripts/model_analysis.py` | analyze-benchmark | 生成吞吐/延迟/Roofline 趋势和报告。 |
| `scripts/host_gpu_analysis.py` | analyze-host-gpu | 生成 Host/GPU 时间分解趋势和报告。 |
| `scripts/module_analysis.py` | analyze-module | 生成 dense/MoE 模块耗时趋势和报告。 |
| `scripts/strict_ncu_analysis.py` | analyze-strict-ncu | 汇总 strict NCU kernel role、硬件计数器和 SVG。 |
| `scripts/nsys_sqlite_to_perfetto.py` | 辅助转换 | 将 NSYS SQLite 结果转换为 Perfetto 友好的轨迹格式。 |

### 重要边界

- LLM 可选择 `ProposeExperimentPlan`、`InspectWorkspace`、`LaunchAnalysisUI`、`InterpretLatestRun`，但不能直接调用 `benchmark_all_models.py`、`profile_modules.py` 或自己写 shell。
- `benchmark`、`host-gpu`、`module-nsys`、`strict-ncu` 和 `moe-*` 是计划里的实验阶段，由本地 adapter 固定翻译成脚本命令。
- MoE 的 `router` 和 `moe` 是 Python/NVTX 可见边界；`dispatch/combine` 通常在 fused kernel 内，需要通过 `strict-ncu` 的 `ncu_strict_phase_kernels.csv` 和 `moe_kernel_role` 辅助分析。
- 每个采集阶段必须先通过 `validate_results.py`，否则 Agent 不应把该阶段用于性能结论。

当 Agent 给出下一步建议时：

- 输入建议编号，如 `1` 或 `2`：把对应建议作为下一轮用户目标继续执行。
- 输入 `y`/`yes`/`是`：兼容旧习惯，等价于选择第 `1` 个建议。
- 直接输入文字：把这段文字作为新的用户目标交给 LLM，让 Agent 重新判断下一步。
- 直接回车或输入 `n`：放弃当前建议，回到新的 `用户>` 交互。

## 参数化工具调用

Week 2 的脚本最初面向手工实验，很多默认矩阵和报告切片来自当时的固定流程。Week 3
的 Agent 版本把这些内容放进结构化计划中：

- 采集矩阵：`batch_sizes`、`input_lens`、`output_lens`、`include_decode1_prefill_probe`、`context_len`、`prior_decode_tokens`、`phases`。
- 执行控制：`gpus`、`dtype`、`warmup_iters`、`measure_iters`、`profile_iters`、`max_model_len`、`gpu_memory_utilization`。
- 分析控制：`trend_context`、`trend_decode`、`context_trend_bs`、`peak_tflops`、`memory_bandwidth_tb_s`、`dtype_bytes`、`close_threshold_pct`。

`include_decode1_prefill_probe` 只影响 `benchmark` / `moe-benchmark`：启用后会为每个 BS/context 额外加入 `output_len=1`，作为 prefill/首 token Roofline proxy。若用户要求端到端测试后分开画 prefill/decode Roofline，但没有指定 `decode=1`，LLM 应根据工具描述提示用户是否补测该场景，由用户决定是否接受额外测试成本。

LLM 的 Action 不会直接生成 shell，而是生成这些结构化字段。本地 `ExperimentPlan`
先校验字段是否合法，再由 `PerformanceSkillAdapter` 转成确定性命令，例如：

```text
ChatDecision
  → ExperimentPlan(matrix / controls / analysis)
  → run_stage.py benchmark --batch-sizes ... --input-lens ...
  → run_stage.py analyze-benchmark --trend-context ... --trend-decode ...
```

如果分析阶段请求的 `trend_context/trend_decode/context_trend_bs` 在实际结果中不存在，
分析脚本会自动选择一个已有切片并在报告中说明，而不是因为旧模板假设直接失败。

## 快速开始

先加载共享环境：

```bash
cd /data/workspace/songjunyi
source config/project_env.sh
cd week3/TestAgent
```

首次安装时执行：

```bash
"$VENV_DIR/bin/pip" install -e .
```

然后直接启动 Agent，不需要手动填写模型路径、BS 或 GPU 参数：

```bash
python start_agent.py
```

进入后就是终端交互。交互输入区会显示为一个简洁边框输入框：

```text
╭ 用户> ─────────────────────────────────────────────────────────────╮
│ 帮我分析大 batch 下 Decode Attention 是否受到 KV Cache/HBM 限制
╰────────────────────────────────────────────────────────────────────╯
Agent> 本地有多个模型。你希望分析哪个模型？
╭ 用户> ─────────────────────────────────────────────────────────────╮
│ Llama-3.2-1B
╰────────────────────────────────────────────────────────────────────╯
```

如果当前环境不是交互式 TTY，或缺少 `prompt_toolkit`，会自动回退到普通终端输入。

如果你已经知道实验目标，可以直接作为参数传入：

```bash
python start_agent.py \
  "帮我分析 Llama-3.2-1B 大 batch 下 Decode Attention 是否受到 KV Cache/HBM 限制"
```

`python start_agent.py` 是最推荐的学习入口。下面这些命令是等价或偏开发用的入口：

```bash
python -m testagent
python -m testagent chat
python PerformanceTestAgent.py
```

典型完整对话如下：

```text
用户> 帮我分析大 batch 下 Decode Attention 是否受到 KV Cache/HBM 限制
Agent> 本地有多个模型。你希望分析哪个模型？
用户> Llama-3.2-1B
╭ Thinking ──────────────────────────────────────────────────────────╮
│ Thought: 用户已选择模型，可以生成最小充分实验计划。                 │
│ Action: ProposePlan[model=Llama-3.2-1B; stages=benchmark,module-nsys,strict-ncu] │
╰────────────────────────────────────────────────────────────────────╯
Agent> 建议先做端到端基线，再做模块归因，并在代表性 BS 上采集 NCU 硬件计数器。

╭ Thinking ──────────────────────────────────────────────────────────╮
│ 实验计划                                                           │
│   模型：Llama-3.2-1B                                                │
│   阶段：benchmark, module-nsys, strict-ncu                          │
│   ...                                                              │
╰────────────────────────────────────────────────────────────────────╯
允许先执行只读预检和 dry-run？[Y/n]
```

## API 配置

Agent 启动时会先检查 `OPENAI_API_KEY` 或 `LLM_API_KEY`。若未配置，它会打印配置方法；交互式终端中也可以隐藏输入 Key，仅供当前进程临时使用。Key 不会写入 `plan.json`、对话记录、日志或结果目录。

推荐在当前终端设置：

```bash
export OPENAI_API_KEY="你的 API Key"
export OPENAI_MODEL="gpt-5.6-luna"
```

如果使用支持 Responses API 与结构化输出的兼容服务，再设置：

```bash
export OPENAI_BASE_URL="https://你的服务地址/v1"
export OPENAI_MODEL="该服务支持的模型名"
```

也可以只在本次启动时指定模型或兼容端点：

```bash
"$VENV_DIR/bin/python" -m testagent chat \
  --model "你的模型名" \
  --base-url "https://你的服务地址/v1"
```

本项目也支持学习版 `.env` 配置，文件位于包内 `testagent/.env`：

```text
LLM_API_KEY="你的 API Key"
LLM_BASE_URL="https://api.deepseek.com"
LLM_MODEL_ID="deepseek-v4-flash"
```

使用 `LLM_*` 变量时，兼容端点会通过 Chat Completions JSON 路径完成结构化规划和结果解释。

不要把 API Key 写进命令行参数或提交到仓库。`.env` 已在 `.gitignore` 中忽略。配置存在但无效时，Agent 会捕获认证、模型或端点错误，隐藏 Key，并提示检查环境变量。

## 对话能力与安全边界

启动后 Agent 会自动：

- 从 `$MODEL_ROOT` 发现本地模型和架构；
- 每次规划前刷新 `nvidia-smi`，把 GPU 显存占用和利用率交给 LLM 判断；优先低占用 GPU，但繁忙 GPU 可在用户确认风险后继续；
- 阅读 Skill、实验契约和有效性规则；
- 根据问题选择最少充分的 `benchmark`、`host-gpu`、`module-nsys`、`strict-ncu`；
- 对 LLM 草案进行本地 Pydantic 与领域约束校验；
- 在正式 GPU 工作前设置“计划确认”和“执行确认”两个门槛；
- 仅将文本报告、验证 JSON 和受限行数的 CSV 交给 LLM 解读，不上传原始 profiler 报告或模型权重。

对话中可使用：

```text
/models     查看发现的模型
/gpus       刷新并查看 GPU 显存/利用率状态
/API        查看当前 LLM API 模型和端点
/changeapi  修改当前进程内的 API key、模型或端点
/skill      查看当前 Skill
/tool       查看当前 Agent 可调用的受控工具
/workspace  扫描项目文件和 runs/results，总结已有测试与分析产物
/ui         启动交互式绘图 UI；默认读取 TestAgent 结果
/help       查看命令
/quit       退出
```

`/changeapi` 只修改当前运行中的 Agent 进程，不会把新 Key 写回 `.env`、`plan.json`、
对话记录或日志。

如果你直接询问“目前已经完成了哪些模型测试分析”，LLM 会选择
`InspectWorkspace`，由本地工具扫描工作目录后再回答；如果你说“打开绘图 UI”或
“让我自己选择图像”，LLM 会选择 `LaunchAnalysisUI`。也可以手动输入 `/workspace`
或 `/ui` 直接调用工具。

## 运行产物

每次已确认的对话计划保存在：

```text
runs/<run-id>/
├── conversation.json
├── plan.json
├── state.json
├── events.jsonl
├── preflight.json
├── validation/
├── logs/
└── report.md
```

正式实验结果默认写到 `results/<run-id>/`。任何 validity gate 失败都会终止后续结论生成。
为了避免 MoE/dense 实验产物散落到 `results_moe_*`、`/tmp` 或其他临时目录，CLI 和
`scripts/run_stage.py` 都会把外部 `--results-root` 自动重定向到 `TestAgent/results/<目录名>`。
因此后续测试结果、分析报告、CSV、SVG、NSYS/NCU 原始产物都应统一在 `results/` 下查找。

### 关键产物含义

- `conversation.json`：用户和 Agent 的结构化对话记录，不包含 API Key。
- `plan.json`：经过本地 guard 校验后的 `ExperimentPlan`，是后续复现入口。
- `state.json`：当前 run 的阶段状态、错误和进度。
- `events.jsonl`：命令开始/结束、验证、分析等事件流。
- `preflight.json`：只读环境预检结果。
- `validation/*.json`：各阶段 validity gate 输出；只有 `usable_for_performance_conclusions=true` 才能用于结论。
- `logs/*.log`：preflight、dry-run、采集、验证和分析命令日志。
- `report.md`：本地确定性报告。

`results/` 中沿用 week2 的结果目录命名：

```text
results/
├── smoke/
├── single_model_<model>_cuda_graph_test/
├── single_model_<model>_host_GPU_test/
└── single_model_<model>_module_test/
```

其中 CSV、JSON、SVG、NSYS/NCU 报告和日志都属于实验产物，默认不纳入 git 跟踪。

## 测试阶段选择

Agent 会根据目标选择最少充分的测试层级：

- `benchmark`：端到端吞吐、延迟、batch/context/decode 趋势，新的实证问题默认必须包含。
- `host-gpu`：分析 Host 调度、框架开销近似、GPU busy time 时添加。
- `module-nsys`：分析 Prefill/Decode 模块级耗时时添加；dense 模型关注 Attention/MLP，Qwen2-MoE 会额外统计 router、fused-MoE/shared-MLP。
- `strict-ncu`：需要 DRAM/L2/SM/Tensor Core/KV Cache 或 MoE dispatch/combine kernel 证据时添加。

例如：

```text
测试不同 decode length 的吞吐和延迟
→ benchmark

分析 Host 调度是否导致 GPU 空闲
→ benchmark, host-gpu

分析 Decode Attention 是否受 KV Cache/HBM 限制
→ benchmark, module-nsys, strict-ncu
```

注意：`module-nsys` 和 `strict-ncu` 当前支持 Llama、Qwen2 dense 和 Qwen2-MoE。MoE 的 dispatch/combine 通常隐藏在 fused kernel 内，Agent 会通过 strict NCU 的 kernel role 明细解释，而不是声称 Python NVTX 已经精确拆分。

## 高级与复现接口

正常使用只需对话入口。下面的命令保留给开发、调试和精确复现实验：

```bash
# 查看 Skill
"$VENV_DIR/bin/python" -m testagent skills

# 查看已保存计划将执行的确定性命令
"$VENV_DIR/bin/python" -m testagent preview runs/<run-id>/plan.json

# 重新做预检和 dry-run
"$VENV_DIR/bin/python" -m testagent run runs/<run-id>/plan.json

# 显式批准并恢复/执行正式实验
"$VENV_DIR/bin/python" -m testagent run runs/<run-id>/plan.json --execute

# 查看状态
"$VENV_DIR/bin/python" -m testagent status runs/<run-id>
```

原有 `plan --objective ...` 参数化接口也仍然可用，但它不是面向普通用户的主入口。

## 开发检查

修改框架代码后，可以先跑不启动 GPU 的检查：

```bash
cd /data/workspace/songjunyi
source config/project_env.sh
cd week3/TestAgent

"$VENV_DIR/bin/python" -m py_compile \
  LLM_client.py \
  PerformanceTestAgent.py \
  testagent/api.py \
  testagent/reasoning.py \
  testagent/chat.py \
  testagent/cli.py

"$VENV_DIR/bin/python" -m unittest tests/test_framework.py
```

这些测试只覆盖 Python 框架、计划校验、命令生成和 LLM fallback，不会启动正式 GPU 实验。
