# LLM-Testagent

LLM-Testagent 是一个面向本地大语言模型推理的性能测试 Agent。用户只需用自然语言描述
测试目标，Agent 就会发现本地模型和 GPU、选择合适的测试层级、生成实验计划，并在用户
确认后完成采集、有效性验证、分析和结果解释。

```text
自然语言问题
  → LLM 生成结构化实验计划
  → 本地 guard 校验模型、GPU 和参数
  → 用户确认 dry-run
  → 用户确认正式 GPU 实验
  → benchmark / NSYS / NCU
  → validity gate
  → CSV / SVG / Markdown 报告
  → LLM 基于已验证证据解释结果
```

项目目前是研究型原型，主要面向 Linux、NVIDIA GPU、PyTorch 和 vLLM 环境。

## 为什么设计这个 Agent

LLM 推理性能分析通常不是执行一次 benchmark 就能完成。研究人员需要先把“为什么这个
场景变慢”转化为可复现的 BS/context/decode 实验矩阵，再手工组合 vLLM、NSYS、NCU
和 NVTX：检查 GPU 与模型环境、采集 Timeline、从大量 CUDA Kernel 中定位热点、追溯
热点属于哪个模型算子、选择合适的硬件计数器，并验证不同工具产生的数据是否来自同一个
场景。整个过程命令多、采集开销高，而且具体 CUDA Kernel 名称还会随输入 Shape 和底层
实现变化，容易选错分析对象或比较不可比的数据。

LLM-Testagent 将这些重复工作组织成一条受控、可恢复的实验链路，主要简化：

- 用自然语言描述目标，由 Agent 转换为结构化、可确认的测试计划；
- 自动发现模型、GPU 和已有结果，完成 preflight、dry-run 与参数合法性检查；
- 自动构造 benchmark、NSYS 和 NCU 命令，并保留场景、原始报告与元数据的对应关系；
- 从 NSYS 的全部 Kernel 调用中建立“模型模块 → 逻辑算子 → 具体 CUDA Kernel”的映射；
- 根据累计 GPU 时间、时间占比、调用次数和跨场景稳定性筛选真正值得深入分析的热点；
- 为跨场景比较选择稳定的逻辑算子，为固定实现研究选择具体 Kernel，减少无效的 NCU
  replay；
- 自动整理 CSV、SVG、Markdown 报告并执行 validity gate，避免基于残缺或错配数据
  得出结论；
- 在共享 GPU 上进行 detailed NSYS 时检查显存稳定性，对 vLLM 显存测量干扰进行
  场景级等待和重试，而不是丢失整个矩阵的进度。

Agent 的目标不是替代性能工程判断，而是把容易出错的采集、归因、筛选和结果管理过程
标准化，让研究人员把时间集中在瓶颈解释和优化验证上。

## 主要能力

- 自然语言、多轮对话式实验规划；
- 模糊的 NSYS 请求会先展示 Host/GPU、模块级和全 Kernel 三类工作流，
  由用户选择后再规划，不会自动套用端到端 benchmark；
- LLM 的用户可见回复支持 Responses API 与兼容 Chat Completions 的增量流式输出；
- 自动发现本地 Hugging Face 格式模型和 NVIDIA GPU；
- dense 与 Qwen2-MoE 推理性能测试；
- 端到端吞吐量和延迟 benchmark；
- NSYS Host/GPU 时间分解；
- Prefill/Decode 的 Attention、MLP、LM Head、router、MoE 模块归因；
- 独立的 whole-inference detailed-kernel NSYS：完整 Timeline、全部 CUDA
  Kernel 调用/耗时表和逐场景完整 SVG；
- 根据 NVTX 层级将全部 Kernel 归入模型模块和逻辑算子，并展开
  “逻辑算子 → 一个或多个具体 CUDA Kernel”的父子关系；
- 按累计运行时间、场景内时间占比、调用次数和跨场景覆盖率识别关键逻辑算子与
  关键 Kernel，并生成 NCU 分析推荐；
- 通过逻辑算子 NVTX 锁定同一个模型调用点，比较 BS/context/decode 变化时实际选用的
  CUDA Kernel 及其硬件指标；
- 对固定场景中已经观察到的具体 Kernel 执行受控的 metadata-validated NCU，研究
  tile、occupancy、访存和计算管线等微架构行为；
- metadata-validated NCU kernel 硬件计数器采集；
- 汇总 NCU 的 SM、Tensor Core、DRAM、L2 和 Occupancy 等数据，辅助判断计算瓶颈、
  显存带宽瓶颈、缓存行为或并行度不足；
- 结果有效性硬门控，验证失败的数据不会用于性能结论；
- Model-level Roofline、趋势图、CSV 和 Markdown 报告；
- 用 `nvidia-smi` 型号和显存匹配本地 GPU 硬件参数记录，未知型号不会回退默认值；
- 浏览器交互式分析 UI；
- dry-run 与正式执行双重确认，LLM 不能直接生成和执行任意 Shell。

## 测试层级

| 层级 | 解决的问题 | 额外依赖 |
|---|---|---|
| `benchmark` | 端到端吞吐、延迟以及 BS/context/decode 趋势 | PyTorch、vLLM |
| `host-gpu` | Host 调度、GPU busy、框架开销近似 | NVIDIA Nsight Systems |
| `module-nsys` | Prefill/Decode 的模块级 GPU 时间归因 | NVIDIA Nsight Systems |
| `strict-ncu` | DRAM、L2、SM、Tensor Core 和代表 kernel 行为 | NVIDIA Nsight Compute |
| `ProfileDetailedKernels` | 独立采集整个推理 Timeline，统计全部 CUDA kernel 与耗时 | NVIDIA Nsight Systems |
| `ProfileSelectedKernel` | 对固定场景中已经观察到的具体 Kernel 做硬件计数器测试 | NVIDIA Nsight Compute |
| `ProfileLogicalOperator` | 用稳定逻辑算子 NVTX 比较不同 BS/context/decode 下实际选择的 Kernel 和硬件指标 | NVIDIA Nsight Compute |
| `AnalyzeModelSource` | 扫描并静态分析 vLLM/PyTorch 模型源码，生成结构、算子与理论 Shape 报告 | 无额外依赖 |
| `InspectGPUHardware` | 用当前 GPU 型号和显存匹配已记录的 Roofline 硬件参数 | `nvidia-smi` |

NCU 场景队列支持按 Batch Size 分组的多 GPU 并行：不同 GPU 队列并发执行，同一卡上的
场景保持串行，避免同一 GPU 同时运行两个 NCU replay。逻辑算子可以直接跨场景比较；
具体 Kernel 只能选择 NSYS 已经观察到该实现的场景。

MoE 模型使用对应的 `moe-benchmark`、`moe-host-gpu`、`moe-module-nsys` 和
`moe-strict-ncu` 计划别名。

## 环境要求

### 基础环境

- Linux；
- Python 3.10 或更高版本；
- Git；
- 一个可调用的 OpenAI API 或 OpenAI-compatible LLM API。

仅启动 Python 框架需要的依赖会由 `pip install -e .` 安装：

- `pydantic`；
- `openai`；
- `prompt-toolkit`。

### 执行 GPU 性能实验

还需要：

- NVIDIA GPU 和可用驱动；
- `nvidia-smi`；
- 与本机 CUDA/驱动兼容的 PyTorch；
- vLLM；
- 足够的 GPU 显存和结果存储空间。

请根据自己的 GPU、驱动和 CUDA 环境，参考
[PyTorch 官方安装页面](https://pytorch.org/get-started/locally/)和
[vLLM 官方安装页面](https://docs.vllm.ai/en/stable/getting_started/installation/)
安装匹配版本。不要直接复制其他机器上的 CUDA/PyTorch 安装命令。

### 执行 profiler 阶段

- `host-gpu`、`module-nsys` 和 `ProfileDetailedKernels` 需要命令行可用的 `nsys`；
- `strict-ncu`、`ProfileSelectedKernel` 和 `ProfileLogicalOperator` 需要命令行可用的
  `ncu`；
- 当前 strict NCU 流程优先使用经过项目验证的 CUDA 12.4 NCU；其他位置可以通过
  `NCU_BIN` 指定；
- 安装和兼容性请参考
  [NVIDIA Nsight Systems](https://developer.nvidia.com/nsight-systems/get-started)和
  [NVIDIA Nsight Compute](https://developer.nvidia.com/tools-overview/nsight-compute/get-started)。

如果只使用端到端 `benchmark`，无需安装 NSYS 和 NCU。

### Roofline GPU 参数

Model-level Roofline 不再使用写死的 A800 默认值。Agent 先读取 `nvidia-smi`
报告的 GPU 型号和显存，再匹配
`testagent/data/gpu_hardware_profiles.json` 中的记录。当前已记录 A800-SXM4-80GB、
A100-SXM 80GB 和 A100 PCIe 80GB，并区分 dense BF16/FP16 峰值与结构化稀疏峰值。

如果型号未记录，Agent 会请用户提供官方规格来源，或明确确认
`peak_tflops` 与 `memory_bandwidth_tb_s`，不会静默套用其他 GPU 的参数。
`nvidia-smi` 本身通常不能直接给出 Tensor Core 峰值算力；硬件记录会保存官方来源，
或保存由官方架构执行率和本机 CUDA device attributes 推导参数的公式。

## 下载项目

```bash
git clone https://github.com/songjy-ucas/LLM-Testagent.git
cd LLM-Testagent
```

## 创建 Python 环境

推荐为项目使用独立虚拟环境。下面的命令只创建环境并安装 LLM-Testagent 本身；
PyTorch 和 vLLM 请先按上一节选择与本机 CUDA 匹配的版本。

```bash
python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip

# 先安装与本机 CUDA/驱动匹配的 PyTorch 和 vLLM。
# 完成后安装本项目：
python -m pip install -e .
```

检查基础环境：

```bash
python -c "import torch, vllm; print('torch:', torch.__version__); print('vllm:', vllm.__version__)"
nvidia-smi
```

需要 profiler 时再检查：

```bash
nsys --version
ncu --version
```

## 准备本地模型

模型应放在本地目录中。Agent 会递归查找 `config.json`，并检查 tokenizer 和权重文件。
推荐使用包含以下文件的 Hugging Face 模型目录：

```text
models/
└── Llama-3.2-1B/
    ├── config.json
    ├── tokenizer.json 或 tokenizer.model
    ├── tokenizer_config.json
    └── *.safetensors 或 pytorch_model*.bin
```

配置模型根目录：

```bash
export MODEL_ROOT=/absolute/path/to/models
```

建议始终使用绝对路径。可先确认模型是否能被找到：

```bash
find "$MODEL_ROOT" -name config.json -print
```

## 配置 LLM API

API Key 只用于对话规划和结果解释，不会写入实验计划、对话产物或分析报告。

### 方法一：当前终端设置环境变量

OpenAI API：

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_MODEL="your-model-id"
```

如果使用自定义或 OpenAI-compatible 服务：

```bash
export LLM_API_KEY="your-api-key"
export LLM_BASE_URL="https://your-service.example/v1"
export LLM_MODEL_ID="your-model-id"
```

也可以使用 `OPENAI_BASE_URL` 配合 `OPENAI_API_KEY` 和 `OPENAI_MODEL`。

### 方法二：使用本地 `.env`

```bash
cp testagent/.env.example testagent/.env
chmod 600 testagent/.env
```

然后编辑 `testagent/.env`。该文件包含密钥，不要执行 `git add testagent/.env`。

本仓库不分发 `.gitignore`。建议克隆后执行一次下面的本地配置，将密钥、实验产物和
Python 缓存写入只对当前仓库生效的 `.git/info/exclude`：

```bash
printf '%s\n' \
  '/testagent/.env' \
  '/runs/' \
  '/results/' \
  '/.venv/' \
  '**/__pycache__/' \
  '*.py[cod]' \
  '*.egg-info/' \
  >> .git/info/exclude
```

兼容端点最好支持 Responses API 和结构化输出；如果不支持，Agent 会尝试回退到
Chat Completions JSON。具体模型名和 Base URL 应以所使用服务的文档为准。

如果启动时没有检测到 Key，交互式终端也允许临时输入；输入不会回显，并且只保存在
当前进程内。

## 运行

推荐使用包入口，并显式传入模型根目录：

```bash
source .venv/bin/activate
python -m testagent chat --model-root "$MODEL_ROOT"
```

安装成功后也可以使用：

```bash
testagent chat --model-root "$MODEL_ROOT"
```

直接提交第一个研究问题：

```bash
python -m testagent chat \
  --model-root "$MODEL_ROOT" \
  --objective "测试 Llama-3.2-1B 在不同 Batch Size 下的吞吐量和延迟"
```

进入对话后可以继续输入：

```text
分析大 Batch 下 Decode Attention 是否受 KV Cache/HBM 限制
测试 Qwen2-MoE 的 router 和 expert 开销
查看目前已经完成了哪些实验
打开交互式绘图 UI
独立统计 Llama-3.2-1B 在 BS=1、context=512、decode=128 时的全部 CUDA kernel 和耗时
```

Agent 会先生成计划，再分别询问：

1. 是否执行 preflight 和 dry-run；
2. dry-run 通过后，是否启动正式 GPU 采集。

未得到第二次确认时不会运行正式性能实验。

如果只输入“使用 NSYS 测试某模型”，Agent 会先要求选择：

1. Host/GPU Timeline；
2. Attention/MLP/MoE 模块级归因；
3. 全模型全部 CUDA Kernel 与逻辑算子统计；
4. 若只关心稳定吞吐/延迟，则改用 benchmark。

选择前不会启动 profiler。LLM 返回的普通回答和结果摘要会逐段显示；工具执行日志仍按
原来的实时日志方式输出。

### 独立 detailed-kernel 工作流

这条工作流不读取、调用或改写旧的 `module_analysis.py` 图表与报告：

```text
ProfileDetailedKernels
  → 每个 BS/context/decode 场景独立运行 NSYS
  → .nsys-rep 完整 Timeline
  → SQLite 解析全部 CUDA kernel launch
  → kernel_instances.csv / kernel_inventory.csv
  → Attention / MLP / LM Head 等模块统计
  → qkv_proj / attention / gate_up_proj / down_proj / lm_head 等逻辑算子归因
  → logical_operator_kernels.csv 展开“逻辑算子 → 具体 CUDA Kernel”父子关系
  → 每个场景和 phase 的 *_all_kernels.svg（不合并为 Other）
  → kernel_inventory_report.md
  → 按累计耗时、时间占比、调用次数和跨场景覆盖率识别关键算子
  ├─ 跨 BS/context/decode 比较：选择 logical_operator
  │    → ProfileLogicalOperator
  │    → NVTX 锁定稳定调用点，并自动采集各场景实际使用的 Kernel
  │    → 比较 SM / Tensor Core / DRAM / L2 / Occupancy 等硬件数据
  └─ 固定场景研究具体实现：选择 candidate_id
       → ProfileSelectedKernel
       → 锁定该场景已观察到的具体 CUDA Kernel
       → 分析 tile、occupancy、访存和指令执行行为
```

逻辑算子是模型语义稳定的调用点，例如 `gate_up_proj`；它在一次执行中可能包含一个或
多个具体 CUDA Kernel。具体 Kernel 则是后端针对当前 Shape 选择的实现，例如某个
`ampere_bf16_s16816gemm...` GEMM 变体。BS、context 或 decode 改变后，
`gate_up_proj` 仍然是同一个逻辑算子，但 GEMM 的 tile、调度策略乃至函数名都可能
变化。因此：

- 分析关键模型算子随场景变化的硬件行为时，应使用 `ProfileLogicalOperator`。它通过
  NVTX 锁定稳定逻辑调用点，允许不同场景自动选择不同的实际 Kernel；
- 研究某个已观察实现自身的微架构特征时，使用 `ProfileSelectedKernel`。具体 Kernel
  推荐只保证在 NSYS 已观察到它的场景中有效，不应把同一个函数名强行用于所有 Shape。

NSYS 报告会先按运行时间回答“GPU 时间主要花在哪里”，NCU 再回答“关键算子为什么受限”。
例如，一个逻辑算子在多个场景中持续占据较高 GPU 时间后，会被优先推荐进行跨场景
NCU；随后可以结合 SM/Tensor Core 利用率、DRAM/L2 吞吐和 Occupancy 的变化，判断
规模增大后是计算单元已饱和、显存/缓存成为瓶颈，还是并行度仍然不足。

建议 detailed NSYS 使用至少 3 次 `profile_iters`，否则“输入规模稳定、容易复现”
只能依赖同一轮中的重复 launch，证据较弱。NCU 默认每个场景只 profile 一个匹配
launch，避免对所有 kernel 进行高开销 replay。

所选 Kernel 或逻辑算子 NCU 完成后，分析程序会生成中文报告，集中汇总
Speed Of Light、Memory Workload Analysis、Compute Workload Analysis 和
Occupancy。NCU replay duration 只属于 profiler 采集过程，不能当作正常推理延迟。

## 近期调试记录

### 2026-07-29：Prefill Batch 拆分导致 NCU 校验失败

**问题现象**

用户请求的逻辑 Batch 可能无法在一个 vLLM scheduler forward 中执行。例如
`BS=128, context=256` 一共有 32768 个 Prefill tokens；当实际生效的
`max_num_batched_tokens=16384` 时，vLLM 会产生多个 scheduler forward。在一次观测中，
它表现为两个实际 Batch 为 `[64, 64]` 的 forward，LM Head 等目标逻辑算子也会随之合法
执行两次。旧校验逻辑假设一个测试场景只有一次目标算子调用，因此会把第二次合法调用
误判为采集异常，导致 Prefill NCU 测试失败。

这里的 `BS=128` 仍然表示用户提交的逻辑 Batch，并不等于一次物理 Kernel launch 的
Batch。拆分数量和每个 forward 的实际 Batch 由 vLLM scheduler 决定，不能在报告中把
逻辑 BS=128 的结果描述成一次完整的物理 BS=128 launch。

**根因**

- Prefill 总 token 数可能超过 `max_num_batched_tokens`；
- vLLM 会将一个逻辑请求集合调度成多个 forward；
- 每个 forward 都可能产生独立的 NVTX range 和 CUDA Kernel launch；
- 原测试只接受单个 forward/单次目标 range，没有区分“用户请求的逻辑 Batch”和
  “scheduler 实际执行的 Batch”。

**解决方案**

- Prefill workload 对 scheduler 产生的所有 forward 逐个进行 metadata 校验；
- 目标逻辑算子的期望 NVTX range 数改为实际 `forward_count`，不再固定为 1；
- NCU 覆盖拆分后所有合法的目标调用，并在结果中同时保存：
  - `logical_batch_size` 和 `logical_token_count`；
  - `profiled_forward_count`；
  - 每个 forward 的实际 Batch 和 token 数；
  - 实际生效的 `max_num_batched_tokens`；
  - `scheduler_split`、拆分原因和指标聚合范围；
- 报告明确标注指标来自单个 forward 还是多个 scheduler forwards。duration、bytes、
  instructions 等可加指标覆盖全部目标 launch，利用率和吞吐率按对应聚合口径展示；
- 未拆分场景继续保留 `single_scheduler_forward` 标记，便于和拆分场景区分。

**修复结果**

合法的 vLLM Prefill 调度拆分不再被判为测试失败。报告既保留用户请求的逻辑 BS，也记录
NCU 真正测到的各个物理 forward，避免把拆分后的结果错误解释为单次大 Batch Kernel。

### 2026-07-29：共享 GPU 显存波动导致 NSYS 矩阵中断

**问题现象**

多人共享服务器 GPU 时，其他进程可能在 vLLM 的 KV Cache 显存测量期间申请或释放显存。
如果初始化前后的空闲显存基线发生变化，vLLM 无法可靠计算 KV Cache 大小，会主动退出。
这并不表示“GPU 上只要有其他进程就一定失败”，而是测试初始化窗口内发生显存变化时
存在失败风险。旧 detailed NSYS 流程会把这个瞬时错误直接计为场景失败，且可能中断或
污染整个测试矩阵的完成状态。

**解决方案**

- 每个 NSYS 场景启动前通过 `nvidia-smi` 连续采样目标 GPU 的空闲显存；
- 默认要求连续 3 个样本的波动不超过 64 MiB，最长等待 60 秒；
- 识别 vLLM KV Cache/memory profiling 的显存基线变化错误；
- 命中该错误后等待显存重新稳定，只重试当前场景，默认额外重试 2 次、间隔 5 秒；
- 一个场景最终失败时继续执行其他场景，不丢失已经完成的矩阵进度；
- 在 `scenario_status.json` 中记录每个场景的显存窗口、尝试次数、最终状态、错误分类和
  日志路径，并保留 `*_nsys_attemptN.log`；
- `--continue-existing` 只有在 `.nsys-rep`、SQLite 和 workload metadata 都完整时才
  跳过场景；残缺场景会重新采集，已有完整场景不会重复运行。

**修复结果**

共享 GPU 上的瞬时显存干扰会被自动等待和场景级重试，不再让整个矩阵立即失败。如果显存
长期不稳定或重试耗尽，工具仍会如实返回未完整成功，但会保留其他已完成场景以及精确的
失败原因，后续可用 `--continue-existing` 断点续跑。

## 常用交互命令

| 命令 | 作用 |
|---|---|
| `/help` | 查看帮助 |
| `/API` | 查看当前模型和 API 端点，不显示 Key |
| `/changeapi` | 修改当前进程的 API 配置 |
| `/skill` | 查看性能测试 Skill |
| `/tool` | 查看 Agent 可调用的受控工具 |
| `/workspace` | 查看已有 runs/results |
| `/progress` | 查看最近任务状态 |
| `/ui` | 启动交互式结果分析 UI |
| `/quit` | 退出 |

## 单独启动分析 UI

已有测试结果时，可以不启动对话 Agent，直接打开浏览器分析界面：

```bash
python -m testagent.analysis_ui --results-root results
```

远程服务器或无桌面环境中：

```bash
python -m testagent.analysis_ui \
  --results-root results \
  --host 0.0.0.0 \
  --port 7860 \
  --no-browser
```

开放监听地址前，请结合服务器防火墙或 SSH 端口转发限制访问范围。

## 运行产物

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

results/<run-id>/
├── smoke/
├── single_model_<model>_cuda_graph_test/
├── single_model_<model>_host_GPU_test/
└── single_model_<model>_module_test/

results/detailed_kernel_<timestamp>_<model>/
├── manifest.json
├── scenario_status.json             # 场景级成功/失败、显存稳定窗口和重试记录
├── nsys/                         # 每场景 .nsys-rep 和 .sqlite
├── raw/
├── logs/
├── kernel_analysis/
│   ├── kernel_instances.csv      # 每一次 kernel launch
│   ├── kernel_inventory.csv      # 全部聚合 kernel
│   ├── kernel_recommendations.csv
│   ├── module_scenarios.csv      # Attention / MLP / LM Head 模块占比
│   ├── module_importance.csv     # 跨场景模块重要性
│   ├── logical_operator_scenarios.csv
│   ├── logical_operator_importance.csv
│   ├── logical_operator_kernels.csv
│   │                              # 逻辑算子到具体 CUDA Kernel 的完整展开
│   ├── kernel_inventory_report.md
│   ├── validation.json
│   ├── timeline_artifacts.csv
│   └── charts/*_all_kernels.svg
└── kernel_ncu/<selected-kernel>/
    ├── selected_kernel_summary.csv
    ├── selected_kernel_metrics.csv
    ├── scenario_status.csv
    └── reports/*.ncu-rep

results/logical_operator_ncu_<timestamp>_<model>/
└── kernel_ncu/logical_<operator>_layer<index>/
    ├── logical_operator_summary.csv
    ├── logical_operator_metrics.csv
    └── reports/*.ncu-rep
```

- `runs/` 保存计划、状态、验证结果和日志；
- `results/` 保存 CSV、SVG、NSYS/NCU 报告和分析文档；
- 两个目录是本地实验产物，不应提交到代码仓库；
- 只有 validity gate 通过的结果才能用于性能结论。

## 高级命令

```bash
# 查看内置 Skill
python -m testagent skills

# 查看一个计划将执行的确定性命令
python -m testagent preview runs/<run-id>/plan.json

# 重新执行 preflight 和 dry-run，不启动正式采集
python -m testagent run runs/<run-id>/plan.json

# 显式批准并执行/恢复正式实验
python -m testagent run runs/<run-id>/plan.json --execute

# 查看 run 状态
python -m testagent status runs/<run-id>
```

## 常见问题

### 没有发现模型

确认 `MODEL_ROOT` 是绝对路径，并且其子目录包含 `config.json`、tokenizer 和权重。
也可以直接使用 `--model-root /absolute/path/to/models`。

### 没有发现 GPU

运行 `nvidia-smi` 检查驱动和容器 GPU 映射。Agent 会把显存占用超过 1 GiB 或利用率
超过 10% 的 GPU 标记为繁忙，并在正式执行前提示干扰风险。

### API 调用失败

检查 Key、模型 ID 和 Base URL 是否属于同一个服务。兼容服务通常需要包含 `/v1`，
但应以服务商文档为准。

### preflight 报告缺少 NSYS/NCU

如果目标只需要吞吐和延迟，选择 `benchmark` 即可。如果确实要做 Host/GPU、模块或
kernel 分析，请先安装相应 NVIDIA profiler，并确认 `nsys` 或 `ncu` 在 `PATH` 中。

### 显存不足

减小 Batch Size、context/output length、`max_model_len` 或
`gpu_memory_utilization`。不要在 GPU 上有其他任务时直接比较性能结果。

## 安全与结果边界

- LLM 只返回结构化计划和工具选择，不能直接生成任意 Shell；
- 所有实验命令由本地适配器确定性构造；
- 正式 GPU 采集需要用户明确确认；
- API Key 不进入 run、日志和结果目录；
- NCU replay 时间不能当作正常推理延迟；
- Model-level Roofline 的 FLOPs/bytes 是理论估算，不是硬件计数器实测；
- 验证失败的结果会被标记为不可用于性能结论。
