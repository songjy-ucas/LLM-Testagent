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

## 主要能力

- 自然语言、多轮对话式实验规划；
- 自动发现本地 Hugging Face 格式模型和 NVIDIA GPU；
- dense 与 Qwen2-MoE 推理性能测试；
- 端到端吞吐量和延迟 benchmark；
- NSYS Host/GPU 时间分解；
- Prefill/Decode 的 Attention、MLP、router、MoE 模块归因；
- metadata-validated NCU kernel 硬件计数器采集；
- 结果有效性硬门控，验证失败的数据不会用于性能结论；
- Model-level Roofline、趋势图、CSV 和 Markdown 报告；
- 浏览器交互式分析 UI；
- dry-run 与正式执行双重确认，LLM 不能直接生成和执行任意 Shell。

## 测试层级

| 层级 | 解决的问题 | 额外依赖 |
|---|---|---|
| `benchmark` | 端到端吞吐、延迟以及 BS/context/decode 趋势 | PyTorch、vLLM |
| `host-gpu` | Host 调度、GPU busy、框架开销近似 | NVIDIA Nsight Systems |
| `module-nsys` | Prefill/Decode 的模块级 GPU 时间归因 | NVIDIA Nsight Systems |
| `strict-ncu` | DRAM、L2、SM、Tensor Core 和代表 kernel 行为 | NVIDIA Nsight Compute |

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

- `host-gpu` 和 `module-nsys` 需要命令行可用的 `nsys`；
- `strict-ncu` 需要命令行可用的 `ncu`；
- 当前 strict NCU 流程优先使用经过项目验证的 CUDA 12.4 NCU；其他位置可以通过
  `NCU_BIN` 指定；
- 安装和兼容性请参考
  [NVIDIA Nsight Systems](https://developer.nvidia.com/nsight-systems/get-started)和
  [NVIDIA Nsight Compute](https://developer.nvidia.com/tools-overview/nsight-compute/get-started)。

如果只使用端到端 `benchmark`，无需安装 NSYS 和 NCU。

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
```

Agent 会先生成计划，再分别询问：

1. 是否执行 preflight 和 dry-run；
2. dry-run 通过后，是否启动正式 GPU 采集。

未得到第二次确认时不会运行正式性能实验。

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
