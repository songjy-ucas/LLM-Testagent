# Module NSYS workflow

Use this stage for Prefill/Decode module attribution. Dense models expose
Attention/MLP. Qwen2-MoE exposes Attention/router/fused-MoE expert ranges and,
when visible to Python, shared-MLP ranges.

The workflow runs eager mode because CUDA Graph replay bypasses Python module
boundaries used for NVTX labeling. Do not substitute module timing for CUDA
Graph end-to-end latency.

## Collect, validate, and analyze

```bash
python scripts/run_stage.py module-nsys \
  --model-dir /absolute/model/path \
  --results-root /absolute/results/root \
  --batch-sizes 1,16,64,128,256 \
  --input-lens 512,1024,2048 \
  --output-lens 128,512,1024 \
  --gpus 0,2,3,4,5

python scripts/validate_results.py module-nsys --result-dir <module-result-dir>
python scripts/run_stage.py analyze-module \
  --model-dir /absolute/model/path \
  --results-root /absolute/results/root
```

The measured time is correlated GPU kernel/memcpy/memset duration, not the Python NVTX wall interval. Estimated FLOPs and logical bytes are algorithmic quantities, not measured HBM traffic.

For MoE models, `router` and `moe` are reliable Python/NVTX boundaries. `moe`
is the fused experts block as executed by vLLM; dispatch/combine are usually
inside fused/custom kernels and must be explained from strict NCU kernel names
and `moe_kernel_role`, not from separate Python module rows.

Check real phase call counts before dividing module totals by output length. When KV capacity forces scheduler splitting, submitted BS does not equal each forward's active batch, and `module total / output length` no longer approximates one synchronized full-batch Decode step.

Attention/MLP/router/MoE do not cover residual/RMSNorm, embedding, final norm, LM head, logits, sampling, and runtime state updates. Do not diagnose missing coverage as parser loss without checking these explicit boundaries.
