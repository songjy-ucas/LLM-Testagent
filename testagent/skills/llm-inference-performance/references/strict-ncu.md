# Metadata-validated NCU workflow

Use NCU only for representative Prefill/Decode targets after a coarser benchmark or NSYS result identifies a question. Dense models profile Attention/MLP. Qwen2-MoE profiles Attention/router/fused-MoE targets and reports dispatch/combine evidence through kernel-role heuristics. NCU kernel replay is expensive and its duration is not normal serving latency.

## Collect and validate

```bash
python scripts/run_stage.py strict-ncu \
  --model-dir /absolute/model/path \
  --results-root /absolute/results/root \
  --batch-sizes 1,16,64,128,256 \
  --context-len 512 \
  --prior-decode-tokens 511 \
  --phases decode \
  --gpus 0,2,3,4,5

python scripts/validate_results.py strict-ncu --result-dir <module-result-dir>
python scripts/run_stage.py analyze-strict-ncu \
  --model-dir /absolute/model/path \
  --results-root /absolute/results/root
```

Use `ncu_strict_phase_summary.csv` only after validation. When both phases are collected, also use `ncu_strict_phase_comparison.csv`; a Decode-only run may not produce that wide comparison. `analyze-strict-ncu` writes `ncu_strict_analysis/analysis_report.md`, `ncu_kernel_role_summary.csv`, and `ncu_kernel_role_duration.svg`.

## Hard validity contract

For Decode, require the requested active batch, one query token per request, the exact sequence length and position, unique prefixes, and zero cache-state bridge mismatch. For Prefill, require total actual/query tokens equal `BS × context`, full position coverage, and the expected selected-layer range count.

If any target fails, mark the target invalid and exclude it. Never fall back to the original global-forward-count selection logic.

## Interpretation

- Compare Attention DRAM with theoretical fixed QKV/O weights plus per-request K/V cache reads.
- Compare MLP DRAM with its mostly fixed BF16 weight footprint and activation traffic.
- For MoE, treat `router` as gate/top-k preparation and `moe` as fused experts. Dispatch/combine are inferred from kernel names such as permute/scatter/gather/combine/reduce/sum and should be manually reviewed for important conclusions.
- Use DRAM/L2/SM/Tensor metrics together; one utilization percentage alone does not establish a bottleneck.
- Label any representative-layer × layer-count field as a linear estimate, not a directly measured whole-model value.
