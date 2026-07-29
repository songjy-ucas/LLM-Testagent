---
name: llm-inference-performance
description: Plan, run, validate, analyze, and report layered local vLLM inference performance experiments using end-to-end CUDA Graph benchmarks, Host/GPU NSYS tracing, eager Attention/MLP NSYS attribution, and metadata-validated NCU profiling. Use when Codex needs to benchmark a local model, compare batch/context/decode settings, diagnose inference bottlenecks, analyze existing Week 2/TestAgent artifacts, or produce an evidence-backed performance report.
---

# LLM Inference Performance

Use deterministic scripts for measurement and metric calculation. Use reasoning only to select stages, interpret validated outputs, diagnose anomalies, and communicate limits.

## Select the minimum sufficient workflow

- For latency, throughput, batching, CUDA Graph, or model-level Roofline questions, use `benchmark` and `analyze-benchmark`.
- For Host scheduling versus GPU busy time, add `host-gpu` and `analyze-host-gpu`.
- For Prefill/Decode Attention/MLP attribution, use `module-nsys` and `analyze-module`.
- For Qwen2-MoE, `module-nsys` exposes Attention, router, fused-MoE experts, and visible shared-MLP ranges; dispatch/combine are fused-kernel substeps and require NCU kernel evidence.
- For actual DRAM/L2/SM/Tensor metrics, KV-cache bottlenecks, or MoE dispatch/combine evidence, use `strict-ncu` only on representative cases.
- For a whole-model CUDA operator survey, use the independent
  `scripts/profile_detailed_kernels.py` / `ProfileDetailedKernels` workflow.
  It owns its NSYS collection, Timeline, SQLite parser, exhaustive SVG/CSV and
  report, and does not call the older `module_analysis.py`. Rank candidates by
  cumulative duration, invocation count, and reproducibility before selecting
  NCU targets.
- Run `scripts/profile_ncu_kernel.py` (or `ProfileSelectedKernel`) only after
  the user chooses one candidate/kernel and explicit phase/BS/context/decode
  scenarios. The Agent tool creates a request first and requires a
  second local confirmation before NCU replay. For multiple batch sizes,
  select up to one idle GPU per distinct BS: the script keeps every BS group
  serial on one GPU and runs different GPU queues concurrently.
- To compare one stable model call site across shapes, use
  `scripts/profile_ncu_logical_operator.py` (or `ProfileLogicalOperator`).
  Select the operator from `logical_operator_importance.csv`, lock one
  representative layer by NVTX, and let each scenario expose its actual CUDA
  kernel. This path does not require a per-shape NSYS candidate.
  It uses the same BS-grouped multi-GPU schedule.
- For existing results, validate and analyze without launching a GPU workload.
- Do not automatically run every stage. Escalate from coarse to fine only when the research question requires it.

Read the matching reference before running a stage:

- End-to-end: [references/end-to-end.md](references/end-to-end.md)
- Host/GPU: [references/host-gpu.md](references/host-gpu.md)
- Module NSYS: [references/module-nsys.md](references/module-nsys.md)
- Strict NCU: [references/strict-ncu.md](references/strict-ncu.md)
- Detailed kernel funnel: [references/detailed-kernel.md](references/detailed-kernel.md)
- Experiment/output contract: [references/experiment-contract.md](references/experiment-contract.md)
- Validity gates and metric meanings: [references/validation-rules.md](references/validation-rules.md)

## Execute the workflow

1. Resolve the exact local model directory and research question. Preserve BS, context, decode, execution mode, dtype, repetitions, GPU mapping, and profiler scope as explicit controls.
2. Run `scripts/preflight.py` with the shared vLLM Python environment. Do not start collection if it reports `failed`.
3. Run a smoke test for a new model/environment. Skip it only when a recent compatible smoke result already exists.
4. Print and inspect a collection command with `scripts/run_stage.py <stage> --dry-run --print-command ...` before a costly run.
5. Run the requested collection stage. Use `--continue-existing` only when the existing manifest has compatible controls.
6. Immediately run `scripts/validate_results.py`. Treat nonzero exit status or `usable_for_performance_conclusions=false` as a hard stop.
7. Run the stage analysis only after validation succeeds.
8. Explain findings with direct paths to the manifest, validated CSV, derived figure, and report. State execution-mode differences and sampling limits.

### Detailed kernel funnel

1. Collect one or more exact BS/context/decode combinations with
   `ProfileDetailedKernels`. This is a separate eager whole-inference NSYS
   workload, not an `analyze-module` derivative. Use `profile-iters>=3` when
   stability is part of the selection criterion.
2. Read `kernel_analysis/kernel_inventory_report.md`,
   `module_scenarios.csv`, `logical_operator_importance.csv`,
   `logical_operator_kernels.csv`, and
   `kernel_recommendations.csv`. Use the logical-operator kernel hierarchy to
   distinguish a stable model call site from the one or more concrete CUDA
   kernels selected inside it.
   Logical operators are ranked by cross-scenario phase share; concrete
   kernels retain the duration/frequency/reproducibility score.
3. Choose the experiment identity:
   - exact CUDA implementation: select a `candidate_id` and observed scenarios;
   - stable model call site: select a recommended `logical_operator` and any
     validated scenario matrix.
4. For exact-kernel work, use selected-kernel NCU with exact name filtering and a
   metadata-validated Prefill/Decode target. Default to one matching launch per
   scenario to keep replay cost bounded.
5. For cross-shape logical work, use representative-layer NVTX filtering
   without `--kernel-name`; retain each scenario's actual kernel names.
6. Interpret `selected_kernel_summary.csv` and
   `selected_kernel_metrics.csv` as hardware-counter evidence only. Run
   `scripts/analyze_kernel_ncu.py` for the complete Speed Of Light, Memory
   Workload, Compute Workload and Occupancy summary. Never use NCU replay
   duration as serving latency.

Use this command shape; pass stage-specific matrix arguments after the common arguments:

```bash
"$VENV_DIR/bin/python" scripts/run_stage.py benchmark \
  --model-dir "$MODEL_ROOT/Llama-3.2-1B" \
  --results-root /data/workspace/songjunyi/week3/TestAgent/results \
  --dry-run --print-command \
  --batch-sizes 1,16 --input-lens 512 --output-lens 256 --gpus 0,2
```

## Enforce safety and evidence boundaries

- Never use Week 2's first `ncu_decode_step` target-selection workflow for BS trends. It did not guarantee the requested active batch and is intentionally absent from this Skill.
- Never reinterpret an invalid result as valid. Preserve invalid artifacts for diagnosis and exclude them from charts and conclusions.
- Never compare eager and CUDA Graph timing as if they were the same execution path.
- Never describe `NVTX wall time - GPU activity union` as pure CPU execution time.
- Never treat NSYS algorithmic byte estimates as measured HBM traffic; require NCU for hardware bytes.
- Never treat NCU replay duration as normal end-to-end latency.
- Never silently reduce a requested BS, change context/decode, enable prefix caching, or reuse an incompatible manifest to make a run succeed.
- Do not delete or overwrite raw profiler reports without explicit user authorization. Prefer a new result root or compatible continuation.
- If a local anomaly would affect the conclusion, repeat it on the same GPU 3–5 times with randomized order before asserting a hardware trend.

## Report completion

Report separately:

- completed and validated stages;
- failed or excluded stages and exact reasons;
- key measurements and evidence files;
- conclusions supported by the data;
- unresolved confounders, including GPU identity, repetitions, clock/temperature, scheduler splitting, and execution mode;
- the smallest next experiment needed to resolve uncertainty.
