# Detailed CUDA kernel workflow

This workflow answers three separate questions in order:

1. Which CUDA kernels occur in a complete vLLM inference scenario, and where
   does GPU time accumulate?
2. Which stable logical operators are important on average across the scenario
   matrix?
3. Should NCU study one exact CUDA function, or compare one logical operator
   while allowing the concrete function to vary with shape?

Do not reverse the order or run NCU across every discovered kernel.

## NSYS inventory

`ProfileDetailedKernels` / `profile_detailed_kernels.py` launches its own
eager, single-GPU vLLM workload and records a Timeline with scenario, Prefill
and Decode NVTX ranges. It does not invoke or consume `module_analysis.py`.
The workload adds module ranges for `attention`, `mlp`, and `lm_head`, plus
logical call-site ranges for `qkv_proj`,
`rotary_embedding`, `attention`, `o_proj`, `gate_up_proj`, `activation`, and
`down_proj`. `compute_logits()` inherits the preceding Prefill/Decode phase
and is also exposed as the `lm_head` logical operator; sampling remains
outside that module. After collection, `kernel_inventory.py` correlates each CUDA
kernel through its runtime/driver correlation ID and writes:

- `kernel_analysis/kernel_instances.csv`: every correlated launch;
- `kernel_analysis/kernel_inventory.csv`: all scenario/phase/kernel totals;
- `kernel_analysis/kernel_recommendations.csv`: ranked NCU candidates;
- `kernel_analysis/module_scenarios.csv`: per-scenario Attention, MLP and
  LM Head module duration, phase share and kernel variants;
- `kernel_analysis/module_importance.csv`: cross-scenario module importance;
- `kernel_analysis/logical_operator_scenarios.csv`: per-scenario logical
  operator duration, phase share, and concrete kernel variants;
- `kernel_analysis/logical_operator_kernels.csv`: the complete per-scenario
  hierarchy from each logical operator to every concrete CUDA kernel child,
  including calls, duration, share of the parent operator, and share of the
  phase;
- `kernel_analysis/logical_operator_importance.csv`: cross-scenario mean,
  median, maximum share, coverage, and NCU recommendation;
- `kernel_analysis/kernel_inventory_report.md`: readable summary;
- `kernel_analysis/timeline_artifacts.csv`: `.nsys-rep`, SQLite and optional
  Perfetto paths.
- `kernel_analysis/charts/*_all_kernels.svg`: exhaustive duration chart for
  every aggregated kernel in each scenario/phase, without an `Other` bucket.
- `kernel_analysis/charts/*_logical_operator_kernels.svg`: hierarchical
  per-scenario charts showing each logical operator and all CUDA kernels
  launched by that call site.
- `scenario_status.json`: per-scenario collection state, retry count,
  memory-stability windows, failure class, and the final attempt log.

Each BS/context/decode combination has its own `.nsys-rep`, which is the
authoritative interactive Timeline. Perfetto JSON
is optional because it can be much larger.

On a shared GPU, the collector samples free memory before every scenario and
waits for a stable window. If vLLM aborts initialization with its explicit
`Error in memory profiling` assertion because another process changed memory,
the collector waits again and retries only that scenario. Resume mode treats a
scenario as complete only when the workload metadata says `completed`, the
`.nsys-rep` exists, and the exported SQLite contains both NVTX and CUDA kernel
tables. A failed-startup `.nsys-rep` alone is never considered complete.

The ranking is local to each phase/scenario:

```text
priority = 55% cumulative-duration score
         + 25% invocation-frequency score
         + 20% reproducibility score
```

Reproducibility combines the dominant launch-config fraction and timing
variation. With one profile iteration, timing stability may only use repeated
same-config calls and must be labeled weaker evidence. Use at least three
profile iterations before making a strong stability claim.

NSYS duration sums are not wall-clock latency, and one framework operator may
expand into several CUDA kernels.

The logical-operator average uses every scenario in the same phase. A missing
operator contributes zero rather than disappearing from the denominator.
Recommend logical-operator NCU when mean phase share is at least 5%, maximum
share is at least 15%, or the operator ranks first in at least one scenario.
These thresholds are a transparent prioritization policy, not a physical law.

Old `.nsys-rep` files collected before logical NVTX instrumentation cannot be
retrospectively assigned to `qkv_proj` versus `o_proj` merely from a GEMM
kernel name. Re-run the detailed NSYS matrix once to create the logical
importance table.

## User selection and selected-kernel NCU

Require:

- `candidate_id` from the inventory, or a user-supplied exact kernel function;
- phase: Prefill or Decode;
- Batch Size;
- context length;
- decode length from the independent NSYS scenario (`>=2` for Decode);
- one or more exact scenario combinations.

For Decode, the tool derives `prior_decode_tokens=decode_len-1` and profiles
the scenario's final single-token Decode forward. `decode_len=1` contains only
Prefill/first-token work and is therefore not a valid Decode target.

`ProfileSelectedKernel` resolves the candidate to an NCU kernel selector,
shows the complete request, and requires explicit confirmation before running.
The profiler filters one metadata-validated target phase by exact kernel name
and defaults to one matching launch per scenario.

A candidate is shape-specific. Only request phase/BS/context/decode
combinations in which the exact kernel was observed by the independent NSYS
inventory. A different shape may select a different GEMM implementation even
when it belongs to the same framework operator. Unobserved combinations are
rejected before NCU instead of being treated as valid empty measurements.

Selected-kernel NCU collects these complete Nsight Compute sections:

- `SpeedOfLight`
- `MemoryWorkloadAnalysis`
- `ComputeWorkloadAnalysis`
- `Occupancy`

Outputs are stored under:

```text
<module-result>/kernel_ncu/<kernel-slug>/
├── manifest.json
├── scenario_status.csv
├── selected_kernel_summary.csv
├── selected_kernel_metrics.csv
├── reports/*.ncu-rep
├── csv/*_raw.csv
├── metadata/*.json
└── logs/*.log
```

Run `analyze_kernel_ncu.py --result-dir <detailed-kernel-result>` after
collection. It reads the raw NCU pages directly and writes a four-section
summary, a complete numeric-metric long table, a Markdown analysis and an SVG
overview under `kernel_ncu/analysis/`. By default it excludes older raw files
that do not contain all four sections.

If NCU reports no matching kernel, record `no_kernel_match` in
`scenario_status.csv`, continue other requested scenarios, and do not broaden
the filter automatically. Return to the NSYS inventory, inspect
`kernel_short_name` and `kernel_demangled_name`, and ask the user before
changing the selector. Workload initialization failures are recorded
separately as `workload_failed`.

## Logical-operator NCU across shapes

Use `ProfileLogicalOperator` / `profile_ncu_logical_operator.py` when the
research question is how the same model call site changes with
BS/context/decode. The profiler:

- selects one logical operator and one representative layer;
- validates the exact Prefill or Decode target metadata;
- filters with `--nvtx-include
  ncu_logical_<phase>_<operator>_layer<index>/`;
- does not pass `--kernel-name`;
- records every concrete kernel selected inside that call site for every
  scenario;
- distinguishes the requested logical batch from the actual scheduler
  forwards, including per-forward batch sizes and token counts;
- records whether Prefill was split by `max_num_batched_tokens` and labels
  metrics aggregated across multiple forwards;
- collects Speed Of Light, Memory Workload Analysis, Compute Workload Analysis
  and Occupancy.

This path does not require a per-shape NSYS candidate. It also does not mix
different Linear call sites: `qkv_proj`, `o_proj`, `gate_up_proj`, and
`down_proj` have distinct NVTX identities. `lm_head` uses layer index 0 as a
stable non-layered output-projection identity and profiles `compute_logits()`
after the validated Prefill/Decode model forward. It still requires an initial
multi-scenario NSYS study when evidence-based importance ranking is desired.

For example, logical `BS=128, context=256` with
`max_num_batched_tokens=16384` may be reported as two scheduler forwards with
actual batches `[64,64]`. The logical-operator summary CSV and Markdown report
must retain both views and state that additive NCU counters cover both
forwards; they must not describe the result as one physical BS=128 launch.
