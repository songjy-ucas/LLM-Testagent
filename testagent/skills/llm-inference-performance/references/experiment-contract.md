# Experiment and output contract

## Inputs

Record these controls before collection:

- absolute model directory and model config;
- research question and selected stages;
- batch sizes, input/context lengths, output/decode lengths;
- dtype, maximum model length, GPU memory utilization;
- warmup and measurement/profile repetitions;
- physical GPU assignment;
- eager or CUDA Graph execution mode;
- prefix caching and vLLM multiprocessing state;
- NSYS/NCU tool version and profiler scope.

Do not silently mutate an input after preflight. If resource pressure requires a different matrix, create or obtain approval for a revised plan.

## Default paths

The Skill resolves paths through `scripts/testagent_paths.py`:

- model root: `$MODEL_ROOT`, otherwise `<workspace>/test_model`;
- result root: `$TESTAGENT_RESULTS_ROOT`, otherwise `week3/TestAgent/results`;
- workspace root: `$TESTAGENT_WORKSPACE_ROOT`, otherwise inferred from the Skill location.

All copied scripts are relocatable and must not depend on `week2/code`.

## Result hierarchy

Collection keeps the Week 2 result naming so copied analyzers remain compatible:

```text
results/
├── smoke/
├── single_model_<model>_cuda_graph_test/
├── single_model_<model>_host_GPU_test/
└── single_model_<model>_module_test/
```

Treat manifests and raw JSON/SQLite/`.nsys-rep`/`.ncu-rep` as source artifacts. Treat analysis CSV, SVG, and Markdown as regenerable derivatives.

## Supported model boundary

End-to-end collection is architecture-agnostic when vLLM can load the model. Module and strict NCU workflows currently patch Llama, Qwen2 dense, and Qwen2-MoE model classes. For Qwen2-MoE, Python/NVTX module attribution exposes Attention, router, and fused-MoE expert ranges; dispatch/combine are fused-kernel substeps and must be interpreted from `ncu_strict_phase_kernels.csv` kernel names/roles rather than claimed as separate Python module ranges. Other architectures require explicit validation before use.
