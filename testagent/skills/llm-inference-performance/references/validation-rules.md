# Validity gates and measurement meanings

## Hard gates

Run `scripts/validate_results.py` immediately after collection. A nonzero exit status means the result is not usable for performance conclusions.

The validator enforces:

- end-to-end: exact matrix row count and no failed scenario;
- Host/GPU: exact row count, `cuda_graph_and_kernel_union`, and timing closure;
- module NSYS: eager mode, exact row count, and all four phase/module combinations;
- strict NCU: strict design identifier, exact target count, metadata validation, and actual=requested batch.

Validation is necessary but not sufficient. It proves artifact structure and core contracts, not statistical stability.

## Cross-run checks

Before comparing runs, require matching model, dtype, BS/context/decode, prefix caching, execution mode, synchronization boundary, and sampling definition. Record physical GPU differences. Do not rely on internal closure as external correctness evidence.

## Measurement meanings

| Field | Meaning | Do not claim |
|---|---|---|
| End-to-end latency | Synchronized controlled `LLM.generate` wall time | Online TTFT/TPOT/queue latency |
| GPU busy | Union of GPU activity intervals inside an NVTX range | Sum of all kernel durations or pure compute time |
| Host approximation | NVTX wall time minus GPU activity union | Pure Python/CPU execution time |
| Module GPU ms | Correlated GPU activity duration sum in eager module ranges | CUDA Graph deployment latency |
| Algorithmic bytes | Model-structure traffic estimate | Hardware-measured HBM bytes |
| NCU DRAM/L2 bytes | Hardware counter values during replay | Normal-run end-to-end traffic without scope qualification |
| NCU duration | Replay-profiled target kernel duration | Normal serving latency |

## Anomaly policy

Do not convert a single local reversal into a saturation point or causal conclusion. Check row completeness, active batch, call counts, execution mode, GPU mapping, run order, and measurement count. Repeat conclusion-critical cases on one GPU with randomized ordering and telemetry.
