# End-to-end CUDA Graph workflow

Use this stage for latency, throughput, batch scaling, context/decode scaling, CUDA Graph, and model-level Roofline questions.

## Collect

Run the shared vLLM Python environment:

```bash
python scripts/run_stage.py benchmark \
  --model-dir /absolute/model/path \
  --results-root /absolute/results/root \
  --batch-sizes 1,16,64,128,256 \
  --input-lens 512,1024,2048 \
  --output-lens 256,512,1024 \
  --gpus 0,2,3,4,5
```

The wrapper defaults to the `_cuda_graph_test` result suffix. Add `--enforce-eager` only for an explicitly requested control experiment and keep it in a separate suffix/root.

## Validate and analyze

```bash
python scripts/validate_results.py benchmark --result-dir <result-dir>
python scripts/run_stage.py analyze-benchmark \
  --model-dir /absolute/model/path \
  --results-root /absolute/results/root
```

Require every matrix row to be present and `status=passed`. Read `manifest.json` before comparing runs. The model-level Roofline uses estimated algorithmic FLOPs/bytes divided by end-to-end latency; it is not an NCU hardware-counter result.

Three repetitions are suitable for a broad scan, not a stable P95 estimate. Repeat conclusion-critical points at least 3–5 times on the same GPU; use 20–30 repetitions when making a latency-tail claim.

