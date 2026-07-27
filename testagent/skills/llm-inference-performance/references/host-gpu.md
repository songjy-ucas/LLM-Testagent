# Host/GPU NSYS workflow

Use this stage to separate the profiled `generate` wall interval into GPU busy time and a Host/framework approximation while retaining CUDA Graph execution.

## Required definition

```text
GPU busy = union(CUDA Graph activity intervals ∪ CUDA kernel intervals)
Host/framework approximation = NVTX range wall time - GPU busy
```

Use the time union so overlapping Graph and kernel intervals are not double-counted. The Host term includes scheduling, synchronization waits, and GPU idle gaps; it is not pure CPU function time.

## Collect, validate, and analyze

```bash
python scripts/run_stage.py host-gpu \
  --model-dir /absolute/model/path \
  --results-root /absolute/results/root \
  --batch-sizes 1,16,64,128,256 \
  --input-lens 512,1024,2048 \
  --output-lens 128,512,1024 \
  --gpus 0,2,3,4,5

python scripts/validate_results.py host-gpu --result-dir <host-gpu-result-dir>
python scripts/run_stage.py analyze-host-gpu \
  --model-dir /absolute/model/path \
  --results-root /absolute/results/root
```

Compare only with a CUDA Graph baseline using the same model and exact BS/context/decode controls. A difference inside ±10% is a consistency check, not proof that profiler overhead is zero. Prefer a same-GPU, same-workload profiled/unprofiled control when a discrepancy affects the conclusion.

