# Preselected sparse NVFP4 on H200

The [C++ adapter](../../cuda/preselected_pages.cpp) builds a compact CUDA block table from sorted logical page IDs. The upstream Hopper paged decode kernel uses the corresponding physical IDs to read from the existing NVFP4 allocation. Dense and sparse use the same kernel, query preparation, and BF16 sink merge. The sparse path changes the page table and active length without copying packed KV payload.

## Results

One Runpod H200 SXM in US-NC-1 with synthetic tensors using Llama-3.1-8B head geometry. Times are microseconds per attention call at batch 1.

| Context | Dense NVFP4 | 5% pages | 5% speedup | 10% pages | 10% speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 65,536 | 46.05 | 19.26 | 2.39× | 22.40 | 2.06× |
| 131,072 | 68.67 | 22.50 | 3.05× | 25.98 | 2.64× |

The physical layout is shuffled and shared across cases. For each of three seeds, the 5% selection is nested inside the 10% selection. Each selection includes the partial final page inside the rounded-up budget. At 64K, this selects 52 or 103 of 1,024 pages. At 128K, it selects 103 or 205 of 2,048 pages. Four BF16 sink tokens remain outside the NVFP4 cache in every case.

Each CSV row is the median of 60 CUDA graph replays at one split count. Replays rotate the starting case and read a 256 MiB buffer before timing to evict L2. The table takes the best of six split counts per seed and then the median across seeds. The [raw CSV](timings.csv) retains all 108 rows. Selection and block-table construction occur before timing. These timings cover attention and exclude model weights, selector overhead, and serving TPOT. Read traffic is implied by the page IDs and active length rather than measured with hardware counters.

At both contexts the all-pages adapter produced identical tables, lengths, and CUDA outputs to the dense call at the same split count. Every timed configuration passed the FP32 masked attention reference check on dequantized NVFP4 and the original BF16 sinks. The largest absolute output error normalized by the maximum absolute reference value was 0.003472. This validates the selected-page computation. Model quality with real page selections remains unmeasured.

## Reproduction

Use the CUDA toolkit and PyTorch versions recorded in [environment.log](environment.log), with Ninja available. The run used `runpod/pytorch:2.2.0-cu1281-torch291-ubuntu2404`.

```bash
git clone https://github.com/thomaszhang2661/kv4-hopper.git ../kv4-hopper
git -C ../kv4-hopper checkout a24c3c82dd8067c9df3c7eb41540f2a1ddf9fce4
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=4
export PYTHONPATH="$(realpath ../kv4-hopper)"
mkdir -p runs/h200-preselected
python -u bench/preselected_hopper.py runs/h200-preselected/timings.csv
```
