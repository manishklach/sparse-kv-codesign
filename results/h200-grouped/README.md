# Per-KV-head NVFP4 replay on H200

This benchmark reuses the four [64K Llama attention snapshots](../llama64k/README.md) at batch 1. It mean-centers keys from the first 512 tokens, applies an orthogonal rotation to queries and the quantized key path, packs K/V as NVFP4, and keeps four BF16 sinks. The benchmark builds page extrema from dequantized keys in the same basis. All three paths share the packed cache, query preparation, and sink merge.

The [CUDA selector](../../cuda/quest_pages.cu) ranks either one shared list or eight independent KV-head lists. A view of the existing packed allocation exposes each physical page/head pair as a page for one of eight virtual sequences. The paged decoder consumes the independent tables in one launch. This preserves separate reads for each head and requires no payload copy or upstream kernel patch. At full budget, the grouped path reproduced the dense output exactly on all four snapshots at the tested split count. CUDA scores matched the independent tensor reference, and all 64 checked sparse outputs matched their masked reference within 0.00294 normalized max error.

## Batch-1 attention latency

Microseconds per attention call. Each entry is the median across four snapshots. For each snapshot use the fastest measured combined split count and the same split count for the corresponding preselected replay. Each CSV row represents 60 interleaved CUDA graph replays following an L2 eviction read.

| Path | Page budget | Preselected attention | Selector alone | Selection + attention |
| --- | ---: | ---: | ---: | ---: |
| Dense NVFP4 | 100% | — | — | 45.90 |
| Shared Quest-style | 5% | 19.54 | 37.68 | 51.56 |
| Shared Quest-style | 10% | 22.41 | 37.54 | 54.43 |
| Per-KV-head Quest-style | 5% | 19.84 | 39.83 | 54.25 |
| Per-KV-head Quest-style | 10% | 22.83 | 40.46 | 57.90 |

The per-head decode kept the 5% and 10% budgets without reading the union for every head. Its preselected latency was close to the shared path, and its selector cost exceeded the available headroom. The selector measures scoring, top-k, sorting, and physical ID mapping. The combined timing includes query preparation. Timings exclude prefill, online metadata maintenance, weight reads and serving TPOT. Separate timing medians need not add up to the combined median.

## Output agreement

Relative L2 against dense NVFP4 over the same packed cache, with lower values indicating closer agreement.

| Snapshot | Shared 5% | Per head 5% | Shared 10% | Per head 10% |
| --- | ---: | ---: | ---: | ---: |
| Retrieval layer 8 | 0.393 | 0.660 | 0.317 | 0.638 |
| Retrieval layer 24 | 0.627 | 0.619 | 0.618 | 0.386 |
| Synthesis layer 8 | 0.701 | 0.674 | 0.613 | 0.588 |
| Synthesis layer 24 | 0.357 | 0.323 | 0.331 | 0.292 |

Per-head ranking reduced error in six of eight cases. The two retrieval layer 8 regressions differ from the earlier BF16 offline comparison. This run includes cache quantization, rotation, key centering, and FP16 extrema, so the difference cannot be attributed to quantization alone. These attention snapshots do not measure answer accuracy.

## Reproduction and cost

Use the [pinned upstream environment](../h200-baseline/README.md), the trace files from [Llama capture](../llama64k/README.md) and the [benchmark driver](../../bench/grouped_llama.py).

```sh
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=4
export PYTHONPATH="$(realpath ../kv4-hopper)"
mkdir -p runs/h200-grouped
python -u bench/grouped_llama.py runs/h200-grouped/timings.csv runs/llama64k/*.bf16.gz
```

The [CSV](timings.csv) contains all 156 timing rows and the [environment log](environment.log) records the toolchain. The temporary H200 ran for approximately 8 minutes 51 seconds at $5.29/hour, or about **$0.78 in estimated compute**. Runpod confirmed its removal after transfer.
