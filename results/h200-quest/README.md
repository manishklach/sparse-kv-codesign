# Quest-style page selection on H200

The [CUDA extension](../../cuda/quest_pages.cu) implements the [Quest min/max scoring rule](https://proceedings.mlr.press/v235/tang24l.html). For each page and query head, it sums the larger of the products of each query channel with the corresponding minimum and maximum key. This prototype takes the largest score across all query heads and supplies one shared page list to the existing paged NVFP4 kernel. This shared ranking is a project-specific choice. It does not reproduce Quest's per-head selection.

The GPU computes the scores, selects top-k, sorts selected indices by logical page ID, maps to physical addresses, and emits the compact block table and active length. The partial most recent page stays within the rounded-up budget. Four BF16 sinks remain outside the NVFP4 cache for every path. The selector reads FP16 summaries made from dequantized keys in the rotated basis. They occupy 4 MiB at 64K and 8 MiB at 128K. The benchmark creates summaries once outside the timed path. Online maintenance of summaries remains unmeasured.

## Batch-1 latency

Times are microseconds per attention call on one H200 SXM. Dense, preselected, and combined graphs include query preparation, CUDA attention and the sink merge. Selection alone uses an already prepared query and includes scoring, top-k, sorting, and plan construction. The combined latency is measured directly because cache interactions and timing variance can make it differ from the sum of separate medians.

| Context | Budget | Dense NVFP4 | Same pages preselected | Selector alone | Selection + attention | Dense / combined |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64K | 5% | 45.96 | 19.38 | 38.71 | 52.29 | 0.88× |
| 64K | 10% | 45.96 | 22.79 | 38.50 | 55.85 | 0.82× |
| 128K | 5% | 68.34 | 22.59 | 45.03 | 62.26 | 1.10× |
| 128K | 10% | 68.34 | 25.81 | 62.13 | 82.28 | 0.83× |

Each row summarizes six queries against one synthetic cache per context. For each query, choose the fastest measured split count for dense and combined paths separately. Use the combined path's split count for its preselected comparison. Report the median of these six values. Each [raw CSV](timings.csv) row contains 60 interleaved CUDA graph replays with a 256 MiB L2 eviction read before timing. Model weights, KV writes, online metadata updates, and serving TPOT are outside this benchmark.

## Dense-output agreement

The diffuse workload uses independent random queries. The focused workload adds twice the corresponding key vector from one remote target token to each query group. Each workload has three query seeds per cell. Reported values are median across the three queries at their fastest combined split count. Attention mass is the mean across query heads of the dense softmax probability assigned to retained pages and sinks. Relative L2 is the norm of the sparse-minus-dense output divided by the norm of the dense output.

| Context | Budget | Diffuse mass | Diffuse relative L2 | Focused mass | Focused relative L2 | Focused target pages retained |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64K | 5% | 5.09% | 4.44 | 0.0096% | 1.006 | 0/3 |
| 64K | 10% | 10.08% | 2.97 | 0.0189% | 1.000 | 1/3 |
| 128K | 5% | 5.04% | 4.17 | 0.0184% | 1.009 | 0/3 |
| 128K | 10% | 10.03% | 2.93 | 0.0370% | 1.005 | 0/3 |

CUDA scores matched the tensor reference. The full-budget path matched dense output exactly at the same split count. Every sparse output passed the FP32 masked reference check over its selected pages, with worst normalized maximum error of 0.003810. The large dense-output differences come from the choice of pages on these fixtures. These synthetic cases isolate failure modes of this shared plan. Accuracy on model-generated Q/K/V and downstream tasks remains unmeasured.

## Reproduction

Use the [recorded environment](environment.log) and the same pinned upstream checkout as the [dense baseline](../h200-baseline/README.md). Ninja, PyTorch and a CUDA development toolkit are required. FlashInfer is unnecessary for this benchmark.

```bash
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=4
export PYTHONPATH="$(realpath ../kv4-hopper)"
mkdir -p runs/h200-quest
python -u bench/quest_hopper.py runs/h200-quest/timings.csv
```
