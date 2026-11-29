# NVFP4 oracle and two-stage shortlist

The four [Llama 3.1 8B Instruct snapshots](../llama64k/README.md) were replayed locally at batch 1 and 64K. The [CPU exporter](../../bench/export_nvfp4_oracle.py) rebuilds the cache recipe from the [H200 grouped benchmark](../h200-grouped/README.md). It centers keys using the first 512 tokens, quantizes rotated K and unrotated V with upstream NVFP4 E2M1 codes and E4M3 scales, and keeps the four BF16 sinks in the original basis. The CPU uses the original sink query and reproduces the CUDA butterfly and FP16 rounding for the paged query.

The exporter checks chunked FP4 payload codes and scale bytes against upstream quantization on a deterministic fixture. The replay then evaluates the decoded packed values in double precision. Across the 16 Quest baseline cases, relative L2 differed from the earlier H200 measurements by at most **0.000145**. The comparison uses a reconstructed cache, with no claim of byte-for-byte parity against the earlier GPU allocation.

## Selectors

- **Dense-mass oracle** ranks each KV head's pages by their actual dense softmax mass summed across its four query heads.
- **Shared and per-KV-head Quest** score FP16 minima and maxima in the prepared query basis. The shared variant takes the maximum across all query heads. The per-head variant takes the maximum across the four query heads in each group.
- **Two-stage shortlist** stores 16 evenly spaced FP16 centroid channels per page and KV head. It ranks pages by the maximum projected query dot across the four query heads, then admits twice the final budget. It reranks those candidates by exact QK mass using only candidate keys and the sinks in the normalizer. No dense reference scores enter selection. The offline implementation reuses page log-sum-exp statistics that equal what a candidate-only scan computes.

All paths keep the four sinks and include the latest partial page in both the final budget and the shortlist. The final 5% and 10% budgets are 52 and 103 pages per KV head, with shortlists of 104 and 206.

## Results

Cells show **retained dense mass / relative L2 error** against dense NVFP4. Lower L2 is better. Each row is one captured attention snapshot.

| Snapshot | Budget | Oracle | Shared Quest | Per-head Quest | Shortlist + QK |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Retrieval layer 8](retrieval-layer08.csv) | 5% | 81.10% / 0.259 | 75.40% / 0.393 | 71.77% / 0.660 | 72.16% / 0.530 |
| Retrieval layer 8 | 10% | 85.51% / 0.180 | 78.16% / 0.318 | 75.61% / 0.638 | 79.57% / 0.267 |
| [Retrieval layer 24](retrieval-layer24.csv) | 5% | 96.31% / 0.134 | 85.66% / 0.627 | 87.86% / 0.619 | 88.27% / 0.517 |
| Retrieval layer 24 | 10% | 97.16% / 0.102 | 87.35% / 0.618 | 91.06% / 0.386 | 89.78% / 0.504 |
| [Synthesis layer 8](synthesis-layer08.csv) | 5% | 81.69% / 0.409 | 68.95% / 0.701 | 74.20% / 0.674 | 73.89% / 0.557 |
| Synthesis layer 8 | 10% | 85.73% / 0.286 | 72.30% / 0.612 | 78.38% / 0.588 | 78.60% / 0.439 |
| [Synthesis layer 24](synthesis-layer24.csv) | 5% | 93.50% / 0.154 | 83.26% / 0.357 | 85.92% / 0.323 | 84.14% / 0.331 |
| Synthesis layer 24 | 10% | 95.15% / 0.109 | 84.40% / 0.331 | 87.78% / 0.292 | 88.55% / 0.192 |

The shortlist beats the better Quest variant on L2 in five of eight cases and on mean mass in four of eight. The oracle retains more mass and has lower L2 in all eight. The modeled selector bytes are about **3.91 MiB at 5%** and **7.49 MiB at 10%**, compared with **4 MiB** of Quest metadata at either budget. These are 0.25 MiB of centroid metadata plus 72 bytes of packed K and scales per token for each full candidate page/head pair. They exclude the final attention reads, sinks, query reads, cache effects, and any cross-stage reuse. The experiment measures output agreement on four snapshots. GPU selection latency and answer quality remain unmeasured.

## Reproduce locally

Build the C++ simulator and check out [kv4-hopper at the measured revision](https://github.com/thomaszhang2661/kv4-hopper/tree/a24c3c82dd8067c9df3c7eb41540f2a1ddf9fce4). Use a local PyTorch 2.9.1 environment. The raw captures stay outside Git.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
export PYTHONPATH="$(realpath ../kv4-hopper)"
for capture in runs/llama64k/*.bf16.gz; do
    stem=${capture%.bf16.gz}
    python bench/export_nvfp4_oracle.py "$capture" "$stem.nvfp4.f32"
    ./build/kv_oracle --trace-nvfp4 "$stem.nvfp4.f32" 65536 > "$stem.csv"
done
```
