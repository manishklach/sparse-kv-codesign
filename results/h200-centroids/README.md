# CUDA centroid selectors on H200

This run replays the four [Llama 3.1 8B Instruct snapshots](../llama64k/README.md) at batch 1 and 65,536 tokens. The same dense NVFP4 cache and BF16 sink merge are used for all paths. Each sparse path keeps 52 of 1,024 pages per KV head, including the newest partial page.

- **Direct centroid** scores FP16 128-channel page means against the four query heads in each KV group and takes the maximum score.
- **32→128 cascade** scores a separate contiguous 32-channel summary for each page, then scores full centroids only for the shortlisted pages. The shortlist is 80 pages per head, including the reserved newest page.

Both CUDA paths use one block-level radix selection per KV head for top-k and write physical page IDs in logical order. The cascade uses a second block selection after refinement. The decoder reads each head's pages directly from the existing NVFP4 allocation. Quest uses the existing PyTorch GPU top-k and sorting path, so the comparison includes both the summary and selection implementation.

The benchmark compares CUDA page lists with a tensor ranking reference and checks outputs against FP32 masked attention. Full-budget direct centroid and per-KV-head Quest reproduce dense output at matched splits. Centroid tables are built once before the timing. Online metadata maintenance, model serving TPOT, and generation quality are outside this replay.

## Results

Times are median microseconds per attention call across all four snapshots. Per snapshot, choose the fastest measured combined split count and use that count for the corresponding preselected replay. Each CSV row is a median of 60 interleaved CUDA graph replays after L2 eviction. Selector-only timing starts with a prepared query; combined timing includes query preparation and the BF16 sink merge.

| Path | Selector alone | Attention with pages ready | Selection + attention | Speedup vs. dense | Mean relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense NVFP4 | — | — | 45.88 | 1.00× | 0 |
| Shared Quest | 36.93 | 19.42 | 51.56 | 0.89× | 0.520 |
| Per-KV-head Quest | 40.21 | 19.58 | 54.70 | 0.84× | 0.569 |
| Direct centroid 128 | 16.85 | 19.20 | **31.70** | **1.45×** | **0.299** |
| Centroid 32→128 | 22.70 | 19.56 | **37.28** | **1.23×** | 0.394 |

Both centroid paths beat dense attention latency and improved relative L2 over both Quest variants on every snapshot. The direct path was faster and had lower output error on all four. The cascade's lower modeled summary traffic came with two additional kernel launches and a shortlist-dependent gather. This comparison does not isolate the cost of each of those changes.

All 64 checked sparse outputs matched their masked reference with a worst normalized max error of 0.002524. The [timings CSV](timings.csv) contains all 156 rows, including split counts, relative L2, reference error, and union sizes. The [environment log](environment.log) records the H200 and CUDA/PyTorch versions.

## Reproduction

Use the [pinned environment and traces](../h200-grouped/README.md#reproduction-and-cost) from the grouped replay, then run:

```sh
mkdir -p runs/h200-centroids
python -u bench/grouped_llama.py runs/h200-centroids/timings.csv \
    runs/llama64k/*.bf16.gz --centroids
```

The temporary Runpod H200 SXM in US-NC-1 existed for about 6 minutes 57 seconds, or **$0.61 in estimated compute** at $5.29/hour. Runpod confirmed its removal after transfer.
