# 5% NVFP4 page-summary sweep

The CPU replay uses the same four [64K Llama snapshots](../llama64k/README.md) and the same [reconstructed NVFP4 cache recipe](../local-nvfp4-shortlist/README.md) as the previous shortlist experiment. The final budget is 52 of 1,024 pages per KV head. The latest partial page stays inside both the candidate and final budgets. The four BF16 sinks stay outside those budgets.

## Experiment design

Candidate counts per KV head were **52, 56, 64, 80, 96, 104, 112, and 128**. At 52, the first-stage ranking directly supplies the final IDs. Larger exact-QK shortlists rerank with QK scores normalized over only the candidate pages and the sinks, as in the previous study.

| First-stage summary | FP16 words per page/head | Scoring rule |
| --- | ---: | --- |
| Centroid 16, 32, or 128 | 16, 32, or 128 | Largest query dot with the mean key, using uniformly spaced channels |
| Extrema 16 | 32 | Quest min/max bound on 16 uniformly spaced channels |
| Quarter centroid 16 or 32 | 64 or 128 | Largest query dot across four consecutive 16-token means |
| Centroid 32 then 128 | 32, plus the full centroid in a separate table | Screen on 32 channels, then rank candidate pages by the 128-channel centroid score |

All scores take the maximum across the four query heads within each KV head. The metadata-only second stage reads full page centroids rather than candidate K payload. Neither reranker uses the full dense normalizer. The **candidate oracle** does use that normalizer to calculate the maximum mean dense mass any final list could retain from the candidate set.

Modeled selector reads include every first-stage summary, plus packed K and scales at 72 bytes per token for exact reranking or 256 bytes per candidate/head for the metadata-only rerank. Quest scans 4 MiB of FP16 extrema. The estimates exclude final attention reads, query and sink reads, metadata writes, cache effects, and kernel overhead. No GPU run or timing inference is included.

## Results

Each row averages the four snapshots. The win count compares relative L2 against the better Quest variant separately for each snapshot. Smaller L2 indicates closer agreement with dense NVFP4 attention.

| Selector | Candidate pages/head | Modeled selector reads | Mean dense mass | Mean relative L2 | Wins vs. best Quest |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense-mass oracle | — | — | 88.15% | 0.2390 | 4/4 |
| Shared Quest | — | 4.00 MiB | 78.32% | 0.5195 | — |
| Per-head Quest | — | 4.00 MiB | 79.94% | 0.5687 | — |
| Previous centroid 16 + exact QK | 104 | 3.91 MiB | 79.62% | 0.4834 | 2/4 |
| Centroid 32 then 128 | 80 | 0.66 MiB | 82.47% | 0.3940 | 4/4 |
| Centroid 32 then 128 | 128 | 0.75 MiB | 82.76% | 0.3923 | 4/4 |
| Direct centroid 128 | 52 | 2.00 MiB | 83.95% | 0.2986 | 4/4 |
| Centroid 128 + exact QK | 56 | 3.97 MiB | 84.05% | 0.2963 | 4/4 |
| Centroid 128 + exact QK | 128 | 6.50 MiB | 84.94% | 0.2733 | 4/4 |

Direct centroid 128 gave the strongest tradeoff near the previous selector budget. Exact QK reranking from 56 candidates nearly doubled modeled selector reads for a 0.0023 reduction in mean L2. The centroid-only cascade at 80 candidates used about one-sixth of Quest's modeled selector traffic and beat both Quest variants on each trace. At 128 candidates it gained only 0.0018 in L2 at additional modeled traffic.

With 128 full-centroid candidates, the candidate oracle retained 84.939% mean dense mass, essentially the same as exact reranking at 84.938%. The unrestricted oracle retained 88.150%. In that configuration, most of the mass gap was already present in the shortlist.

The [aggregate CSV](aggregate.csv) covers every configuration. The per-snapshot CSVs contain all 236 rows, including worst-head retained mass and page-union sizes. [Retrieval layer 8](retrieval-layer08.csv) · [Retrieval layer 24](retrieval-layer24.csv) · [Synthesis layer 8](synthesis-layer08.csv) · [Synthesis layer 24](synthesis-layer24.csv)

These are exploratory comparisons on the same traces used to choose configurations. Model quality on held-out prompts and measured selector latency remain open.

## Reproduce

Build the simulator and export the four captures as described in the [NVFP4 replay instructions](../local-nvfp4-shortlist/README.md#reproduce-locally).

```sh
for trace in runs/llama64k/*.nvfp4.f32; do
    ./build/kv_oracle --sweep-nvfp4 "$trace" 65536 > "${trace%.nvfp4.f32}.sweep.csv"
done
```

Both CTest checks passed, and the earlier `--trace-nvfp4` output matched the recorded retrieval layer 8 CSV byte for byte.
