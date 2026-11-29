# Offline dense-attention oracle

The [C++17 evaluator](../../sim/oracle.cpp) computes scaled dot products and stable dense softmax over a batch-1 attention step. It stores each page's softmax normalization and weighted value sums, then merges the selected summaries and sinks to evaluate renormalized sparse attention. This gives exact dense and masked references up to floating-point rounding without materializing a full attention matrix.

| Selector | Ranking |
| --- | --- |
| Dense-mass oracle | Within each KV head, sum each page's dense softmax mass across the four associated query heads. Select the highest-mass pages. |
| Shared Quest-style | Score each page with the maximum Quest min/max bound across all 32 query heads. Use one list for all KV heads. |
| Per-KV-head Quest-style | Use the maximum bound across the four query heads associated with each KV head. Select a separate list for each group. |

The oracle maximizes **mean retained dense mass** at the given per-KV-head page budget. This objective can favor a page whose value contribution gives a larger output error than another page with lower mass. The min/max bounds use the same key vectors as the dense reference and do not round extrema to FP16, unlike the prior H200 prototype. The 64-token page budget rounds up, includes the newest page, and excludes the four mandatory sink tokens. Ties break by lower logical page ID.

## Local CPU results

Synthetic fixtures use 32 query heads, eight KV heads, head dimension 128, and seeds 101–103. Diffuse queries are independent of keys. Focused queries add twice the key vector of a planted remote target, with a different target page for each KV head. These fixtures use unquantized float32 inputs. Each cell shows median retained mass and median relative L2 output error across three seeds. Lower error is better.

| Context | Workload | Budget | Oracle mass / L2 | Shared Quest mass / L2 | Per-KV-head Quest mass / L2 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 64K | Diffuse | 5% | 6.02% / 5.020 | 5.11% / 4.319 | 5.22% / 4.301 |
| 64K | Diffuse | 10% | 11.62% / 3.242 | 10.13% / 2.977 | 10.30% / 3.000 |
| 128K | Diffuse | 5% | 5.97% / 4.898 | 5.04% / 4.375 | 5.18% / 4.314 |
| 128K | Diffuse | 10% | 11.56% / 3.242 | 10.04% / 2.969 | 10.27% / 2.990 |
| 64K | Focused | 5% | 99.96% / 0.001 | 0.003% / 1.021 | 25.00% / 0.866 |
| 64K | Focused | 10% | 99.96% / 0.001 | 12.50% / 0.955 | 25.00% / 0.864 |
| 128K | Focused | 5% | 99.74% / 0.008 | 0.015% / 1.012 | 12.46% / 0.951 |
| 128K | Focused | 10% | 99.76% / 0.007 | 0.033% / 1.007 | 37.46% / 0.790 |

The focused fixtures show a ranking gap even when sparse attention has enough capacity. The diffuse fixtures show a budget limit even with exact mass scores. Per-KV-head Quest still selects the same number of KV-head/page pairs as shared Quest. The union of logical pages reaches roughly 33–34% at the 5% budget and 56–57% at 10%. A decoder that reads that union for every head would lose much of the intended KV-read saving. A decoder that consumes separate lists can keep the per-head budget.

The [CSV](metrics.csv) includes all 72 rows, per-head page counts, page-union size, and minimum retained mass across query heads. Model quality and NVFP4 accuracy await model-generated traces. This run did not use a GPU or measure selector latency.

## Reproduce

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/kv_oracle > oracle_metrics.csv
```

The recorded run used GCC 13.3 on Ubuntu 24.04 under WSL. For external tensors, use `./build/kv_oracle --trace PATH CONTEXT` with the [binary Q/K/V format](../../docs/trace-format.md#qkv-input-for-the-offline-oracle).
