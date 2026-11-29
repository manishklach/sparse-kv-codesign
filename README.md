# Sparse KV Co-Design

Sparse KV Co-Design studies how much long-context attention latency can be removed by fetching only selected pages of a 4-bit key/value cache. It benchmarks CUDA attention on NVIDIA Hopper at batch 1, then uses those measurements to guide a proposed digital page-selection and fetch subsystem.

**5.6% lower time per output token (TPOT)** on one H200 SXM at batch 1. On one 65,536-token prompt, full-model CUDA Graph replay took **7.126 ms/token** with dense NVFP4 and **6.725 ms/token** with 5% online centroid selection. The sparse timing includes page selection and online metadata updates. [Read the full blog post](docs/from-pages-to-tokens.md) · [Four-arm benchmark and raw timings](results/vllm-graph-64k/README.md)

![Median H200 TPOT for dense NVFP4 and online centroid at 64K. Eager: 10.560 and 11.464 ms/token. CUDA Graph: 7.126 and 6.725 ms/token.](docs/figures/h200-tpot.png)

Each bar is the median of four requests on the same retrieval prompt using Llama 3.1 8B Instruct with BF16 weights, one BF16 boundary layer, and 31 NVFP4 layers. TPOT averages the 64 in-process token-delivery intervals after the first token, including the final page close. All 65 generated tokens matched between eager and graph replay within each attention mode.

## How the centroid selector works

Each of the eight KV heads selects pages independently. The newest page always participates, so decoding can use its tokens before the page closes and its centroid is ready.

```mermaid
flowchart TD
    W["Append K/V to a packed 64-token page"] --> P["NVFP4 page pool"]
    W -->|"When the page closes"| M["Average its decoded keys per KV head<br/>Store 128 FP16 centroid channels"]
    M --> S["Score each interior page centroid against four query heads<br/>Use the largest dot product as its score"]
    Q["Current query for one KV head group"] --> S
    S --> K["Keep the 50 highest-scoring interior pages"]
    F["Always include the first and newest pages"] --> L["Build a 52-page list for this KV head<br/>Map to physical IDs in logical order"]
    K --> L
    L --> A["Attend to selected packed K/V<br/>Merge the BF16 sinks"]
    P -->|"Read pages named by the list"| A
```

The 52-page budget shown here applies to the measured 64K decode. The decoder reads the selected pages directly from the packed cache and merges the four BF16 attention sinks. [CUDA implementation](cuda/quest_pages.cu) · [vLLM integration](integrations/README.md)

## Measured H200 results

On one H200 SXM, fetching 5% preselected pages cut paged NVFP4 attention latency by **2.39× at 64K** and **3.05× at 128K**. Adding the tested Quest-style selector reduced the best gain to **1.10× at 128K**, and the shared selector missed most planted targets. The measurements expose two constraints for the next design: page ranking must cost less than the fetch time it saves, and selected pages must preserve the attention that matters.

Median batch-1 attention latency in microseconds. Each group uses the dense control from its own run. Speedup is dense latency divided by the corresponding sparse latency.

| Context | Dense NVFP4 | 5% preselected | Speedup | 10% preselected | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64K | 46.05 | 19.26 | 2.39× | 22.40 | 2.06× |
| 128K | 68.67 | 22.50 | 3.05× | 25.98 | 2.64× |

| Context | Budget | Dense NVFP4 | Selector alone | Selection + attention | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64K | 5% | 45.96 | 38.71 | 52.29 | 0.88× |
| 64K | 10% | 45.96 | 38.50 | 55.85 | 0.82× |
| 128K | 5% | 68.34 | 45.03 | 62.26 | 1.10× |
| 128K | 10% | 68.34 | 62.13 | 82.28 | 0.83× |

The sparse CUDA path passed the FP32 reference check over the selected pages, and full-budget selection matched the dense output at the same split count. **Output agreement with dense attention depends on page selection.** On synthetic diffuse queries, the shared selector retained about as much attention mass as its page budget. It selected the planted remote target in **1 of 12** focused query and budget cases.

A separate [dense kernel baseline](results/h200-baseline/README.md) compares NVFP4 with FP8 XQA at batch 1 and reports **1.66× at 64K** and **1.93× at 128K** using eager CUDA-event timing. The sparse tables use CUDA graph replay and compare against paged NVFP4. These early kernel benchmarks use synthetic tensors with Llama-3.1-8B head geometry. The serving runs above include online metadata updates. HBM traffic counters and energy remain unmeasured.

## Reproduce the CPU traffic model

Requires a C++17 compiler and CMake 3.24 or newer. CMake downloads a
checksum-pinned copy of nlohmann/json if a compatible package is unavailable.
Run from the repository root on Linux or WSL.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/kv_traffic traces/synthetic_64k.json
```

The example models one 64K decode step with explicit selected page IDs. It counts weight reads, packed KV payload, and selector metadata, producing **12.29 GB** for dense FP8 and **8.37 GB** for sparse NVFP4. The **1.47×** ratio is an estimate of read-byte reduction under the fixture's assumptions. The [trace format](docs/trace-format.md) documents the accounting.

## Evaluate page selection locally

The C++ oracle compares exact dense attention-mass ranking, shared Quest-style ranking, and per-KV-head Quest-style ranking at 5% and 10% page budgets. It reports retained mass, output error versus dense attention, and the union of selected logical pages across KV heads.

```sh
./build/kv_oracle > oracle_metrics.csv
```

See the [local results and methodology](results/local-oracle/README.md) and the [binary Q/K/V input format](docs/trace-format.md#qkv-input-for-the-offline-oracle) for replaying external traces.

The [64K Llama trace study](results/llama64k/README.md) replays real BF16 Q/K/V captured on one H200. Per-KV-head Quest improved retained mass and output agreement over shared Quest in all eight tested prompt, layer, and budget combinations. The results cover four attention snapshots.

The [H200 per-KV-head NVFP4 replay](results/h200-grouped/README.md) uses those same snapshots with a packed 4-bit cache. Independent per-head lists cut attention time when supplied in advance. The measured Quest-style selector cost more than that saving, and per-head ranking improved output agreement in six of eight cases.

The [local NVFP4 shortlist study](results/local-nvfp4-shortlist/README.md) rebuilds that cache recipe and compares both Quest variants with an exact mass oracle and centroid screening followed by QK reranking. The shortlist improved output agreement in five of eight cases against the better Quest variant. Its modeled selector traffic at 10% exceeded the full Quest metadata scan.

At a fixed 5% budget, the [page-summary sweep](results/local-nvfp4-sweep/README.md) found that full 128-channel centroids beat both Quest variants on every replayed trace at half the modeled selector bytes. A two-stage centroid-only variant also beat both Quest variants while using 0.66 MiB of modeled selector reads.

The [CUDA centroid benchmark](results/h200-centroids/README.md) measured those selectors at 5% on H200. Including selection, direct centroids ran in 31.70 µs and the cascade in 37.28 µs, against 45.88 µs for dense NVFP4. Both also improved output agreement over Quest on each replayed snapshot.

The [paired vLLM benchmark](results/vllm-centroid-64k/README.md) tested direct centroids with online updates at batch 1 and 64K. In eager vLLM, median time per output token increased from 10.60 to 11.67 ms. Both modes answered all six held-out prompts correctly by an opening-answer check, and both scored 2/6 on strict first-line exact match.

The [H200 dispatch profile](results/vllm-centroid-profile/README.md) reproduces the regression on one 64K prompt. Median TPOT was 10.604 ms dense, 10.753 ms with precomputed sparse pages and 11.643 ms online. Paired controls attribute 0.397 ms/token to online metadata maintenance and 0.439 ms/token to live selection. The GPU timelines show shorter sparse decode kernels and larger gaps between launches.

## Reproduce the GPU experiments

The early attention microbenchmarks used one H200 SXM, CUDA toolkit 12.8, and PyTorch 2.9.1+cu128. The full-model graph experiment used CUDA toolkit 13.2, PyTorch 2.14.0+cu130, and vLLM 0.33.0. See the [vLLM setup and calibration instructions](integrations/README.md) and the [recorded H200 environment](results/vllm-graph-64k/environment.log). The CUDA paths build against the pinned [kv4-hopper checkout](https://github.com/thomaszhang2661/kv4-hopper/tree/a24c3c82dd8067c9df3c7eb41540f2a1ddf9fce4). The Python drivers create inputs, verify outputs, and time native C++/CUDA code.

| Experiment | Entrypoint | Artifacts |
| --- | --- | --- |
| Dense FP8 XQA vs. NVFP4 | [bench/run_hopper_baseline.sh](bench/run_hopper_baseline.sh) | [Commands, logs, and CSVs](results/h200-baseline/README.md) |
| Dense vs. preselected NVFP4 | [bench/preselected_hopper.py](bench/preselected_hopper.py) | [Commands, logs, and CSV](results/h200-preselected/README.md) |
| Quest-style selection plus NVFP4 | [bench/quest_hopper.py](bench/quest_hopper.py) | [Commands, logs, and CSV](results/h200-quest/README.md) |
| Direct and cascaded centroid selectors | [Trace replay](bench/grouped_llama.py) | [H200 selector results](results/h200-centroids/README.md) |
| Dense and online centroid, eager and graph | [Four-arm comparison](bench/compare_vllm_graphs.py) | [Raw request records and parity checks](results/vllm-graph-64k/README.md) |

To verify the published graph summary locally from the bundled request records, run this command from the repository root. It requires Python and runs on CPU.

```sh
python bench/compare_vllm_graphs.py results/vllm-graph-64k --summarize-only
```

## Co-design roadmap

The [research roadmap](ROADMAP.md) details the six-prompt H200 run, its budget, how to interpret the five follow-up prompts, and the conditions for moving to 128K and RTL.

1. Compare query-aware selectors on model-generated traces at matched page budgets and quality. Record selector time, effective reads, and serving latency.
2. Replay selected-page traces in a digital memory model. Vary metadata placement, page layout, and fetch scheduling, and account for weights and other full-token work in latency and energy estimates.
3. Implement and verify the subsystem that drives a gain in RTL if the full-token result holds under realistic timing and area assumptions.

See the [design specification](docs/spec.md) for the experiment protocol, accelerator architecture, and milestone criteria. The GPU work builds on [kv4-hopper](https://github.com/thomaszhang2661/kv4-hopper), and the min/max scorer follows [Quest](https://proceedings.mlr.press/v235/tang24l.html).

The [six-prompt CUDA Graph harness](integrations/README.md#six-held-out-prompts) extends this comparison to the frozen retrieval and two-hop suite, with per-prompt TPOT, token parity and answer accuracy. Six-prompt graph measurements are pending. The 128K results above cover attention microbenchmarks.
