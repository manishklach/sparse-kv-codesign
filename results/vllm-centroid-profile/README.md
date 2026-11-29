# Profiling 5% centroid attention in eager vLLM

One NVIDIA H200 SXM runs Llama 3.1 8B Instruct at batch 1. Every request uses the same 65,536-token held-out directory prompt (`retrieval_early`) and produces 65 greedy tokens. All paths use the same in-process engine, BF16 weights, 31 NVFP4 layers, BF16 boundary layer and BF16 sinks. See the [integration setup](../../integrations/README.md) for the pinned environment.

## End-to-end results

| Path | Median uninstrumented TPOT | Mean paired increment from preceding row |
| --- | ---: | ---: |
| Dense NVFP4 | 10.604 ms | — |
| Precomputed page IDs | 10.753 ms | +189 µs |
| Precomputed IDs + online updates | 11.189 ms | +397 µs |
| Full online centroid | 11.643 ms | +439 µs |

The mean paired online penalty was **1.025 ms/token** (range 0.862–1.135 ms). Update and selection paths together accounted for 0.836 ms, about 82% of the mean gap. The precomputed control still lost in every repetition. All four paths ran in the same process on a single prompt. The increments include dispatch, device execution, and changes in overlap. The first increment also includes the Python replay lookup.

## Device timeline

| Ordinary decode step 16, across 31 NVFP4 layers | Dense | Precomputed | Online |
| --- | ---: | ---: | ---: |
| All device kernels, count | 470 | 470 | 563 |
| NVFP4 decode + sink merge | 1,296 µs | 421 µs | 407 µs |
| Score + pick kernels | — | — | 344 µs |
| Metadata update kernels | — | — | 26 µs |
| GPU busy across the whole model | 6.025 ms | 5.155 ms | 5.500 ms |
| Gaps between device activities | 9.781 ms | 10.473 ms | 13.604 ms |

Online adds three launches per quantized layer. The 31 metadata kernels total just 26 µs on the ordinary step and 442 µs on the page close. Only one measured step closes a page. At that frequency the extra close work contributes roughly 7 µs/token of device time. Eager update dispatch and its effect on overlap are a much larger optimization target than page-close arithmetic. The selector has a larger device component, including 240 µs for choosing pages and 104 µs for scoring them on the ordinary step.

On both traced steps online consumed less total GPU busy time than dense, while the online device timeline had larger gaps. The wall-clock ablations and timeline together point to eager dispatch and scheduling as a bottleneck. Profiling perturbs the host, so the traced gaps cannot be subtracted directly from uninstrumented TPOT or assigned to individual Python calls. A matched dense/sparse CUDA Graph run would test how much of this difference is recoverable.

[Request intervals and parity hashes](profile.jsonl) · [Computed breakdown](summary.json) · [Environment](environment.log). The six compressed Chrome traces in this folder cover each main path on both steps. Estimated compute was **$1.06** for approximately 12 minutes at $5.29/hour. Pod removal was verified.

## Controls

- **Dense** uses upstream NVFP4 attention over the full cache.
- **Precomputed** replays the online selector's decisions, captured for each layer and decode step in a separate request. It converts physical pages to logical ranks and maps those ranks back to the new request's physical pages on the GPU. The replay uses the same sparse attention and sink merge as online.
- **Precomputed + updates** replays the same plans and runs online metadata maintenance. Its difference from precomputed estimates the end-to-end cost of the update path.
- **Online** updates physical page summaries, scores and selects 52 of 1,025 pages per KV head, and runs sparse attention. First and newest pages are included in the 52.

The driver checks all 65 output token IDs against the capture for every sparse request. Each sparse request makes 1,984 layer decode calls. The update-enabled arms execute 1,984 decode update calls plus prefill maintenance. The first decode interval remaps all replay plans and is excluded in **every** arm. Request TPOT averages the remaining 63 in-process token delivery intervals, including the page close on the last step. Four repetitions rotate the four paths through all four order positions. Times from capture and tracing are excluded.

Separate profiling requests record CPU and CUDA activity during ordinary decode step 16 and page-closing step 64. Kernel durations are grouped by device symbol. GPU busy time is the union of kernel, copy and memset intervals across streams. GPU gaps measure uncovered time between the first and last device activity. Profiling itself can change host dispatch and GPU starvation. Use matched uninstrumented differences to estimate critical-path costs.

## Reproduction

With the integration dependencies installed:

```sh
mkdir -p runs/profile
python bench/vllm_centroid_replay.py runs/profile/profile.jsonl --profile-paths \
    --calibration ../kv4-hopper/results/calib/Llama-3.1-8B.pt
python bench/summarize_centroid_profile.py runs/profile
```
