# Online centroid selection in vLLM at 64K

One H200 SXM ran the pinned Llama 3.1 8B Instruct model through an in-process vLLM 0.33.0 engine. Both arms use BF16 weights, 31 NVFP4 attention layers, a shared BF16 boundary layer, the same upstream Llama 3.1 8B base calibration, and BF16 attention sinks. They use eager execution, chunked prefill of up to 8,192 tokens, and batch 1 with prefix caching disabled. The dense path attends to all NVFP4 pages. The centroid path keeps the rounded-up 5% per KV head, including the first and newest pages.

The [benchmark](../../bench/vllm_centroid_replay.py) freezes six generated held-out prompts, three retrieval and three two-hop. It reuses identical 65,536-token inputs in both arms, alternates arm order between prompts, warms both modes before measurement, and forces 65 output tokens. TPOT is elapsed host time between the first and last output tokens divided by 64. It includes vLLM scheduling, model work, online updates, and in-process token delivery. It excludes HTTP transport.

## Results

| Metric | Dense NVFP4 | Direct centroid at 5% |
| --- | ---: | ---: |
| Median TPOT | **10.60 ms** | 11.67 ms |
| Median TTFT | 3.332 s | 3.339 s |
| Strict first-line exact match | 2/6 | 2/6 |
| Opening-answer match | 6/6 | 6/6 |

Sparse TPOT was higher on all six prompt pairs. The median paired increase was **9.89%**. Strict first-line exact match was recorded by the driver. The post-hoc opening-answer check looks at the first sentence and accepts numeric equivalents such as “11 weeks” for “eleven weeks.” This separates answer content from formatting and continuations induced by forcing 65 tokens. Six controlled prompts provide limited evidence about general task accuracy.

The [online metadata kernel](../../cuda/quest_pages.cu) runs after packed writes and materializes summaries only when pages close. For each sparse request, the logs counted **1,984 sparse decode calls and 1,984 decode update launches**, covering all 64 measured steps across 31 NVFP4 layers. The extra 248 update launches were in chunked prefill. The fixed output length includes a page close during timed decode. Before benchmarking, a chunked-write GPU test verified that the summary stayed untouched until the page closed and then matched the mean of decoded packed keys.

The earlier GPU microbenchmark isolated attention and selection. This run establishes that the current eager integration loses at whole-engine TPOT. The benchmark does not attribute that difference among Python dispatch, page updates, kernels, or other engine costs.

## Artifacts and reproduction

- [Paired prompt records](paired.jsonl) with prompt hashes, observed first lines, timing, and coverage counters
- [Computed summary](summary.json) with per-prompt TPOT and accuracy
- [H200 and CUDA environment](environment.log)
- [Integration and run instructions](../../integrations/README.md)

```sh
python bench/summarize_vllm_centroid.py results/vllm-centroid-64k/paired.jsonl
```

The temporary H200 pod in US-NC-1 existed for about 10 minutes 22 seconds at $5.29/hour, or **$0.91 estimated compute**. Runpod confirmed removal after the results were copied.
