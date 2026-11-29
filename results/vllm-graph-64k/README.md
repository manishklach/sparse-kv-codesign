# Batch-1 H200 CUDA Graph replay at 64K

Full-model graph replay reversed the ordering seen in eager vLLM. With live 5% centroid selection and online page updates, median TPOT was **6.725 ms** versus **7.126 ms** for dense NVFP4 under graph replay. The difference was 0.401 ms/token, a 5.62% reduction. In eager execution the same sparse path cost an extra 0.904 ms/token.

| Attention | Eager TPOT (ms) | Graph TPOT (ms) | Eager / graph |
| --- | ---: | ---: | ---: |
| Dense NVFP4 | 10.560 | 7.126 | 1.482× |
| 5% online centroid | 11.464 | 6.725 | 1.705× |

One H200 ran four isolated processes in the order dense eager, centroid graph, dense graph, centroid eager. Each used the pinned Llama 3.1 8B Instruct revision, one identical 65,536-token retrieval prompt, 65 greedy output tokens, BF16 weights, one BF16 boundary layer and 31 NVFP4 layers. Each arm warmed at the measured context length and timed four requests without replay instrumentation. TPOT is the median request average over all 64 in-process token-delivery intervals, including the final page close. Arm order and a single prompt limit generalization.

## Replay and token parity

- Both graph validation requests observed 64 full-model replays over 64 decode steps. The sparse graph captured decode, selection and metadata maintenance for all 31 NVFP4 layers. All 248 sparse prefill updates ran eagerly. Python decode counters stay at zero during graph replay.
- The centroid graph preflight matched eager page IDs and lengths while varying live queries, sequence lengths and physical page assignments. The captured writer and metadata update passed the page-close check against decoded packed keys.
- Across all four repetitions per arm, each attention mode produced the same 65-token sequence under graph and eager execution. Token hashes are in the request records. Dense and centroid both opened with the expected “vapor lantern” and produced different continuations.

## Reproduction and artifacts

[Integration and commands](../../integrations/README.md#full-model-cuda-graph-comparison-at-64k) · [Computed summary](summary.json) · [Environment](environment.log)

Raw requests: [dense eager](dense-eager.jsonl), [dense graph](dense-graph.jsonl), [centroid eager](centroid-eager.jsonl), [centroid graph](centroid-graph.jsonl).

```sh
python bench/compare_vllm_graphs.py results/vllm-graph-64k --summarize-only
```

The temporary US-NC-1 pod ran about 10 minutes 13 seconds at $5.29/hour, for estimated compute of **$0.90** against the revised $1.60 cap. Results were copied and validated locally before termination. Runpod returned 204 for deletion and 404 on read-back.
