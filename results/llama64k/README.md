# Llama 3.1 8B Instruct attention at 64K

One H200 SXM ran Llama 3.1 8B Instruct in BF16 at batch 1. Each prompt used a 65,535-token prefill followed by a single greedy decode input, for exactly 65,536 K/V tokens. The capture records post-RoPE Q and K and projected V from zero-based layers 8 and 24. Both prompts use a deterministic generated records corpus. One asks for a remote fact, and the other asks for a duration derived from two policy statements. See the [capture manifest](manifest.json), [execution environment](environment.log), and [capture code](../../bench/capture_llama_qkv.py).

The four traces were copied back and replayed on a local CPU. The comparison uses the original BF16 values expanded losslessly to FP32 and a double-precision reference for attention. Every selector uses 64-token pages, four mandatory sinks, and the newest partial page inside the rounded-up page budget. The oracle ranks by exact dense mass independently for each KV head. The two Quest-style variants use the same extrema bound with either one shared list or separate lists for the eight KV heads.

## Results

Each cell shows **mean dense softmax mass retained / relative L2 output error** against dense BF16 attention over the same captured tensors. Lower error is better.

| Prompt | Layer | Budget | Oracle | Shared Quest | Per-KV-head Quest |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Retrieval](retrieval-layer08.csv) | 8 | 5% | 81.28% / 0.258 | 75.60% / 0.394 | 78.09% / 0.389 |
| Retrieval | 8 | 10% | 85.66% / 0.179 | 78.79% / 0.326 | 82.25% / 0.314 |
| [Retrieval](retrieval-layer24.csv) | 24 | 5% | 96.39% / 0.125 | 94.36% / 0.186 | 95.02% / 0.166 |
| Retrieval | 24 | 10% | 97.23% / 0.096 | 94.76% / 0.167 | 95.93% / 0.138 |
| [Synthesis](synthesis-layer08.csv) | 8 | 5% | 81.96% / 0.400 | 70.36% / 0.708 | 76.03% / 0.658 |
| Synthesis | 8 | 10% | 85.93% / 0.275 | 78.21% / 0.445 | 82.19% / 0.394 |
| [Synthesis](synthesis-layer24.csv) | 24 | 5% | 93.51% / 0.160 | 87.44% / 0.383 | 89.85% / 0.356 |
| Synthesis | 24 | 10% | 95.18% / 0.113 | 88.01% / 0.364 | 91.31% / 0.325 |

Per-KV-head selection improved mean mass and L2 in all eight cells. Its selected pages span 17.7–20.7% of logical pages at the 5% group budget and 31.4–38.0% at 10%. Those unions matter if a decoder reads one shared list for all heads. The CSVs also report minimum per-query-head retained mass, which can be much lower than the mean.

Layer 8 was harder to sparsify than layer 24 in both prompts, even with oracle scores. The four snapshots do not establish downstream accuracy. They use BF16 KV and a reference selector, with no NVFP4 quantization, online selector timing, or serving TPOT measurement.

## Reproduce

The capture uses the [pinned public model revision](https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct/tree/a2856192dd7c25b842431f39c179a6c2c2f627d1), PyTorch 2.9.1+cu128, and its Flash SDPA backend. Install Transformers and Accelerate into a Python environment on a Hopper GPU.

```sh
python -m pip install transformers==4.57.6 accelerate==1.12.0
python -u bench/capture_llama_qkv.py runs/llama64k
```

Copy the four gzip files to the CPU machine, build `kv_oracle` as documented in the root README, and run:

```sh
for capture in runs/llama64k/*.bf16.gz; do
    raw=${capture%.gz}
    gzip -dc "$capture" > "$raw"
    ./build/kv_oracle --trace-bf16 "$raw" 65536 > "${raw%.bf16}.csv"
done
```

The [BF16 replay format](../../docs/trace-format.md#qkv-input-for-the-offline-oracle) uses 268,443,648 uncompressed bytes per snapshot. Raw tensors are kept outside Git. The temporary H200 pod existed for about 4 minutes 49 seconds, approximately $0.42 of compute at the listed $5.29/hour rate. Runpod confirmed the pod was removed after transfer.
