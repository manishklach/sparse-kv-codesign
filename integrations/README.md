# Experimental vLLM centroid integration

The integration extends the pinned [kv4-hopper vLLM plugin](https://github.com/thomaszhang2661/kv4-hopper/tree/a24c3c82dd8067c9df3c7eb41540f2a1ddf9fce4/integrations/vllm_plugin). It uses the upstream NVFP4 writer and sink merge.

The CUDA metadata kernel runs after each sparse-mode K/V write. When a 64-token page closes, it decodes the packed K values, averages them in FP32, and stores one FP16 128-channel centroid per physical page and KV head. A partial newest page always stays in attention and needs no summary. The first page is also mandatory so the merge can replace its four NVFP4 sink copies with the upstream BF16 sinks. Both mandatory pages count against the rounded-up 5% budget.

The selector reads summaries by physical page ID and emits independent page lists for the eight KV heads. The existing decoder consumes them in one call through a view of the packed cache. The prototype supports the measured single-request Llama geometry through 65,600 cached tokens. The experiment uses eager execution, disables prefix caching, and switches modes only between completed requests. Other decode shapes use the upstream dense branch.

Use the pinned CUDA 13.2 toolchain and vLLM 0.33.0 on Hopper. Install the upstream plugin and expose this checkout and the upstream `kv4` package on `PYTHONPATH`. The paired benchmark uses the same upstream base-model calibration for both arms.

```sh
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=9.0a
export PYTHONPATH="$PWD:$(realpath ../kv4-hopper)"
pip install vllm==0.33.0 ninja
pip install --no-deps -e ../kv4-hopper/integrations/vllm_plugin
mkdir -p runs/vllm-centroid
python -u bench/vllm_centroid_replay.py runs/vllm-centroid/paired.jsonl \
    --calibration ../kv4-hopper/results/calib/Llama-3.1-8B.pt
```

The benchmark streams tokens through the in-process vLLM scheduler. TPOT is wall time between the first and last output tokens divided by 64. Both arms generate 65 tokens for each 65,536-token prompt, so the timed decode consumes one complete new page. It records TTFT, first-line answer exact match, and sparse dispatch and update counts. HTTP transport is outside the measurement.

## Full-model CUDA Graph comparison at 64K

The [comparison driver](../bench/compare_vllm_graphs.py) prepares four isolated vLLM processes for dense NVFP4 and 5% online centroid, each under eager execution and full decode graph replay. Each process fixes its attention mode **before** loading the engine. Graph arms request vLLM 0.33.0's `FULL_DECODE_ONLY` with capture size 1. All arms disable torch.compile and prefix caching and use the same upstream calibration. Prefill runs eagerly, including centroid construction and BF16 sink setup.

The [CUDA plan](../cuda/quest_pages.cu) uses a fixed 52-entry row per KV head. Score and selection kernels read the live device sequence length on replay. Only interior pages are scored. Selection uses the current physical block table and emits the first page, the selected interior pages in logical order, and the current tail. Each output length includes just the live tokens in that tail. The packed writer and online update execute in the graph and read the current slot mapping. This benchmark targets lengths 65,537 through 65,600, covering all 64 offsets of the new page. vLLM's one-token capture placeholder also has a valid plan.

The CUDA preflight in the centroid graph arm compares replayed page IDs and lengths against the eager selector while changing queries, lengths and physical page assignments. A second replay check crosses page boundaries and compares finalized centroids against decoded packed keys. The vLLM validation request checks capture of all 31 NVFP4 layers, including the sparse writer updates, and observes one full-model graph replay per decode step. Replay counting is removed before timing.

With the environment above, preview the commands locally:

```sh
python bench/compare_vllm_graphs.py runs/graph-64k --dry-run \
    --calibration ../kv4-hopper/results/calib/Llama-3.1-8B.pt
```

On a prepared H200, removing `--dry-run` executes the comparison. The driver uses the same 65,536-token retrieval prompt as the dispatch profile. Each process warms at that length and then times four full requests. TPOT covers all 64 token-delivery intervals including the page close. Setup, warmup and capture are outside timing. Unlike the earlier precomputed-ID profile, this experiment requires no first-step remapping. Arms run in blocks by process, so small cross-arm differences can include clock or run-order drift. The summary checks prompt identity and all 65 generated token IDs between graph and eager within each attention mode, then reports median TPOT and speedup. Rebuild the summary from the four JSONL files with `--summarize-only`. The [H200 measurements and replay checks](../results/vllm-graph-64k/README.md) include all four arms.

### Six held-out prompts

Add `--all-prompts` to the comparison driver to run all three retrieval and three two-hop cases at batch 1 and 65,536 input tokens. Each of the four engines loads once. Each case gets a separate validation or warmup request, then four timed requests with 65 greedy output tokens. This gives 96 timed requests plus 24 validation or warmup requests. Run order is blocked by arm, as in the single-prompt experiment.

```sh
python bench/compare_vllm_graphs.py runs/graph-six --all-prompts --dry-run \
    --calibration ../kv4-hopper/results/calib/Llama-3.1-8B.pt
```

Remove `--dry-run` on the benchmark host. To analyze existing records locally, use `python bench/compare_vllm_graphs.py runs/graph-six --all-prompts --summarize-only`. The summary verifies the six frozen prompt hashes and expected answers against the original held-out records, as well as eager/graph token parity within each attention mode. For each prompt it compares the median graph TPOT of the four repetitions. It reports the median paired percentage reduction, the number of prompts faster with centroid, and the number reaching the earlier 5.6% reduction. Positive reductions favor centroid. Strict first-line and opening-answer matches each count a prompt once per graph arm. The opening score accepts the same number-word equivalents used in the previous evaluation. Six-prompt H200 graph measurements are pending.
