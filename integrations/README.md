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
