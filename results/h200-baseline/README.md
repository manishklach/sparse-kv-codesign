# Dense H200 attention baseline

One Runpod H200 SXM in EUR-IS-4, using `runpod/pytorch:2.2.0-cu1281-torch291-ubuntu2404`. The [environment](environment.log) records the driver, toolkit, PyTorch, FlashInfer, and upstream commit. Four [upstream CUDA correctness checks](correctness.log) passed.

## FP8 XQA and dense NVFP4

These are median microseconds per attention call. The upstream [XQA benchmark](xqa.csv) runs synthetic Q/K/V tensors with the Llama-3.1-8B head geometry on the same GPU. It uses 5 warmups and 50 eager CUDA-event samples with an L2 flush. The table selects the fastest XQA page size and fastest NVFP4 split count per shape.

| Batch | Context tokens | FP8 XQA, µs | Dense NVFP4, µs | XQA / NVFP4 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 16,384 | 27.8 | 21.7 | 1.28× |
| 1 | 65,536 | 69.2 | 41.6 | 1.66× |
| 1 | 131,072 | 121.0 | 62.7 | 1.93× |
| 8 | 65,536 | 342.5 | 186.8 | 1.83× |

In the separate [CUDA graph replay benchmark](recipe.csv), the paged NVFP4 recipe includes fused query preparation and BF16 sink merge. At batch 1, it took 49.0 µs at 64K and 71.7 µs at 128K, versus 68.7 and 115.6 µs for FlashInfer FA2 FP8 in the same benchmark. That FP8 comparator uses FA2. The XQA timings above use the upstream eager benchmark.

These measurements cover attention only. The run used synthetic tensors and did not load model weights or measure serving TPOT, quality, or energy. The 131,072-token row is an attention shape, with no completion reserved. Use the paged NVFP4 recipe as the dense control when testing preselected pages.

## Reproduction

On a Hopper host with a CUDA 12.8 development toolkit and PyTorch 2.9.1+cu128, use an environment with pytest, ninja, and FlashInfer 0.7.3. Run from the Sparse KV Co-Design checkout.

```bash
git clone https://github.com/thomaszhang2661/kv4-hopper.git ../kv4-hopper
git -C ../kv4-hopper checkout a24c3c82dd8067c9df3c7eb41540f2a1ddf9fce4
python -m pip install pytest==9.2.0 ninja==1.13.2 flashinfer-python==0.7.3
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
bash bench/run_hopper_baseline.sh ../kv4-hopper runs/h200-baseline
```
