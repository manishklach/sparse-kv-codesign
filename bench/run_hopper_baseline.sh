#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "Usage: bash $0 KV4_UPSTREAM_CHECKOUT OUTPUT_DIRECTORY" >&2
    exit 2
fi

checkout=$(realpath "$1")
mkdir -p "$2"
output=$(realpath "$2")
cd "$checkout"

export KV4_COMMIT
KV4_COMMIT=$(git rev-parse HEAD)
export PYTHONPATH="$checkout${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_CUDA_ARCH_LIST=9.0a
export MAX_JOBS=${MAX_JOBS:-4}
export PYTHONUNBUFFERED=1

{
    printf 'Upstream commit %s\n' "$KV4_COMMIT"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    nvcc --version
    python -c 'import flashinfer, torch; print("torch", torch.__version__, "flashinfer", flashinfer.__version__); assert torch.cuda.get_device_capability() == (9, 0)'
} 2>&1 | tee "$output/environment.log"

python -m pytest -q tests/gpu/test_cuda_kernels.py 2>&1 | tee "$output/correctness.log"
python -m bench.xqa_compare --tag sparse_kv_baseline \
    --shapes 1x16384,1x65536,1x131072,8x65536 \
    2>&1 | tee "$output/xqa.log"
cp results/xqa_compare_*_sparse_kv_baseline.csv "$output/xqa.csv"

python -m bench.final_table_recipe --tag sparse_kv_baseline --no-int4 \
    --shapes 1x16384,1x65536,1x131072,8x65536 \
    2>&1 | tee "$output/recipe.log"
cp results/final_table_recipe_*_sparse_kv_baseline.csv "$output/recipe.csv"
