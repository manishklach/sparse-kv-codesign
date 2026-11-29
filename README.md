# Sparse KV Co-Design

Research prototype for hardware–software co-design of sparse 4-bit KV-cache decoding at batch 1. The project compares GPU execution on NVIDIA Hopper with a proposed digital accelerator for page selection and fetch.

**Current status.** The CPU traffic model and H200 benchmarks for dense attention, preselected pages, and CUDA Quest-style selection are available. End-to-end TPOT, model quality, a timing and energy model, and RTL are research milestones.

## Quick start

Requires a C++17 compiler and CMake 3.24 or newer. CMake downloads a
checksum-pinned copy of nlohmann/json if a compatible package is unavailable.
Run from the repository root on Linux or WSL.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/kv_traffic traces/synthetic_64k.json
```

The example represents one synthetic decode step at 64K context with explicit selected page IDs. The CLI reports modeled byte counts and idealized byte ratios. It charges reads for the supplied selector metadata and for weight traffic in each path. The fixture contains no model outputs or device measurements.

## Repository

| Path | Contents |
| --- | --- |
| [docs/spec.md](docs/spec.md) | Research question, experimental protocol, accelerator architecture, and milestones |
| [docs/trace-format.md](docs/trace-format.md) | Input format, accounting rules, and capture roadmap |
| [sim/traffic.cpp](sim/traffic.cpp) | C++ trace validation and traffic accounting |
| [traces/synthetic_64k.json](traces/synthetic_64k.json) | Deterministic smoke-test input |
| [tests](tests) | Byte accounting and validation tests |
| [H200 baseline](results/h200-baseline/README.md) | Correctness checks, benchmark results, and reproduction commands |
| [H200 preselected pages](results/h200-preselected/README.md) | Sparse C++/CUDA path, setup, and 5% and 10% results |
| [H200 Quest-style selection](results/h200-quest/README.md) | GPU selector cost, combined latency, and dense-output comparisons |

Read the [design specification](docs/spec.md) before collecting traces or comparing speedups.
