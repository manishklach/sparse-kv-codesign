# Sparse KV Co-Design

Research prototype for hardware–software co-design of sparse 4-bit KV-cache decoding at batch 1. The project compares GPU execution on NVIDIA Hopper with a proposed digital accelerator for page selection and fetch.

**Current status.** A CPU-only traffic model and reproducible synthetic input are available. GPU profiling, measured TPOT, a timing and energy model, and RTL are research milestones.

## Quick start

Requires Python 3.10 or newer. Run from the repository root.

```sh
python -m unittest discover -s tests -v
python sim/traffic.py traces/synthetic_64k.json
```

The example represents one synthetic decode step at 64K context with explicit selected page IDs. The CLI reports modeled byte counts and idealized byte ratios. It charges reads for the supplied selector metadata and for weight traffic in each path. The fixture contains no model outputs or device measurements.

## Repository

| Path | Contents |
| --- | --- |
| [docs/spec.md](docs/spec.md) | Research question, experimental protocol, accelerator architecture, and milestones |
| [docs/trace-format.md](docs/trace-format.md) | Input format, accounting rules, and capture roadmap |
| [sim/traffic.py](sim/traffic.py) | Dependency-free trace validation and traffic accounting |
| [traces/synthetic_64k.json](traces/synthetic_64k.json) | Deterministic smoke-test input |
| [tests](tests) | Byte accounting and validation tests |

Read the [design specification](docs/spec.md) before collecting traces or comparing speedups.
