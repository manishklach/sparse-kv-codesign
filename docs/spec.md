# Sparse KV hardware–software co-design

## Research question

Can a page selector that considers memory locality, combined with a sparse NVFP4 paged decode kernel and a co-designed digital fetch path, reduce batch-1 decode latency and energy per token while preserving long-context quality?

The prototype targets Llama-3.1-8B on one Hopper GPU. The hardware study targets a standalone digital subsystem for page ranking and compressed KV fetch. Keep attention semantics, the weights, and precision fixed across hardware alternatives. Track the cost of the rest of the token so a gain in the attention path can be translated into a whole-token result.

## Prior work and contribution

- Quest establishes query-aware page selection using per-channel key minima and maxima. Use its ranking as a selector baseline. [Quest](https://proceedings.mlr.press/v235/tang24l.html)
- kv4-hopper supplies a Hopper-native packed NVFP4 layout and decode kernel, with released GPU tests and benchmarks. Start from its paged path. [kv4-hopper](https://github.com/thomaszhang2661/kv4-hopper)
- Jet-QSparse combines block sparsity and NVFP4 on Blackwell. Its reported 1.94× end-to-end result uses dense BF16, batch 16, and GB300. [Jet-QSparse](https://arxiv.org/abs/2611.01022)
- HyQuant combines 4-bit KV storage with high-precision tokens and reports end-to-end results on H100. [HyQuant](https://arxiv.org/abs/2608.27875)

The intended contribution is a measured comparison of attention-heat selector and Quest with an identical page budget, plus a controlled study of whether co-designing page selection, physical layout, and fetch scheduling improves the latency–energy tradeoff. Run a focused prior-art review on the final mechanism before making a priority claim.

## GPU experiment

Run decode at batch 1 with 64K and near-128K prompts. Reserve room for the completion within the model context limit. Use identical weights, weight precision, prompts, decode length, generation settings, GPU and runtime versions. Record driver, CUDA, kernels, configuration, GPU SKU, and clock conditions. Warm up all paths, interleave runs, and store per-run results. Keep a fixed-token replay for matched timing and free generation for quality.

| Path | Purpose |
| --- | --- |
| Dense FP8 XQA | Primary serving baseline. Verify backend selection in runtime logs. |
| Dense NVFP4 | Quantization-only comparison using the released Hopper kernel. |
| Preselected NVFP4 pages | Estimate sparse decode gains before selector overhead. Use real page lists as soon as available. |
| Quest + sparse NVFP4 | Query-aware selector baseline. |
| Frozen attention-heat selector + sparse NVFP4 | Test the value of the proposed selector at identical budgets and cache layout. |

Evaluate 5% and 10% page budgets with identical recent and sink page rules; charge mandatory pages against the budget. Select independently at the intended layer and head-group granularity, record any union across heads, and report effective pages fetched. Freeze the selector features, parameters, budget, tie-breaking and fallbacks before evaluating on held-out prompts. Use pinned development and held-out splits. Measure TPOT (median and tail), selector and kernel time, DRAM bytes where counters are available, retrieval and reasoning quality, and fallback frequency. Retain paired repetitions and uncertainty intervals. Use a prespecified quality tolerance before declaring a speed win.

## Kernel and trace contract

The production sparse kernel consumes selected page IDs before issuing K/V loads. Preserve online softmax and avoid loading scores or packed payload for inactive pages. Validate all-pages equivalence with dense NVFP4 and sparse outputs against reference attention restricted to the selected pages. Cover shuffled physical mappings, short tails, mandatory pages and empty optional selections.

Capture per-step and per-layer/head-group selection, physical addresses, page lengths, packed bytes including scales, selector reads, cache writes, and timestamps or counters. Log the effective fetch list after unions and deduplication. See [trace format](trace-format.md) for the current aggregate model and the richer capture contract.

## Digital accelerator

1. A metadata SRAM and ranking unit read query features and page summaries, then emit bounded page IDs with deterministic ties.
2. An address generator maps logical IDs to physical bursts. A scheduler groups reads by locality under a bounded reorder window and retains tags so responses join the correct attention work. A reorder buffer isolates numerical reduction order from memory completion order.
3. A DMA path feeds compressed K/V and scales to SRAM buffers. Model backpressure, outstanding requests, bank conflicts, useful versus transferred bytes, and dequantization and attention work.
4. Compare a heat-only selector against a frozen locality-aware score under the same page budget. Separately vary page placement, scheduler, and SRAM size to attribute changes. Hold weights and quality fixed when comparing timing, and compare selector quality when page sets differ.

First calibrate the memory model against synthetic contiguous and random reads, then replay GPU traces. Report cycles, useful and transferred bytes, stalls, SRAM occupancy, and per-component energy estimates with parameter sources and sensitivity ranges. Include weight reads, compute, cache writes and common residual work in any whole-token projection. Specify technology node, clocks, SRAM assumptions, and external memory model before quoting area or energy. Use synthesizable RTL for the winning subsystem, verify transaction and output equivalence against the model, and report synthesis results separately from simulation estimates and real GPU measurements.

## Milestones and gates

| Milestone | Exit evidence |
| --- | --- |
| M0. Traffic model | Validated synthetic trace with auditable byte totals and tests. |
| M1. Hopper baseline | Reproduce dense kernel correctness and measure matched FP8 and NVFP4 decode on a single GPU. |
| M2. Sparse headroom | Preselected pages show a TPOT saving large enough to absorb measured selection overhead. |
| M3. Selector evaluation | Frozen attention-heat selector and Quest compared on held-out quality, effective page reads and TPOT. |
| M4. Accelerator model | Replay comparisons with realistic timing, full-token energy accounting and parameter sensitivity. |
| M5. RTL | Implement the subsystem that drives the modeled gain and verify against replay traces. |

After the human-designed baselines run, the design-search loop can propose bounded choices for page size, metadata precision, locality weight, queue depths, and scheduling. Give automated and manual search the same evaluation budget. Preserve all candidates and constraint failures and evaluate the selected design on held-out traces. Advance to RTL only when modeled gains survive the full-token accounting and plausible parameter changes.
