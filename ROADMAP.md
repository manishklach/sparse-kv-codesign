# Sparse KV decode roadmap

**Next experiment:** Can online centroid selection reduce full-model time per output token (TPOT) across the six frozen 64K prompts while preserving the answers dense NVFP4 gets right? The immediate deliverable is a six-row comparison with raw request records. The 128K port and accelerator work depend on what those rows show.

## Starting evidence

| Measurement on one H200 at batch 1 | Outcome | What it tells us |
| --- | --- | --- |
| Four captured Llama layer/query traces | Direct 128-channel centroids beat the tested Quest selectors on attention-output error at 5%. | These traces motivated the selector choice. [Selector results](results/h200-centroids/README.md) |
| Eager vLLM, six 64K prompts | Dense and centroid each scored 2/6 strict first-line and 6/6 opening-answer matches. Centroid was slower. | Formatting and forced continuation affect the strict score. Retain both metrics. [Eager evaluation](results/vllm-centroid-64k/README.md) |
| Eager dispatch ablations, one prompt | Live selection and metadata updates together accounted for about 0.84 ms/token of the 1.03 ms/token penalty. | Dispatch is large enough to change the end-to-end ranking. [Profile](results/vllm-centroid-profile/README.md) |
| Full-model graph replay, one 64K prompt | Dense 7.126 ms/token, centroid 6.725 ms/token, a 5.62% reduction. All 65 output tokens matched eager within each mode. | This is the reference result for `retrieval_early`. [Four-arm results](results/vllm-graph-64k/README.md) |

## 1. Freeze the comparison and budget

- Keep the pinned model, calibration, prompt hashes and generation settings. Keep 64-token pages, independent selection per KV head, and the first and newest pages inside the 5% budget. Reuse the existing six cases and their expected answers.
- Report `retrieval_early` as a replication. Report the other five as a separate group as well as showing all six together. Those five already appeared in the eager evaluation. Their graph TPOT is the new measurement.
- At planning time the last observed prepaid balance was $0.70. The estimated four-arm run is 17–19 minutes, or $1.50–$1.68 at the last available H200 rate of $5.29/hour. A proposed $1.25 top-up would bring the balance to about $1.95. The proposed **$1.80 run cap** includes provisioning, compilation, model loading, measurement, download and teardown. Recheck the live balance, stock and rate before renting. Reserve teardown time within the cap and retain partial records if the deadline arrives.

## 2. Run the six-prompt H200 benchmark

1. On the prepared host, preview the four commands below. Execute by removing `--dry-run` once the run is funded. Use one GPU and an empty output directory. [Environment and setup](integrations/README.md#six-held-out-prompts)
2. Run dense NVFP4 and 5% online centroid in both eager and graph mode. Each process handles all six cases. Each case gets one warmup or replay validation, followed by four timed requests: 96 timed requests plus 24 warmup or validation requests.
3. Measure the 64 delivery intervals following the first output token, including the page close. Confirm 64 full-model replays during graph validation and capture of all 31 NVFP4 layers, including centroid maintenance in the sparse arm. Verify the 65-token sequence against eager within each attention mode.
4. Copy the four JSONL files and environment record locally, recompute the summary, terminate the pod and verify removal. Publish the raw records, per-prompt scores, commit and model revisions, elapsed rental time and spend.

```sh
python bench/compare_vllm_graphs.py runs/graph-six --all-prompts --dry-run \
    --calibration ../kv4-hopper/results/calib/Llama-3.1-8B.pt
python bench/compare_vllm_graphs.py runs/graph-six --all-prompts --summarize-only
```

## 3. Read the results and choose the next experiment

For every prompt, publish dense and centroid graph median TPOT and the reduction `100 × (1 − centroid / dense)`. Count prompts with a positive reduction and prompts reaching 5.6%. Give each prompt one vote. Report the median paired reduction for all six and separately for the five follow-ups using the summary’s per-prompt rows. Show the four repetitions per arm so readers can judge timing spread. Score strict first-line and opening-answer matches once per prompt and identify individual regressions even when aggregate scores tie.

| Observation | Next action |
| --- | --- |
| Graph/eager token parity or replay coverage fails | Preserve the failing prompt and first divergent step. Verify live lengths, physical page mappings, sink handling and the page-close update before interpreting timings. |
| Centroid loses an answer dense gets right | Inspect the opening answer and strict score separately. For a content regression, compare centroid page choices with the dense attention-mass oracle on that case. Keep any revised selector evaluation separate from this frozen run. |
| Speedups are mixed or comparable to repetition spread | Repeat a matched subset with reversed arm order. The current harness runs each arm in a separate process, so order and clock drift can affect small differences. |
| Centroid wins on a majority of the five follow-ups, with positive median reduction and no lost opening answers | Proceed to a 128K comparison. Report how many reached 5.6% even if a smaller saving is consistent. Inspect any strict-score regression before advancing. |

These are proposed engineering decision rules for a small retrieval and two-hop suite. Broader accuracy claims require fresh prompts and more varied tasks.

## 4. Extend to 128K

The current graph plan covers 1,025 cache pages and emits up to 52 IDs per KV head. At a 131,072-token prompt plus 64 decode steps it must handle 2,049 pages and a rounded-up budget of 103. Extend the CUDA scoring and top-k capacity, output stride, context guards and engine configuration together. Check the model’s supported context for the **prompt plus generated tokens**; record the exact lengths and positional settings used. A 128K total-context test can reserve decode space inside the model limit.

Before timing, compare captured and eager page IDs and valid lengths across a page boundary, shuffle the physical block table, and verify packed writes and centroids. Repeat dense-versus-centroid graph TPOT, within-mode parity and answer scoring. Publish the 64K and longer-context results side by side with effective page count and selector metadata size.

## 5. Carry measured behavior into hardware co-design

Export per-layer/head page selections, physical page order, packed payload and scale bytes, summary reads, metadata writes and timing. Calibrate the C++ memory model on contiguous and random reads before comparing placement and scheduling on those traces. Include weight traffic and common model work in whole-token projections. Advance the subsystem that retains a gain across plausible memory and SRAM assumptions to RTL; verify its transactions against the C++ replay before reporting synthesis area or energy. [Trace contract](docs/trace-format.md) · [Accelerator specification and milestone criteria](docs/spec.md)
