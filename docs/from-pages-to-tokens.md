# Reading 5% of a KV cache took longer. Then we graphed the whole decoder.

On one NVIDIA H200, a Llama 3.1 8B Instruct model took **10.560 milliseconds per output token** to answer a question buried in 65,536 tokens of records. We gave each attention head group a way to choose just 5% of its cached pages. Token time went *up*, to **11.464 milliseconds**.

Then we ran both versions under full-model CUDA Graph replay. Dense attention reached **7.126 ms/token**. The same sparse policy, including the work to select pages and maintain their metadata, reached **6.725 ms/token**. That is a **5.62% reduction in end-to-end time per output token** on one prompt. The gap was 401 microseconds. Understanding where those microseconds came from took a C++ oracle, real model traces, and several experiments that went the other way. [Four-arm H200 run and raw request records](../results/vllm-graph-64k/README.md)

## What can a decoder afford to skip?

When a language model generates a token, each attention layer compares a new query with keys from earlier tokens, then combines their values. The key/value cache keeps that history accessible without recomputing it. A 4-bit cache makes the history cheaper to read. A selective cache offers a different saving: if the decoder can identify the relevant pages cheaply enough, it can skip fetching most of the packed keys and values altogether.

At batch 1, the decoder still has to read model weights and execute the rest of the network for one token. Even an enormous attention saving can become a modest whole-model gain. Our C++ traffic model makes the arithmetic inspectable. In its example 64K fixture, dense FP8 accounts for 12.29 GB of reads and sparse NVFP4 for 8.37 GB, including assumed weight and metadata reads. Those are modeled bytes for a particular fixture. The GPU serving experiment uses **dense NVFP4** as its control, so both arms already have the benefit of 4-bit storage. [Traffic model and trace contract](trace-format.md)

That distinction defines the purpose of Sparse KV Co-Design. We want to know which page decisions preserve useful attention, how much those decisions cost inside a serving engine, and whether the remaining memory traffic could justify a specialized digital fetch unit. The project builds on the Hopper decoder from kv4-hopper and evaluates a min/max baseline derived from Quest. Our contribution is the per-head centroid selection and online update path, its integration with the existing packed decoder, and the measurements connecting page-level choices to token delivery. [Upstream Hopper implementation](https://github.com/thomaszhang2661/kv4-hopper/tree/a24c3c82dd8067c9df3c7eb41540f2a1ddf9fce4) · [Quest paper](https://proceedings.mlr.press/v235/tang24l.html)

## First, give the GPU the page IDs for free

Before designing a selector, we supplied page IDs in advance. With 5% of pages selected, a batch-1 attention call on the H200 fell from 46.05 to 19.26 µs at 64K, and from 68.67 to 22.50 µs at 128K. These synthetic measurements established headroom at the attention layer. Choosing the pages still had to fit inside that headroom.

The first online ranking experiment used per-channel minimum and maximum keys to score each page against the query. At 64K and 5%, the shared selector alone took 38.71 µs. Selection plus attention took 52.29 µs, against 45.96 µs dense in that run. It also found the planted remote target in only one of twelve focused synthetic cases across budgets and contexts. Making the decoder read fewer pages had been straightforward. Deciding *which* pages to read introduced both a latency problem and a quality problem. [Preselected-page measurements](../results/h200-preselected/README.md) · [Quest-style selector measurements](../results/h200-quest/README.md)

## Let real Llama queries choose the design

We captured query, key, and value tensors from two 64K prompts at two Llama layers. Four snapshots were small enough to replay locally while changing one design choice at a time. A C++ oracle computed dense attention weights, summed the weight carried by each page, and ranked pages by that mass. We could ask how much mass a cheap selector retained and how far its output moved from dense attention. Ranking by true mass requires the work we hope to skip in production, which makes it a valuable offline reference. [Llama trace capture](../results/llama64k/README.md) · [NVFP4 oracle and shortlist study](../results/local-nvfp4-shortlist/README.md)

The simplest design to survive that comparison stores a mean key vector, or centroid, for each 64-token page and each of eight KV heads. At decode time, the selector scores that 128-channel vector against the four query heads sharing the KV head and keeps the best score. Each KV head gets its own ranked list. Averaging can hide a rare, highly relevant key, so output error on real queries matters. On these four snapshots, the direct centroid beat both tested Quest variants on output agreement.

| H200 attention path at 64K, 5% budget | Selection + attention | Mean relative output error vs. dense |
| --- | ---: | ---: |
| Dense NVFP4 | 45.88 µs | 0 |
| Shared Quest-style list | 51.56 µs | 0.520 |
| Per-KV-head Quest-style lists | 54.70 µs | 0.569 |
| Direct 128-channel centroid | **31.70 µs** | **0.299** |
| 32-channel shortlist, then 128-channel centroid | 37.28 µs | 0.394 |

The two-stage design looked attractive in the local traffic model because it read fewer summary bytes. On the GPU, it introduced another selection stage and a gather over the shortlist. The direct path won on both time and output agreement. These timings include the ranking implementations each path actually used. Summary tables were already built for this replay. Relative output error measures a layer’s numerical deviation; answer correctness needs a model run. [Local summary sweep](../results/local-nvfp4-sweep/README.md) · [CUDA replay and masked-reference checks](../results/h200-centroids/README.md)

## Put page selection on the token’s critical path

A serving engine keeps appending tokens and reusing physical cache pages. We integrated the selector into vLLM so that the packed writer and the selector see the same data. When a page closes, a CUDA kernel decodes its packed keys, accumulates their mean in FP32, and stores an FP16 centroid. The current partial page stays eligible immediately. The first page is also mandatory because the decoder replaces its four quantized attention sinks with their BF16 copies. Both pages count toward the budget.

The two paths below meet at page ranking. The writer updates the summaries as pages close. Every new query can then select a different set of pages from the same cache.

```mermaid
flowchart TD
    W["Append K/V to a packed 64-token page"] --> P["NVFP4 page pool"]
    W -->|"When the page closes"| M["Average its decoded keys per KV head<br/>Store 128 FP16 centroid channels"]
    M --> S["Score each interior page centroid against four query heads<br/>Use the largest dot product as its score"]
    Q["Current query for one KV head group"] --> S
    S --> K["Keep the 50 highest-scoring interior pages"]
    F["Always include the first and newest pages"] --> L["Build a 52-page list for this KV head<br/>Map to physical IDs in logical order"]
    K --> L
    L --> A["Attend to selected packed K/V<br/>Merge the BF16 sinks"]
    P -->|"Read pages named by the list"| A
```

*At the measured 64K decode length, each of eight KV heads selects independently. The newest page participates even before it has a completed centroid.*

For the timed decode after a 64K prompt, the budget is 52 of 1,025 pages per KV head. The selector emits physical page IDs in logical order. The attention kernel follows those lists through a view of the existing packed allocation, avoiding a copy of the selected payload. Across 31 NVFP4 layers, this happens again for every generated token. [Integration and cache layout](../integrations/README.md)

In eager vLLM, the first six-prompt experiment took 11.67 ms/token for centroid versus 10.60 ms/token dense. We profiled a single prompt with two intermediate controls. First we captured every selection from an online run and replayed those exact IDs on the GPU. Then we kept the replayed IDs and re-enabled metadata updates. Both controls reproduced the online sparse token sequence. Their mean paired increments accounted for the roughly 1 ms regression:

| Change to eager execution | Increment per output token |
| --- | ---: |
| Dense → sparse attention with precomputed IDs | +189 µs |
| Add online metadata updates | +397 µs |
| Replace precomputed IDs with live selection | +439 µs |

On an ordinary profiled token, sparse NVFP4 decode plus sink merge took **407 µs** across the quantized layers, down from **1,296 µs** dense. Yet online selection added 93 kernel launches per token: one metadata update, one score kernel, and one page-picking kernel in each of 31 layers. The GPU timeline showed longer gaps between activities. The last token closed a page, but the extra close work amortized to roughly 7 µs/token. That evidence made full-model graph replay a better next experiment than rewriting the page-close arithmetic. The trace itself perturbs host timing, so the wall-clock increments above come from separate uninstrumented runs. [Dispatch profile, controls, and six timelines](../results/vllm-centroid-profile/README.md)

## Capture the work, keep the decisions live

A CUDA Graph lets the runtime submit a previously captured sequence of GPU operations. Attention still needs a different query, sequence length, slot mapping, and set of pages on every step. Capturing the first step’s selected pages would make for a fast but incorrect benchmark. Our graph instead captures the **operations** that read those changing inputs. The sparse selector reads the live sequence length from device memory; the writer and update kernel read the current slot mapping. Prefill stays eager.

We tested graph and eager execution for both attention policies in four isolated vLLM processes on the same H200. Each arm used BF16 weights, the same calibration, one BF16 boundary layer, and 31 NVFP4 layers. Each warmed up on the 64K prompt, then generated 65 greedy tokens in four timed requests. Time per output token (TPOT) covers the 64 in-process delivery intervals after the first token, including the new page closing on the final step.

| Median end-to-end TPOT | Eager | Full-model CUDA Graph |
| --- | ---: | ---: |
| Dense NVFP4 | 10.560 ms | 7.126 ms |
| Online centroid, 5% | 11.464 ms | **6.725 ms** |

![Median H200 time per output token at batch 1 and 64K. Dense and centroid take 10.560 and 11.464 ms in eager mode, then 7.126 and 6.725 ms with CUDA Graph replay.](figures/h200-tpot.png)

*Each bar is the median of four timed requests on the same prompt. The centroid path costs 0.904 ms/token in eager mode and saves 0.401 ms/token under graph replay.*

Both validation requests recorded one full-model replay on each of the 64 decode steps. The sparse graph captured updates in every NVFP4 layer. Within each attention policy, graph and eager produced identical sequences of 65 token IDs. The two policies both opened with the requested identification phrase, **“vapor lantern,”** then produced different continuations. The final four-arm rental took about ten minutes and cost an estimated **$0.90**. [Raw timings, output hashes, and environment](../results/vllm-graph-64k/README.md)

## The next five prompts matter more than another decimal place

The 5.62% win belongs to one retrieval prompt. Four timing repetitions help with timing noise; they cannot tell us how selection behaves on another question. We do have eager results for three retrieval and three two-hop prompts. Both policies got the opening answer right on all six. Both scored 2/6 when the entire first line had to match exactly. Forcing 65 tokens often produced extra prose after a correct answer, and the opening-answer metric was a post-hoc check. The two scores answer different questions and both are worth keeping. [Six-prompt eager answer records](../results/vllm-centroid-64k/README.md)

The six-prompt graph harness is ready. It will report the original prompt as a replication and the five follow-ups separately, with per-prompt TPOT, both answer scores, and eager-to-graph token parity. If the timing differences are small, reversing arm order will help check for drift. If a dense-correct answer disappears, the oracle gives us a way to inspect the pages that carried its attention. A consistent saving with preserved opening answers would justify extending the graph plan to 128K. Our existing 128K evidence comes from attention microbenchmarks, including preselected pages and Quest-style ranking. [Experiment protocol and decision criteria](../ROADMAP.md)

That sequence also gives the hardware project a concrete starting point. A prospective fetch unit would have to read the summaries, rank pages, issue physical memory bursts, and feed the attention engine while weights and other model work compete for bandwidth. The next C++ model will use selected-page traces to test how layout and scheduling affect those transactions. An RTL implementation becomes interesting when a specific subsystem still moves whole-token latency or energy under plausible memory assumptions. The H200 work has already supplied one useful design constraint: a feature that saves 889 microseconds of decode and merge work can still lose the token if the system spends too long issuing the work around it. [Digital accelerator specification](spec.md)
