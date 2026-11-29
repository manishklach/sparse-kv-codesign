# Trace format

Version 1 is a JSON object representing the modeled reads for one batch-1 decode step. All byte fields are integer byte counts. Page IDs are logical indices in a uniform sequence-level selection shared by all layers and heads in this model.

| Field | Meaning |
| --- | --- |
| `schema_version` | Integer 1 |
| `page_count` | Positive number of addressable pages |
| `selected_page_ids` | Unique integer page IDs in the interval from zero to `page_count - 1` |
| `weight_read_bytes` | Common streamed weight bytes per step, possibly zero |
| `fp8_page_bytes` | Positive FP8 K/V payload bytes per page, aggregated over layers and heads |
| `nvfp4_page_bytes` | Positive packed NVFP4 K/V payload bytes per page, including scales |
| `metadata_bytes_per_page` | Selector metadata bytes per scanned page, possibly zero |

Dense paths charge weight reads plus the full corresponding payload. The sparse path charges the same weight reads, packed payload for selected pages, and metadata for every page. An empty selection represents zero selected payload bytes. The model treats all pages as full and reports ratios of modeled byte counts. The C++ CLI rejects inputs and totals that exceed the unsigned 64-bit range. Actual HBM traffic can depend on caching, address translation, burst size and layout. Writes, timing, and energy are outside this version.

The synthetic 64K example uses 64-token pages, 32 layers, eight KV heads, head dimension 128, 128 bytes per FP8 row, and 72 bytes per packed NVFP4 row. The illustrative selector metadata stores two 16-bit extrema per channel per layer and KV head. The sample picks every tenth page for a roughly 10% budget.

A later capture format should record individual layer/head-group page streams, valid lengths, actual physical addresses or stable relative offsets, page selections before and after head unions, scale and metadata transactions, and replay order. Keep hardware measurements and runtime metadata alongside captures with units, revisions, and the verified GPU backend. Avoid including prompt text in traces by default.

## Q/K/V input for the offline oracle

`kv_oracle --trace PATH CONTEXT` evaluates one attention layer and decode step. This input contains tensors for a quality comparison. The JSON format above accounts for traffic. The two formats can be produced from the same experiment.

The binary input contains little-endian IEEE-754 float32 values with no header. The layout is eight consecutive KV-head groups. For each group, write its four query vectors, then one key vector and one value vector for each of the `CONTEXT` tokens in chronological order. Each vector has 128 elements and is contiguous. Context includes the first four mandatory sink tokens and is limited to 131,072 tokens. Source tensors should already reflect position-dependent transforms. Write every key, including sink keys, in the query's basis. To evaluate an NVFP4 cache, supply decoded NVFP4 K/V values for ordinary pages and the decoded sink values. The tool treats the supplied values as its dense reference.

`kv_oracle --trace-bf16 PATH CONTEXT` uses the same layout with little-endian 16-bit bfloat16 words. The Llama capture tool emits gzip files in this format. Decompress before passing a file to the evaluator.

`kv_oracle --trace-nvfp4 PATH CONTEXT` uses float32 rows and two query sets per group. Write four prepared, rotated query rows, then four original query rows for the sinks, followed by the same interleaved K/V layout. The first four K/V pairs are the original-basis, mean-centered BF16 keys and BF16 values expanded to float32. The remaining pairs contain the decoded NVFP4 cache with keys in the rotated basis. This mode rounds Quest extrema to FP16 and also evaluates the two-stage shortlist. [The CPU export script](../bench/export_nvfp4_oracle.py) produces this input directly from a gzip Llama capture.

`kv_oracle --sweep-nvfp4 PATH CONTEXT` accepts the same input and fixes the final budget to 5%. Its additional CSV fields give the candidate count per KV head, modeled selector read bytes, and the maximum mean dense mass attainable from the candidate set using the full dense normalizer.

The tool fixes 64-token pages, keeps the newest page inside each 5% or 10% budget, and excludes the four sinks from that budget. It emits CSV with per-group read counts, logical page-union size, retained dense softmax mass, and relative L2 error versus dense output. The raw Q/K/V trace may contain information derived from source prompts. Keep real traces in an appropriate local location and publish aggregate metrics when the tensor data is sensitive.
