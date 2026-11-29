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
