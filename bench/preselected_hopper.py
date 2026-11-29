"""Compare full and preselected pages with the same Hopper CUDA decode path."""

import argparse
import csv
import math
from pathlib import Path
from statistics import median

import torch
from torch.utils.cpp_extension import load

from kv4.cuda import decode_fp4, merge
from kv4.formats import dequantize, quantize, rotate

PAGE = 64
SINK = 4
HQ, HKV, DIM = 32, 8, 128
SCALE = DIM ** -0.5


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph


def measure(graphs, repetitions, flush):
    """Interleave CUDA graph timings and evict L2 with a read before each one."""
    times = {name: [] for name in graphs}
    names = list(graphs)
    for repetition in range(repetitions):
        offset = repetition % len(names)
        for name in names[offset:] + names[:offset]:
            flush.max()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            times[name].append(start.elapsed_time(end) * 1000)
    return {name: median(samples) for name, samples in times.items()}


def reference(q, k, v, sink_k, sink_v, selected, valid):
    tokens = [token for page in selected
              for token in range(page * PAGE, min((page + 1) * PAGE, valid))]
    indices = torch.tensor(tokens, dtype=torch.long, device=q.device)
    k = k.index_select(2, indices)
    v = v.index_select(2, indices)
    grouped = q.reshape(1, HKV, HQ // HKV, DIM).float()
    rotated = rotate(q.float(), DIM).half().float().reshape_as(grouped)
    logits = torch.cat(
        [torch.einsum("bhgd,bhsd->bhgs", grouped, sink_k.float()),
         torch.einsum("bhgd,bhsd->bhgs", rotated, k)], dim=-1
    )
    values = torch.cat([sink_v.float(), v], dim=2)
    return torch.einsum("bhgs,bhsd->bhgd", (logits * SCALE).softmax(-1), values).reshape_as(q)


def run(context, compact, repetitions, flush):
    torch.manual_seed(0)
    q = torch.randn((1, HQ, DIM), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, HKV, context, DIM), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    k = (k.float() - k[:, :, :512].float().mean(dim=2, keepdim=True)).to(k.dtype)
    sink_k, sink_v = k[:, :, :SINK].contiguous(), v[:, :, :SINK].contiguous()
    valid = context - SINK
    # Put the held-out sink tokens after the live KV region so pack_pages can
    # poison the unused tail of its last 64-token page.
    kq = quantize(k.roll(-SINK, dims=2).contiguous(), "nvfp4_h")
    vq = quantize(v.roll(-SINK, dims=2).contiguous(), "nvfp4")
    cache, smul, omul, nbk, nbv, maximum = decode_fp4.args_for(kq, vq, SCALE)
    pages, table, lengths = decode_fp4.pack_pages(cache, [valid], seed=11)
    ref_k = dequantize(kq, rotate_back=False).float()
    ref_v = dequantize(vq, rotate_back=False).float()
    extension = decode_fp4.ext()
    count = table.size(1)

    def decode(blocks, seq_lens, splits):
        qh = merge.prep_q_rot(q, HKV)
        partial, stats = extension.decode_fp4_paged(
            pages, blocks, seq_lens, qh, smul, omul, nbk, nbv, splits, maximum
        )
        return merge.merge_sink(partial, stats, q, sink_k, sink_v, SCALE)

    all_pages = list(range(count))
    full_table, full_lengths = compact(table, valid, all_pages)
    torch.testing.assert_close(full_table, table, atol=0, rtol=0)
    torch.testing.assert_close(full_lengths, lengths, atol=0, rtol=0)
    torch.testing.assert_close(decode(full_table, full_lengths, 16),
                               decode(table, lengths, 16), atol=0, rtol=0)
    for rejected in ([], [1, 1], [1, 0], [-1], [count]):
        try:
            compact(table, valid, rejected)
        except RuntimeError:
            continue
        raise AssertionError(f"accepted invalid selection {rejected}")

    rows = []
    for seed in (101, 102, 103):
        selection = torch.randperm(count - 1, generator=torch.Generator().manual_seed(seed)).tolist()
        cases = {100: (table, lengths, all_pages)}
        for percent in (5, 10):
            budget = math.ceil(count * percent / 100)
            # Keep the partial most recent page inside the requested budget.
            selected = sorted(selection[:budget - 1]) + [count - 1]
            blocks, seq_lens = compact(table, valid, selected)
            cases[percent] = (blocks, seq_lens, selected)

        graphs, errors = {}, {}
        for percent, (blocks, seq_lens, selected) in cases.items():
            expected = reference(q, ref_k, ref_v, sink_k, sink_v, selected, valid)
            for splits in (1, 2, 4, 8, 16, 32):
                key = (percent, splits)
                actual = decode(blocks, seq_lens, splits).float()
                error = (actual - expected).abs().max().item()
                relative = error / expected.abs().max().item()
                if not math.isfinite(relative) or relative > 0.01:
                    raise AssertionError(f"{context=} {key=} max normalized error {relative:.4g}")
                errors[key] = relative
                graphs[key] = capture(lambda: decode(blocks, seq_lens, splits))
        timings = measure(graphs, repetitions, flush)
        for (percent, splits), latency in timings.items():
            _, seq_lens, selected = cases[percent]
            rows.append(dict(context=context, batch=1, seed=seed, budget_percent=percent,
                             selected_pages=len(selected), total_pages=count,
                             active_nvfp4_tokens=seq_lens.item(), splits=splits,
                             latency_us=f"{latency:.4f}", normalized_max_error=f"{errors[percent, splits]:.6g}"))
        for percent in (100, 5, 10):
            best = min((latency, splits) for (budget, splits), latency in timings.items()
                       if budget == percent)
            print(f"{context=} {seed=} {percent=} best {best[0]:.2f} us, splits={best[1]}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repetitions", type=int, default=60)
    args = parser.parse_args()
    if args.repetitions <= 0:
        parser.error("--repetitions must be positive")
    if torch.cuda.get_device_capability() != (9, 0):
        parser.error("requires NVIDIA Hopper")
    root = Path(__file__).resolve().parents[1]
    extension = load("preselected_pages", [str(root / "cuda/preselected_pages.cpp")])
    flush = torch.zeros(256 * 2**20, device="cuda", dtype=torch.int8)
    with args.output.open("w", newline="") as output:
        writer = None
        for context in (65536, 131072):
            rows = run(context, extension.compact_pages, args.repetitions, flush)
            if writer is None:
                writer = csv.DictWriter(output, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            output.flush()


if __name__ == "__main__":
    main()
