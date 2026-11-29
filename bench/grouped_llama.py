"""Benchmark independent KV-head page lists on captured Llama attention."""

import argparse
import csv
import gzip
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.cpp_extension import load

from kv4.cuda import decode_fp4, merge
from kv4.formats import dequantize, quantize
from preselected_hopper import DIM, HKV, HQ, PAGE, SCALE, SINK, capture, measure
from quest_hopper import metadata

CONTEXT = 65536
GQA = HQ // HKV


def load_trace(path):
    with gzip.open(path, "rb") as stream:
        words = np.frombuffer(stream.read(), dtype="<i2").copy()
    data = torch.from_numpy(words).to("cuda").view(torch.bfloat16).reshape(HKV, -1)
    query = data[:, :GQA * DIM].reshape(1, HQ, DIM).contiguous()
    cache = data[:, GQA * DIM:].reshape(1, HKV, CONTEXT, 2, DIM)
    k, v = cache.unbind(dim=3)
    return query, k.contiguous(), v.contiguous()


def masked_reference(q, qh, k, v, sink_k, sink_v, ids):
    offsets = torch.arange(PAGE, device=q.device)
    indices = (ids[..., None] * PAGE + offsets).flatten(1)
    indices = indices[:, :-SINK, None].expand(-1, -1, DIM).unsqueeze(0)
    key = k.gather(2, indices)
    value = v.gather(2, indices)
    sinks = torch.einsum("bhgd,bhsd->bhgs", q.reshape(1, HKV, GQA, DIM).float(), sink_k.float())
    logits = torch.einsum("bhgd,bhsd->bhgs", qh[:, :, :GQA].float(), key)
    weights = (torch.cat([sinks, logits], dim=-1) * SCALE).softmax(dim=-1)
    return torch.einsum("bhgs,bhsd->bhgd", weights, torch.cat([sink_v.float(), value], dim=2))


def run(path, selector, repetitions, flush, centroids=False):
    q, k, v = load_trace(path)
    k = (k.float() - k[:, :, :512].float().mean(dim=2, keepdim=True)).to(k.dtype)
    sink_k, sink_v = k[:, :, :SINK].contiguous(), v[:, :, :SINK].contiguous()
    kq = quantize(k.roll(-SINK, dims=2).contiguous(), "nvfp4_h")
    vq = quantize(v.roll(-SINK, dims=2).contiguous(), "nvfp4")
    packed, smul, omul, nbk, nbv, mx = decode_fp4.args_for(kq, vq, SCALE)
    valid = CONTEXT - SINK
    pages, table, lengths = decode_fp4.pack_pages(packed, [valid], seed=11)
    flat_pool = pages.view(-1, 1, pages.size(-1))
    keys = dequantize(kq, rotate_back=False).float()
    values = dequantize(vq, rotate_back=False).float()
    bounds = metadata(keys, valid)
    decode = decode_fp4.ext().decode_fp4_paged
    qh = merge.prep_q_rot(q, HKV)
    count = table.size(1)
    physical_to_logical = torch.empty(pages.size(0), device=q.device, dtype=torch.long)
    physical_to_logical[table.flatten().long()] = torch.arange(count, device=q.device)
    head_ids = torch.arange(HKV, device=q.device).unsqueeze(1)
    shared_scores = selector.scores(bounds, qh)
    query = qh[0, :, :GQA].float().unsqueeze(0)
    low, high = bounds.float().unbind(dim=2)
    reference_scores = torch.maximum(query * low.unsqueeze(2), query * high.unsqueeze(2))
    reference_scores = reference_scores.sum(dim=-1).amax(dim=-1).transpose(0, 1)
    group_scores = selector.group_scores(bounds, qh)
    torch.testing.assert_close(group_scores, reference_scores, rtol=1e-5, atol=1e-3)
    torch.testing.assert_close(group_scores.amax(dim=0), shared_scores, atol=0, rtol=0)
    if centroids:
        rows = keys[0].reshape(HKV, count, PAGE, DIM).transpose(0, 1)
        full = torch.cat([rows[:-1].mean(dim=2), rows[-1:, :, :PAGE - SINK].mean(dim=2)]).half().contiguous()
        coarse = full[..., ::4].contiguous()
        full_scores = torch.einsum("phd,hgd->hpg", full.float(), query[0]).amax(dim=-1)
        coarse_scores = torch.einsum("phd,hgd->hpg", coarse.float(), query[0, ..., ::4]).amax(dim=-1)

    def attend(prepared, blocks, active, splits, grouped=False):
        if grouped:
            partial, stats = decode(flat_pool, blocks, active, prepared.view(HKV, 1, 8, DIM),
                                    smul, omul, nbk, nbv, splits, mx)
            partial = partial.view(1, HKV, splits, GQA, DIM)
            stats = stats.view(1, HKV, splits, GQA, 2)
        else:
            partial, stats = decode(pages, blocks, active, prepared, smul, omul, nbk, nbv, splits, mx)
        return merge.merge_sink(partial, stats, q, sink_k, sink_v, SCALE)

    def dense(splits):
        return attend(merge.prep_q_rot(q, HKV), table, lengths, splits)

    def select(prepared, budget, method):
        if method in ("centroid128", "centroid32_then128"):
            candidates = 80 if method == "centroid32_then128" else 0
            return selector.centroid_plan(full, coarse, prepared, table, valid, budget, candidates)
        return selector.plan(bounds, prepared, table, valid, budget, method == "per_kv_head")

    def sparse(budget, splits, method):
        prepared = merge.prep_q_rot(q, HKV)
        blocks, active = select(prepared, budget, method)
        return attend(prepared, blocks, active, splits, method != "shared")

    dense_output = dense(16)
    for method in (("per_kv_head", "centroid128") if centroids else ("per_kv_head",)):
        all_blocks, all_lengths = select(qh, count, method)
        torch.testing.assert_close(all_blocks.long(), table.long() * HKV + head_ids, atol=0, rtol=0)
        torch.testing.assert_close(all_lengths, lengths.expand(HKV), atol=0, rtol=0)
        torch.testing.assert_close(attend(qh, all_blocks, all_lengths, 16, True),
                                   dense_output, atol=0, rtol=0)

    graphs = {("dense", 100, "combined", splits): capture(lambda: dense(splits))
              for splits in (8, 16, 32)}
    details = {}
    plans = {}  # Retain externally allocated graph inputs until replay completes.
    methods = ("shared", "per_kv_head")
    if centroids:
        methods += ("centroid128", "centroid32_then128")
    for name in methods:
        grouped = name != "shared"
        for percent in ((5,) if centroids else (5, 10)):
            budget = math.ceil(count * percent / 100)
            blocks, active = select(qh, budget, name)
            plans[name, percent] = (blocks, active)
            assert (active == valid - (count - budget) * PAGE).all()
            if grouped:
                assert torch.equal(blocks.remainder(HKV).long(), head_ids.expand(-1, budget))
                logical = physical_to_logical[blocks.long() // HKV]
                ranking = group_scores
            else:
                logical = physical_to_logical[blocks.long()].expand(HKV, -1)
                ranking = shared_scores.expand(HKV, -1)
            assert (logical[:, 1:] > logical[:, :-1]).all() and (logical[:, -1] == count - 1).all()
            if name == "centroid128":
                ranking = full_scores
            rank_window = ranking[:, :-1]
            if name == "centroid32_then128":
                candidates = coarse_scores[:, :-1].topk(79).indices
                assert (logical[:, :-1, None] == candidates[:, None, :]).any(dim=-1).all()
                ranking = full_scores
                rank_window = full_scores.gather(1, candidates)
            cutoff = rank_window.topk(budget - 1).values[:, -1:]
            tolerance = 1e-3 if name.startswith("centroid") else 0.0
            assert (ranking.gather(1, logical[:, :-1]) >= cutoff - tolerance).all(), name
            expected = masked_reference(q, qh, keys, values, sink_k, sink_v, logical)
            graphs[name, percent, "selector", 0] = capture(lambda: select(qh, budget, name))
            for splits in (4, 8, 16, 32):
                actual = sparse(budget, splits, name).float().reshape_as(expected)
                masked_error = ((actual - expected).abs().max() / expected.abs().max()).item()
                assert math.isfinite(masked_error) and masked_error < 0.01, f"{path.name} {name} {masked_error=}"
                l2 = ((actual.flatten() - dense_output.float().flatten()).norm()
                      / dense_output.float().norm()).item()
                details[name, percent, splits] = (l2, masked_error, logical.unique().numel())
                graphs[name, percent, "preselected", splits] = capture(
                    lambda: attend(merge.prep_q_rot(q, HKV), blocks, active, splits, grouped))
                graphs[name, percent, "combined", splits] = capture(
                    lambda: sparse(budget, splits, name))

    timings = measure(graphs, repetitions, flush)
    rows = []
    for (name, percent, phase, splits), latency in timings.items():
        l2, masked, union = details.get((name, percent, splits), ("", "", "")) if phase == "combined" else ("", "", "")
        rows.append(dict(trace=path.name.removesuffix(".bf16.gz"), selector=name, budget_percent=percent,
                         phase=phase, splits=splits, latency_us=f"{latency:.4f}",
                         relative_l2=l2, masked_reference_error=masked, union_pages=union))
    print(f"{path.name}: {len(rows)} verified timing rows", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--repetitions", type=int, default=60)
    parser.add_argument("--centroids", action="store_true",
                        help="compare the direct and cascade centroid selectors at 5%")
    args = parser.parse_args()
    if args.repetitions < 1 or torch.cuda.get_device_capability() != (9, 0):
        parser.error("requires Hopper and positive repetitions")
    root = Path(__file__).resolve().parents[1]
    selector = load("kv4_quest_pages", [str(root / "cuda/quest_pages.cu")],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    flush = torch.zeros(256 * 2**20, device="cuda", dtype=torch.int8)
    with args.output.open("w", newline="") as output:
        writer = None
        for trace in args.traces:
            rows = run(trace, selector, args.repetitions, flush, args.centroids)
            if writer is None:
                writer = csv.DictWriter(output, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            output.flush()


if __name__ == "__main__":
    main()
