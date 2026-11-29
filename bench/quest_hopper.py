"""Measure CUDA Quest-style selection and attention on synthetic NVFP4 caches."""

import argparse
import csv
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load

from kv4.cuda import decode_fp4, merge
from kv4.formats import dequantize, quantize
from preselected_hopper import DIM, HKV, HQ, PAGE, SCALE, SINK, capture, measure, reference


def metadata(k, valid):
    # Ignore the poisoned/unused tail when taking channel extrema.
    group = k[0].reshape(HKV, -1, PAGE, DIM).transpose(0, 1)
    final = group[-1:, :, :valid - (group.size(0) - 1) * PAGE]
    low = torch.cat([group[:-1].amin(dim=2), final.amin(dim=2)])
    high = torch.cat([group[:-1].amax(dim=2), final.amax(dim=2)])
    return torch.stack([low, high], dim=2).half().contiguous()


def reference_scores(bounds, prepared):
    q = prepared[0, :, :HQ // HKV].float().unsqueeze(0)
    low, high = bounds.float().unbind(dim=2)
    return torch.maximum(q * low.unsqueeze(2), q * high.unsqueeze(2)).sum(dim=-1).amax(dim=(1, 2))


def selected_mass(prepared, q, k, sink_k, valid, selected):
    grouped = q.reshape(1, HKV, HQ // HKV, DIM).float()
    logits = torch.einsum("bhgd,bhsd->bhgs", prepared[:, :, :HQ // HKV].float(), k[:, :, :valid])
    sinks = torch.einsum("bhgd,bhsd->bhgs", grouped, sink_k.float())
    weights = (torch.cat([logits, sinks], dim=-1) * SCALE).softmax(dim=-1)
    mask = torch.zeros(valid + SINK, device=q.device, dtype=torch.bool)
    for page in selected:
        mask[page * PAGE:min((page + 1) * PAGE, valid)] = True
    mask[valid:] = True
    return weights[..., mask].sum(dim=-1).mean().item()


def run(context, selector, repetitions, flush):
    torch.manual_seed(0)
    k = torch.randn((1, HKV, context, DIM), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    k = (k.float() - k[:, :, :512].float().mean(dim=2, keepdim=True)).to(k.dtype)
    sink_k, sink_v = k[:, :, :SINK].contiguous(), v[:, :, :SINK].contiguous()
    kq = quantize(k.roll(-SINK, dims=2).contiguous(), "nvfp4_h")
    vq = quantize(v.roll(-SINK, dims=2).contiguous(), "nvfp4")
    packed, smul, omul, nbk, nbv, maximum = decode_fp4.args_for(kq, vq, SCALE)
    valid = context - SINK
    pages, table, lengths = decode_fp4.pack_pages(packed, [valid], seed=11)
    ref_k = dequantize(kq, rotate_back=False).float()
    ref_v = dequantize(vq, rotate_back=False).float()
    bounds = metadata(ref_k, valid)
    decode = decode_fp4.ext().decode_fp4_paged
    page_count = table.size(1)
    inverse = torch.empty(pages.size(0), device=table.device, dtype=torch.long)
    inverse[table.flatten().long()] = torch.arange(page_count, device=table.device)

    rows = []
    # Three queries per workload, against the same fixed cache at each context.
    for workload in ("iid", "focused"):
        for seed in (101, 102, 103):
            generator = torch.Generator(device="cuda").manual_seed(seed)
            q = torch.randn((1, HQ, DIM), device="cuda", dtype=torch.bfloat16, generator=generator)
            anchor = (page_count * (seed - 100) // 4) * PAGE + 17
            if workload == "focused":
                q = (q + 2 * k[:, :, anchor + SINK].repeat_interleave(HQ // HKV, dim=1)).contiguous()
            prepared = merge.prep_q_rot(q, HKV)
            scores = reference_scores(bounds, prepared)
            torch.testing.assert_close(selector.scores(bounds, prepared), scores, rtol=1e-5, atol=1e-4)

            def select(qh, budget):
                return selector.plan(bounds, qh, table, valid, budget)

            def attend(qh, blocks, active, splits):
                partial, stats = decode(pages, blocks, active, qh, smul, omul, nbk, nbv, splits, maximum)
                return merge.merge_sink(partial, stats, q, sink_k, sink_v, SCALE)

            def dense(splits):
                return attend(merge.prep_q_rot(q, HKV), table, lengths, splits)

            def sparse(budget, splits):
                qh = merge.prep_q_rot(q, HKV)
                blocks, active = select(qh, budget)
                return attend(qh, blocks, active, splits)

            all_blocks, all_lengths = select(prepared, page_count)
            torch.testing.assert_close(all_blocks, table, atol=0, rtol=0)
            torch.testing.assert_close(all_lengths, lengths, atol=0, rtol=0)
            torch.testing.assert_close(sparse(page_count, 16), dense(16), atol=0, rtol=0)
            dense_output = dense(16).float()
            graphs = {("combined", 100, splits): capture(lambda: dense(splits))
                      for splits in (8, 16, 32)}
            details = {}
            # CUDA graphs hold raw addresses for inputs allocated before capture.
            preselected_plans = {}
            for percent in (5, 10):
                budget = math.ceil(page_count * percent / 100)
                blocks, active = select(prepared, budget)
                preselected_plans[percent] = (blocks, active)
                selected = inverse[blocks.flatten().long()].tolist()
                assert selected == sorted(set(selected)) and len(selected) == budget
                assert selected[-1] == page_count - 1
                assert active.item() == valid - (page_count - budget) * PAGE
                cutoff = scores[:-1].topk(budget - 1).values.min()
                assert scores[selected[:-1]].min() >= cutoff - 1e-4
                expected = reference(q, ref_k, ref_v, sink_k, sink_v, selected, valid)
                mass = selected_mass(prepared, q, ref_k, sink_k, valid, selected)
                graphs["selector", percent, 0] = capture(lambda: select(prepared, budget))
                for splits in (4, 8, 16, 32):
                    actual = sparse(budget, splits).float()
                    error = (actual - expected).abs().max() / expected.abs().max()
                    assert error.item() < 0.01, f"{context=} {percent=} {splits=} {error.item()=}"
                    details[percent, splits] = dict(
                        pages=budget, metadata_bytes=bounds.numel() * bounds.element_size(),
                        masked_ref_normalized_max_error=error.item(),
                        dense_relative_l2=((actual - dense_output).norm() / dense_output.norm()).item(),
                        dense_cosine=F.cosine_similarity(actual.flatten(), dense_output.flatten(), dim=0).item(),
                        dense_attention_mass_retained=mass,
                        anchor_selected=int(anchor // PAGE in selected) if workload == "focused" else "",
                    )
                    graphs["preselected", percent, splits] = capture(
                        lambda: attend(merge.prep_q_rot(q, HKV), blocks, active, splits)
                    )
                    graphs["combined", percent, splits] = capture(lambda: sparse(budget, splits))

            timings = measure(graphs, repetitions, flush)
            for (kind, percent, splits), latency in timings.items():
                rows.append(dict(context=context, batch=1, workload=workload, seed=seed, kind=kind,
                                 percent=percent, splits=splits, latency_us=f"{latency:.4f}",
                                 **(details.get((percent, splits), {}) if kind == "combined" else {})))
            best = {percent: min(latency for (kind, p, _), latency in timings.items()
                                 if kind == "combined" and p == percent)
                    for percent in (100, 5, 10)}
            print(f"{context=} {workload=} {seed=} best combined us {best}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repetitions", type=int, default=60)
    args = parser.parse_args()
    if args.repetitions < 1 or torch.cuda.get_device_capability() != (9, 0):
        parser.error("requires NVIDIA Hopper and positive repetitions")
    root = Path(__file__).resolve().parents[1]
    selector = load("kv4_quest_pages", [str(root / "cuda/quest_pages.cu")],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    flush = torch.zeros(256 * 2**20, device="cuda", dtype=torch.int8)
    with args.output.open("w", newline="") as output:
        writer = None
        for context in (65536, 131072):
            rows = run(context, selector, args.repetitions, flush)
            if writer is None:
                fields = list(dict.fromkeys(key for row in rows for key in row))
                writer = csv.DictWriter(output, fieldnames=fields)
                writer.writeheader()
            writer.writerows(rows)
            output.flush()


if __name__ == "__main__":
    main()
