"""Matched eager decode measurements. Invoked by vllm_centroid_replay --profile-paths."""

import hashlib
import json
import time
from collections import defaultdict
from contextlib import nullcontext

import torch


class Plans:
    def __init__(self, backend):
        self.backend = backend
        self.recorded = defaultdict(list)
        self.logical = {}
        self.physical = {}

    def capture(self, layer, query, table, length):
        blocks, lengths = self.backend.extension().online_centroid_plan(
            layer._centroids, query, table, length)
        if layer not in self.logical:
            # The first decode already owns the final partial page for all 64 steps.
            self.logical[layer] = table[0, :1025].clone()
        self.recorded[layer].append((blocks, lengths))
        return blocks, lengths

    def freeze(self):
        assert len(self.recorded) == 31
        for layer, rows in self.recorded.items():
            assert len(rows) == 64
            ids = torch.stack([blocks for blocks, _ in rows])
            table = self.logical[layer]
            sorted_pages, ranks = table.sort()
            indices = torch.searchsorted(sorted_pages, ids // 8)
            assert torch.equal(sorted_pages[indices], ids // 8)
            self.logical[layer] = ranks[indices]

    def replay(self, layer, query, table, length):
        index = length - 65537
        if index == 0:
            logical = self.logical[layer]
            heads = torch.arange(8, device=table.device).view(1, 8, 1)
            ids = (table[0][logical] * 8 + heads).int()
            self.physical[layer] = tuple(zip(ids.unbind(), (r[1] for r in self.recorded[layer])))
        return self.physical[layer][index]


def compare(engine, backend, sampling, ids, output):
    modes = ("dense", "precomputed", "online", "precomputed_updates")
    plans = Plans(backend)
    reference = None
    with output.open("w") as stream:
        def request(mode, rep, trace=False):
            nonlocal reference
            backend.enabled = mode != "dense"
            backend.maintain_metadata = mode != "precomputed"
            backend.plan_override = (plans.capture if mode == "capture" else
                                     plans.replay if mode.startswith("precomputed") else None)
            before = backend.stats.copy()
            engine.add_request(f"{mode}-{rep}", {"prompt_token_ids": ids}, sampling)
            stamps = []
            while engine.has_unfinished_requests():
                step = len(stamps)
                profile = trace and step in (16, 64)
                context = torch.profiler.profile(activities=[
                    torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA
                ]) if profile else nullcontext()
                with context as prof:
                    outputs = engine.step()
                now = time.perf_counter()
                if profile:
                    prof.export_chrome_trace(str(output.parent / f"{mode}-{step}.json.gz"))
                for item in outputs:
                    tokens = list(item.outputs[0].token_ids)
                    if len(tokens) > step:
                        assert len(tokens) == step + 1
                        stamps.append(now)
            assert len(stamps) == 65
            if mode == "capture":
                reference = tokens
                plans.freeze()
            elif mode != "dense":
                assert tokens == reference, f"{mode} token trajectory drift"
            counts = {k: v - before[k] for k, v in backend.stats.items()}
            assert counts["sparse_calls"] == 1984 * int(mode != "dense")
            assert counts["decode_update_calls"] == 1984 * int(backend.enabled and backend.maintain_metadata)
            elapsed = [1000 * (b-a) for a, b in zip(stamps, stamps[1:])]
            row = dict(mode=mode, rep=rep, traced=trace, intervals_ms=elapsed,
                       tpot_ms=sum(elapsed[1:])/63, token_hash=hashlib.sha256(bytes(str(tokens),"ascii")).hexdigest(),
                       **counts)
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            print(mode, rep, row["tpot_ms"], flush=True)

        request("capture", -1)
        for rep in range(4):
            for mode in modes[rep:] + modes[:rep]:
                request(mode, rep)
        for mode in modes[:3]:
            request(mode, "trace", True)
