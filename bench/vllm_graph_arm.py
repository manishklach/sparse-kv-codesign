"""Run one isolated eager or full-model CUDA Graph arm of the 64K benchmark."""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager

os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "0"

from vllm_centroid_replay import CASES, CONTEXT, MODEL, OUTPUT_TOKENS, REVISION, prompt, run


@contextmanager
def capture_coverage(torch, backend):
    """Count distinct layer implementations only while CUDA is recording."""
    layers = {"decode": set(), "update": set(), "sparse": set()}
    impl = backend.CentroidImpl
    decode, store = impl._decode_attention, impl._store_kv

    def checked_decode(layer, *args, **kwargs):
        before = backend.stats["sparse_calls"]
        result = decode(layer, *args, **kwargs)
        if torch.cuda.is_current_stream_capturing():
            layers["decode"].add(id(layer))
            if backend.stats["sparse_calls"] > before:
                layers["sparse"].add(id(layer))
        return result

    def checked_store(layer, *args, **kwargs):
        before = backend.stats["update_calls"]
        result = store(layer, *args, **kwargs)
        if torch.cuda.is_current_stream_capturing() and backend.stats["update_calls"] > before:
            layers["update"].add(id(layer))
        return result

    with patch.object(impl, "_decode_attention", checked_decode), patch.object(impl, "_store_kv", checked_store):
        yield layers


def check_selector(torch, extension):
    """Replay one captured selector with different Q, page maps and live lengths."""
    generator = torch.Generator(device="cuda").manual_seed(417)
    means = torch.randn(1025, 8, 128, device="cuda", dtype=torch.float16, generator=generator)
    q = torch.randn(1, 8, 8, 128, device="cuda", dtype=torch.float16, generator=generator)
    table = torch.arange(1025, device="cuda", dtype=torch.int32).view(1, -1)
    length = torch.ones(1, device="cuda", dtype=torch.int32)
    extension.graph_centroid_plan(means, q, table, length)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selected, lengths = extension.graph_centroid_plan(means, q, table, length)
    for n in (65537, 65538, 65599, 65600, 65536, 2561):
        length.fill_(n)
        table.copy_(torch.randperm(1025, device="cuda", generator=generator))
        q.normal_(generator=generator)
        graph.replay()
        ids, expected = extension.online_centroid_plan(means, q, table, n)
        assert torch.equal(selected[:, :ids.size(1)], ids) and torch.equal(lengths, expected)


def check_update(torch, extension):
    """Replay packed writes and finalization across a physical page boundary."""
    from kv4.cuda.store_fp4 import StoreNVFP4

    writer = StoreNVFP4(torch.device("cuda"), 0.004, 0.004, rot_k=True)
    pages = torch.zeros((2, 8, 9216), device="cuda", dtype=torch.uint8)
    means = torch.full((2, 8, 128), float("nan"), device="cuda", dtype=torch.float16)
    keys = torch.randn(128, 8, 128, device="cuda", dtype=torch.bfloat16)
    slots = torch.arange(128, device="cuda")
    writer(keys, keys, slots, pages)
    key = torch.empty_like(keys[:1])
    slot = slots[:1].clone()
    word, bits, _, _, scale_pos, _ = writer.tabs
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        writer(key, key, slot, pages)
        extension.update_centroids(pages, slot, word, bits, scale_pos, writer.ts_k, means)
    for index in (62, 63, 64, 127):
        key.copy_(-keys[index:index+1])
        slot.fill_(index)
        graph.replay()
        page = index // 64
        if index % 64 != 63:
            assert means[page].isnan().all()
        else:
            block = torch.tensor([page], dtype=torch.int32, device="cuda")
            decoded, _ = writer.dequant_raw(pages, block, 64)
            torch.testing.assert_close(means[page].float(), decoded.float().mean(0) * writer.ts_k,
                                       atol=0.002, rtol=0.01)


def validate_replay(engine, request, torch):
    from vllm.compilation.cuda_graph import CUDAGraphWrapper
    from vllm.config import CUDAGraphMode

    graphs = {id(entry.cudagraph) for wrapper in CUDAGraphWrapper._all_instances
              if wrapper.runtime_mode == CUDAGraphMode.FULL
              for entry in wrapper.concrete_cudagraph_entries.values() if entry.cudagraph is not None}
    if not graphs:
        raise RuntimeError("vLLM did not capture a full-model graph")
    replay = torch.cuda.CUDAGraph.replay
    step = engine.step
    per_step = []

    def counted(graph):
        if id(graph) in graphs:
            per_step[-1] += 1
        return replay(graph)

    def checked_step():
        per_step.append(0)
        return step()

    with patch.object(torch.cuda.CUDAGraph, "replay", counted), patch.object(engine, "step", checked_step):
        record = request("validation")
    if per_step[-64:] != [1] * 64 or any(per_step[:-64]):
        raise RuntimeError(f"expected eager prefill and one full graph per decode: {per_step}")
    return record, sum(per_step)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--mode", choices=("dense", "centroid"), required=True)
    parser.add_argument("--execution", choices=("eager", "graph"), required=True)
    parser.add_argument("--all-prompts", action="store_true")
    args = parser.parse_args()
    os.environ["KV4_CALIB"] = str(args.calibration.resolve(strict=True))
    import torch
    import vllm
    from integrations import vllm_centroid as backend

    graph = args.execution == "graph"
    backend.enabled = args.mode == "centroid"
    backend.graph_plan = graph and backend.enabled
    backend.install()
    if backend.graph_plan:
        check_selector(torch, backend.extension())
        check_update(torch, backend.extension())
    with capture_coverage(torch, backend) as coverage:
        config = dict(mode=0)
        if graph:
            config.update(cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[1])
        llm = vllm.LLM(
            model=MODEL, revision=REVISION, dtype="bfloat16", enforce_eager=not graph,
            enable_prefix_caching=False, max_num_seqs=1, max_num_batched_tokens=8192,
            max_model_len=CONTEXT + OUTPUT_TOKENS, kv_cache_dtype="ultraquant_4bit",
            block_size=64, async_scheduling=False, kv_cache_memory_bytes=8 * 2**30,
            compilation_config=config,
        )
    counts = {name: len(layers) for name, layers in coverage.items()}
    sparse_layers = 31 if backend.graph_plan else 0
    if counts != dict(decode=31 if graph else 0, update=sparse_layers, sparse=sparse_layers):
        raise RuntimeError(f"unexpected captured layer coverage: {counts}")
    sampling = vllm.SamplingParams(temperature=0, max_tokens=OUTPUT_TOKENS,
                                   min_tokens=OUTPUT_TOKENS, ignore_eos=True)
    with args.output.open("x") as out:
        for case in CASES if args.all_prompts else CASES[:1]:
            ids = prompt(llm.get_tokenizer(), case, CONTEXT)

            def request(name):
                return run(llm.llm_engine, backend, sampling, args.mode, f"{case[0]}-{name}", ids, case[3], graph=graph)

            if graph:
                baseline, replays = validate_replay(llm.llm_engine, request, torch)
            else:
                baseline, replays = request("warmup"), 0
            if args.mode == "centroid":
                if baseline["update_calls"] - baseline["decode_update_calls"] != 248:
                    raise RuntimeError("missing online prefill metadata")
                expected = 0 if graph else 64 * 31
                if (baseline["sparse_calls"], baseline["decode_update_calls"]) != (expected, expected):
                    raise RuntimeError("unexpected eager decode dispatch count")
            for rep in range(4):
                record = request(f"timed-{rep}")
                if record["generated_sha256"] != baseline["generated_sha256"]:
                    raise RuntimeError("output changed across repetitions")
                record.update(case=case[0], rep=rep, execution=args.execution, validation_replays=replays,
                              captured_layers=counts,
                              model=MODEL, revision=REVISION, gpu=torch.cuda.get_device_name(),
                              torch=torch.__version__, vllm=vllm.__version__)
                print(json.dumps(record), file=out, flush=True)



if __name__ == "__main__":
    main()
