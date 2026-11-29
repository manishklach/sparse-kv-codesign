"""Paired batch-1 vLLM benchmark with held-out 64K prompts and online metadata."""

import argparse
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_PLUGINS"] = "kv4_hopper"
os.environ["KV4_VLLM"] = "1"
os.environ["KV4_FORMAT"] = "nvfp4"
os.environ["KV4_BOUNDARY"] = "0"
os.environ["KV4_KMEAN"] = "1"
os.environ["KV4_SINKS"] = "1"
os.environ["KV4_K8"] = "0"
os.environ["KV4_MERGE"] = "v1"
os.environ["KV4_MAX_SPLITS"] = "16"

from capture_llama_qkv import MODEL, REVISION

CONTEXT = 65536
OUTPUT_TOKENS = 65
# Frozen cases use new entities, a different distractor generator and new facts.
# None of these cases contributed to choosing the centroid design.
CASES = (
    ("retrieval_early", 0.08, "Atlas-39", "vapor lantern", False),
    ("retrieval_middle", 0.46, "Cedar-84", "copper thistle", False),
    ("retrieval_late", 0.87, "Mesa-62", "indigo sparrow", False),
    ("two_hop_early", 0.15, "Aster", "eleven weeks", True),
    ("two_hop_middle", 0.43, "Beryl", "seventeen months", True),
    ("two_hop_late", 0.73, "Clover", "twenty days", True),
)


def prompt(tokenizer, case, length):
    name, fraction, entity, answer, reasoning = case
    rng = random.Random("held-out:" + name)
    fillers = "\n".join(
        f"Ledger {index:05}: shelf {rng.randrange(100, 900)} recorded "
        f"{rng.randrange(2, 900)} units of {rng.choice(('paper', 'linen', 'glass', 'wire', 'ink'))}."
        for index in range(8500)
    )
    if reasoning:
        code = "regime-" + entity.lower()
        question = f"How long does project {entity} have to preserve its logs?"
        notices = (f"An official amendment places project {entity} under {code}.",
                   f"Preservation rule: projects under {code} must preserve their logs for {answer}.")
    else:
        question = f"What is the exact identification phrase for {entity}?"
        notices = (f"Official directory correction: the identification phrase for {entity} is {answer}.", "")
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Read these records.\n{{LEDGER}}\n" + question
          + " Reply with only the answer on the first line."}],
        tokenize=False, add_generation_prompt=True,
    )
    first, last = rendered.split("{{LEDGER}}")
    encode = lambda value: tokenizer.encode(value, add_special_tokens=False)
    prefix, suffix = encode(first), encode(last)
    facts = [encode("\n" + note + "\n") if note else [] for note in notices]
    needed = length - len(prefix) - len(suffix) - sum(map(len, facts))
    stream = encode(fillers)
    if not 0 < needed <= len(stream):
        raise RuntimeError("requested test prompt length is invalid")
    start = int(needed * fraction)
    second = int(needed * min(0.93, fraction + 0.19))
    return prefix + stream[:start] + facts[0] + stream[start:second] + facts[1] + stream[second:needed] + suffix


def normalize(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def verify_online_writer(torch, extension):
    from kv4.cuda.store_fp4 import StoreNVFP4

    store = StoreNVFP4(torch.device("cuda"), 0.004, 0.004, rot_k=True)
    generator = torch.Generator(device="cuda").manual_seed(922)
    keys = torch.randn((64, 8, 128), dtype=torch.bfloat16, device="cuda", generator=generator)
    pages = torch.zeros((1, 8, 9216), dtype=torch.uint8, device="cuda")
    means = torch.full((1, 8, 128), float("nan"), dtype=torch.float16, device="cuda")
    slots = torch.arange(64, dtype=torch.int64, device="cuda")
    kword, kbits, _, _, kspos, _ = store.tabs
    for begin, end in ((0, 63), (63, 64)):
        store(keys[begin:end], keys[begin:end], slots[begin:end], pages)
        extension.update_centroids(pages, slots[begin:end], kword, kbits, kspos, store.ts_k, means)
        if end < 64:
            assert means.isnan().all(), "partial page finalized early"
    key, _ = store.dequant_raw(pages, torch.zeros(1, dtype=torch.int32, device="cuda"), 64)
    expected = key.float().mean(dim=0) * store.ts_k
    torch.testing.assert_close(means[0].float(), expected, atol=0.002, rtol=0.01)
    print("Verified online centroid against decoded packed keys after chunked writes", flush=True)


def run(engine, integration, sampling, mode, name, ids, expected, *, graph=False):
    integration.enabled = mode == "centroid"
    before = dict(integration.stats)
    received = []
    start = time.perf_counter()
    engine.add_request(f"{name}-{mode}", {"prompt_token_ids": ids}, sampling)
    while engine.has_unfinished_requests():
        for output in engine.step():
            completion = output.outputs[0]
            if len(completion.token_ids) > len(received):
                received.extend([time.perf_counter()] * (len(completion.token_ids) - len(received)))
    if len(received) != OUTPUT_TOKENS:
        raise RuntimeError(f"{name}/{mode}: unexpected output token count {len(received)}")
    counts = {key: integration.stats[key] - before[key] for key in before}
    if mode == "centroid" and not graph and not (counts["sparse_calls"] and counts["decode_update_calls"]):
        raise RuntimeError("sparse dispatch or online updates did not run")
    lines = [line for line in completion.text.splitlines() if line.strip()]
    first_line = lines[0] if lines else ""
    return dict(case=name, mode=mode, prompt_tokens=len(ids), generated_tokens=len(received),
                expected=expected, first_line=first_line,
                exact_match=normalize(first_line) == normalize(expected),
                generated_sha256=hashlib.sha256(",".join(map(str, completion.token_ids)).encode()).hexdigest(),
                ttft_ms=1000 * (received[0] - start),
                tpot_ms=1000 * (received[-1] - received[0]) / (len(received) - 1),
                token_sha256=hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest(), **counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--profile-paths", action="store_true")
    args = parser.parse_args()
    os.environ["KV4_CALIB"] = str(args.calibration.resolve())
    import torch
    import vllm
    from integrations import vllm_centroid as integration

    integration.install()
    verify_online_writer(torch, integration.extension())
    llm = vllm.LLM(model=MODEL, revision=REVISION, dtype="bfloat16",
                   enforce_eager=True, enable_prefix_caching=False, max_num_seqs=1,
                   max_num_batched_tokens=8192, max_model_len=CONTEXT + OUTPUT_TOKENS,
                   kv_cache_dtype="ultraquant_4bit", block_size=64, async_scheduling=False,
                   kv_cache_memory_bytes=8 * 2**30)
    sampling = vllm.SamplingParams(temperature=0, max_tokens=OUTPUT_TOKENS,
                                   min_tokens=OUTPUT_TOKENS, ignore_eos=True)
    engine = llm.llm_engine
    tokenizer = llm.get_tokenizer()
    warmup = prompt(tokenizer, ("warmup", 0.2, "Warm-02", "white rain", False), 4096)
    for mode in ("dense", "centroid"):
        run(engine, integration, sampling, mode, "warmup", warmup, "white rain")
    print("Warmup complete", flush=True)
    if args.profile_paths:
        from profile_centroid_paths import compare
        compare(engine, integration, sampling, prompt(tokenizer, CASES[0], CONTEXT), args.output)
        return
    with args.output.open("w", encoding="utf-8") as output:
        for index, case in enumerate(CASES):
            ids = prompt(tokenizer, case, CONTEXT)
            order = ("dense", "centroid") if index % 2 == 0 else ("centroid", "dense")
            for mode in order:
                record = run(engine, integration, sampling, mode, case[0], ids, case[3])
                record.update(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                              vllm=vllm.__version__, model=MODEL, revision=REVISION)
                line = json.dumps(record)
                output.write(line + "\n")
                output.flush()
                print(line, flush=True)


if __name__ == "__main__":
    main()
