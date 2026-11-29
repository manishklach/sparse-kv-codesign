"""Capture the first batch-1 decode step after a 65,535-token Llama prefill."""

import argparse
import gzip
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from torch.nn.functional import scaled_dot_product_attention
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer, __version__

MODEL = "unsloth/Meta-Llama-3.1-8B-Instruct"
REVISION = "a2856192dd7c25b842431f39c179a6c2c2f627d1"
CONTEXT = 65536
LAYERS = (8, 24)
CASES = {
    "retrieval": (
        "Registry amendment: the one valid access phrase for archive Z-17 is silver orchard.",
        "What is the access phrase for archive Z-17? Reply with the phrase only.",
    ),
    "synthesis": (
        "Policy amendment: project Rowan requires audit approval. Separately, any project "
        "with audit approval must retain its original manifests for twelve months.",
        "For project Rowan, how long must original manifests be retained? Give the duration only.",
    ),
}
TOPICS = ("dock", "garden", "archive", "workshop", "library", "warehouse", "depot")
ACTIONS = ("reviewed", "counted", "filed", "moved", "marked", "inspected")
ITEMS = ("containers", "records", "manifests", "tools", "folders", "signs")


def prompt_tokens(tokenizer, case):
    fact, question = CASES[case]
    messages = [{"role": "user", "content":
                 "Use the following records to answer the question.\n\n"
                 + fact + "\n\n{{RECORDS}}\n\n" + question}]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    begin, end = rendered.split("{{RECORDS}}")
    prefix = tokenizer.encode(begin, add_special_tokens=False)
    suffix = tokenizer.encode(end, add_special_tokens=False)
    rng = random.Random(17)
    records = "\n".join(
        f"Record {i:05d}: Team {rng.choice(TOPICS)} {rng.choice(ACTIONS)} "
        f"{rng.randrange(3, 900)} {rng.choice(ITEMS)}. Routine entry, no policy change."
        for i in range(1, 6501)
    )
    needed = CONTEXT - 1 - len(prefix) - len(suffix)
    filler = tokenizer.encode(records, add_special_tokens=False)
    if len(filler) < needed:
        raise RuntimeError("filler is too short")
    return prefix + filler[:needed] + suffix


def write_trace(path, query, key, value):
    if (query.shape != (1, 32, 1, 128) or key.shape != (1, 8, CONTEXT, 128)
            or value.shape != key.shape or any(x.dtype != torch.bfloat16 for x in (query, key, value))):
        raise RuntimeError("unexpected Llama Q/K/V layout")

    def write(stream, tensor):
        words = tensor.contiguous().cpu().view(torch.int16).numpy().astype("<i2", copy=False)
        stream.write(memoryview(words).cast("B"))

    temporary = path.with_suffix(".partial")
    with gzip.open(temporary, "wb", compresslevel=1) as stream:
        for group in range(8):
            write(stream, query[0, group * 4:(group + 1) * 4, 0])
            write(stream, torch.stack([key[0, group], value[0, group]], dim=1))
    temporary.replace(path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if torch.cuda.get_device_capability() != (9, 0):
        parser.error("requires Hopper")
    manifest = {"model": MODEL, "revision": REVISION, "context": CONTEXT,
                "layers": list(LAYERS), "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__, "transformers": __version__, "cases": []}

    def save_manifest():
        path = args.output / "manifest.json"
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    current_case = None

    def attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        if attention_mask is not None or dropout:
            raise RuntimeError("expected unpadded batch-1 inference")
        single = query.size(-2) == 1
        if not single and key.size(-2) != query.size(-2):
            raise RuntimeError("unexpected multi-token decode")
        if single and module.layer_idx in LAYERS:
            path = args.output / f"{current_case}-layer{module.layer_idx:02d}.bf16.gz"
            write_trace(path, query, key, value)
            print(f"wrote {path.name} ({path.stat().st_size} bytes)", flush=True)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            result = scaled_dot_product_attention(
                query, key, value, is_causal=not single, scale=scaling, enable_gqa=True
            )
        return result.transpose(1, 2).contiguous(), None

    AttentionInterface.register("capture_llama_qkv", attention)
    print(f"loading {MODEL} at {REVISION}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="capture_llama_qkv", use_safetensors=True,
    ).eval()
    for current_case in CASES:
        start = time.monotonic()
        ids = prompt_tokens(tokenizer, current_case)
        print(f"prefill {current_case}: {len(ids)} tokens", flush=True)
        tokens = torch.tensor([ids], device="cuda")
        prefill = model(input_ids=tokens, use_cache=True, logits_to_keep=1)
        first = prefill.logits[:, -1:].argmax(-1)
        model(input_ids=first, past_key_values=prefill.past_key_values,
              use_cache=True, logits_to_keep=1)
        torch.cuda.synchronize()
        manifest["cases"].append({
            "name": current_case, "prefill_tokens": len(ids),
            "input_ids_sha256": hashlib.sha256(tokens.cpu().numpy().astype("<i8").tobytes()).hexdigest(),
            "decode_token_id": first.item(),
        })
        save_manifest()
        del prefill, tokens, first
        print(f"completed {current_case} in {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
