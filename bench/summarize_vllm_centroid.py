"""Summarize the paired vLLM latency and answer records."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median


def normalize_answer(text):
    equivalents = {"eleven": "11", "seventeen": "17", "twenty": "20"}
    return " ".join(equivalents.get(word, word) for word in re.findall(r"[a-z0-9]+", text.casefold()))


def opening_match(row):
    first_sentence = re.split(r"[.!?]", row["first_line"], maxsplit=1)[0]
    return normalize_answer(first_sentence) == normalize_answer(row["expected"])


def summarize(rows):
    pairs = defaultdict(dict)
    for row in rows:
        arms = pairs[row["case"]]
        if row["mode"] in arms or row["prompt_tokens"] != 65536 or row["generated_tokens"] != 65:
            raise ValueError("invalid request record")
        arms[row["mode"]] = row
    if not pairs:
        raise ValueError("no measured requests")
    for arms in pairs.values():
        if set(arms) != {"dense", "centroid"}:
            raise ValueError("comparison requires both arms for every prompt")
        dense, sparse = arms["dense"], arms["centroid"]
        if dense["token_sha256"] != sparse["token_sha256"] or dense["expected"] != sparse["expected"]:
            raise ValueError("prompt pair does not match")
        if sparse["sparse_calls"] != 64 * 31 or sparse["decode_update_calls"] != 64 * 31:
            raise ValueError("sparse decode did not cover all measured steps and NVFP4 layers")
        if any(dense[key] for key in ("sparse_calls", "update_calls", "decode_update_calls")):
            raise ValueError("dense control unexpectedly ran the centroid path")

    result = {"prompts": len(pairs)}
    for mode in ("dense", "centroid"):
        arm = [pair[mode] for pair in pairs.values()]
        result[mode] = dict(
            median_tpot_ms=median(row["tpot_ms"] for row in arm),
            median_ttft_ms=median(row["ttft_ms"] for row in arm),
            first_line_exact_matches=sum(row["exact_match"] for row in arm),
            opening_answer_matches=sum(opening_match(row) for row in arm),
        )
    result["median_paired_tpot_change_percent"] = 100 * median(
        pair["centroid"]["tpot_ms"] / pair["dense"]["tpot_ms"] - 1 for pair in pairs.values()
    )
    result["per_prompt"] = {
        name: {
            mode: {"tpot_ms": row["tpot_ms"], "strict_match": row["exact_match"],
                   "opening_match": opening_match(row)}
            for mode, row in pair.items()
        }
        for name, pair in pairs.items()
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.records.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(json.dumps(summarize(rows), indent=2))


if __name__ == "__main__":
    main()
