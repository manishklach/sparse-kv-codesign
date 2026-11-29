"""Launch isolated benchmark arms and compare validated eager and graph TPOT."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import median


ARMS = (("dense", "eager"), ("centroid", "graph"), ("dense", "graph"), ("centroid", "eager"))


def summarize(folder):
    timings, hashes, conditions = {}, {}, set()
    for mode, execution in ARMS:
        path = folder / f"{mode}-{execution}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if len(rows) != 4 or [r["rep"] for r in rows] != list(range(4)):
            raise ValueError(f"incomplete repetitions in {path}")
        graph = execution == "graph"
        sparse = mode == "centroid"
        for r in rows:
            if (r["mode"], r["execution"], r["prompt_tokens"], r["generated_tokens"],
                r["validation_replays"]) != (mode, execution, 65536, 65, 64 if graph else 0):
                raise ValueError(f"unexpected benchmark conditions in {path}")
            if r["captured_layers"] != dict(decode=31*graph, update=31*(graph and sparse),
                                            sparse=31*(graph and sparse)):
                raise ValueError(f"capture coverage mismatch in {path}")
            if not math.isfinite(r["tpot_ms"]) or r["tpot_ms"] <= 0:
                raise ValueError(f"invalid TPOT in {path}")
            conditions.add(tuple(r[k] for k in ("token_sha256", "model", "revision", "gpu", "torch", "vllm")))
            if hashes.setdefault(mode, r["generated_sha256"]) != r["generated_sha256"]:
                raise ValueError(f"generated tokens differ for {mode}")
        timings[f"{mode}_{execution}"] = median(r["tpot_ms"] for r in rows)
    if len(conditions) != 1:
        raise ValueError("inputs or environments differ between arms")
    return dict(median_tpot_ms=timings, graph_dense_over_centroid=timings["dense_graph"]/timings["centroid_graph"],
                graph_speedup={m: timings[f"{m}_eager"]/timings[f"{m}_graph"] for m in hashes})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--calibration", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if not args.summarize_only:
        if args.calibration is None:
            parser.error("--calibration is required to prepare or run the arms")
        if not args.dry_run:
            args.calibration.resolve(strict=True)
            args.folder.mkdir(parents=True, exist_ok=True)
            if any(args.folder.iterdir()):
                parser.error("use an empty output directory for a fresh comparison")
        for mode, execution in ARMS:
            command = [sys.executable, str(Path(__file__).with_name("vllm_graph_arm.py")),
                       str(args.folder / f"{mode}-{execution}.jsonl"), "--mode", mode, "--execution",
                       execution, "--calibration", str(args.calibration)]
            if args.dry_run:
                print(json.dumps(command))
            else:
                subprocess.run(command, check=True)
    if not args.dry_run:
        print(json.dumps(summarize(args.folder), indent=2))


if __name__ == "__main__":
    main()
