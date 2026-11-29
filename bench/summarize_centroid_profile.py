"""Summarize one-step Kineto traces and independently timed request pairs."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def timeline(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        events = json.load(stream)["traceEvents"]
    kernels = [e for e in events if e.get("cat") == "kernel" and e.get("ph") == "X"]
    if not kernels:
        raise ValueError(f"CUDA kernel trace missing in {path}")
    names = ("finalize_centroids", "score_centroids", "pick_centroids", "decode_nvfp4_kernel",
             "prep_q_rot_kernel", "merge_sink_pool_kernel", "store_fp4_kernel")
    counts, durations = defaultdict(int), defaultdict(float)
    activity = kernels + [e for e in events if e.get("ph") == "X"
                          and e.get("cat") in ("gpu_memcpy", "gpu_memset")]
    intervals = sorted((e["ts"], e["ts"] + e["dur"]) for e in activity)
    start = end = intervals[0][0]
    busy = 0
    for a, b in intervals:
        busy += max(0, b - max(a, end))
        end = max(end, b)
    for e in kernels:
        group = next((name for name in names if name in e["name"]), "other")
        counts[group] += 1
        durations[group] += e["dur"]
    launches = [e for e in events if e.get("cat") in ("cuda_runtime", "cuda_driver")
                and "LaunchKernel" in e["name"] and e.get("ph") == "X"]
    return dict(kernels=len(kernels), gpu_span_us=end-start, gpu_busy_us=busy,
                gpu_gap_us=end-start-busy, kernel_counts=dict(counts),
                kernel_time_us=dict(durations), host_launch_events=len(launches),
                host_launch_duration_sum_us=sum(e["dur"] for e in launches))


def summarize(folder):
    rows = [json.loads(s) for s in (folder / "profile.jsonl").read_text().splitlines()]
    modes = ("dense", "precomputed", "precomputed_updates", "online")
    values = {m: {r["rep"]: r["tpot_ms"] for r in rows
                  if r["mode"] == m and not r["traced"]} for m in modes}
    if any(set(v) != set(range(4)) for v in values.values()):
        raise ValueError("incomplete matched repetitions")
    diffs = {}
    for a, b in zip(modes, modes[1:]):
        diffs[f"{b}_minus_{a}"] = [1000*(values[b][i]-values[a][i]) for i in range(4)]
    files = sorted(folder.glob("*-*.json.gz"))
    if len(files) != 6:
        raise ValueError("expected six one-step CUDA traces")
    return dict(median_tpot_ms={m: median(v.values()) for m,v in values.items()},
                paired_delta_us=diffs, timeline={p.name: timeline(p) for p in files})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(summarize(parser.parse_args().folder), indent=2))
