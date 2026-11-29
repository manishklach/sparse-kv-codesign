"""Account for modeled read traffic in one batch-1 decode step."""

import argparse
import json
from pathlib import Path


def read_integer(trace: dict, field: str, minimum: int) -> int:
    value = trace.get(field)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def estimate(trace: dict) -> dict:
    if not isinstance(trace, dict) or read_integer(trace, "schema_version", 1) != 1:
        raise ValueError("expected a version 1 trace object")

    page_count = read_integer(trace, "page_count", 1)
    weight_bytes = read_integer(trace, "weight_read_bytes", 0)
    fp8_page_bytes = read_integer(trace, "fp8_page_bytes", 1)
    nvfp4_page_bytes = read_integer(trace, "nvfp4_page_bytes", 1)
    metadata_page_bytes = read_integer(trace, "metadata_bytes_per_page", 0)
    pages = trace.get("selected_page_ids")
    if not isinstance(pages, list) or any(
        type(page) is not int or not 0 <= page < page_count for page in pages
    ):
        raise ValueError("selected_page_ids must contain valid integer page IDs")
    if len(set(pages)) != len(pages):
        raise ValueError("selected_page_ids must be unique")

    dense_fp8 = weight_bytes + page_count * fp8_page_bytes
    dense_nvfp4 = weight_bytes + page_count * nvfp4_page_bytes
    sparse_payload = len(pages) * nvfp4_page_bytes
    sparse_metadata = page_count * metadata_page_bytes
    sparse_nvfp4 = weight_bytes + sparse_payload + sparse_metadata
    return {
        "page_count": page_count,
        "selected_pages": len(pages),
        "weight_read_bytes": weight_bytes,
        "sparse_payload_read_bytes": sparse_payload,
        "sparse_metadata_read_bytes": sparse_metadata,
        "total_read_bytes": {
            "dense_fp8": dense_fp8,
            "dense_nvfp4": dense_nvfp4,
            "sparse_nvfp4": sparse_nvfp4,
        },
        "dense_fp8_to_sparse_nvfp4_byte_ratio": (
            dense_fp8 / sparse_nvfp4 if sparse_nvfp4 else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    try:
        trace = json.loads(args.trace.read_text(encoding="utf-8"))
        result = estimate(trace)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
