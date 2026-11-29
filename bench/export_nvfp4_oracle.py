"""Rebuild the H200 NVFP4 cache recipe on CPU and export lossless decoded rows."""

import argparse
import gzip
from pathlib import Path

import torch

from kv4.formats import (
    E2M1_MAX,
    E4M3_MAX,
    FORMATS,
    QTensor,
    dequantize,
    e2m1_encode,
    pack_nibbles,
    quantize,
    rotate,
)

DIM = 128
GROUPS = 8
QUERIES = 4
CONTEXT = 65536
SINKS = 4
CHUNK = 2048
TINY = torch.finfo(torch.float32).tiny


def groups(path):
    def block(stream, words):
        data = bytearray(stream.read(words * 2))
        if len(data) != words * 2:
            raise ValueError("short BF16 capture")
        return torch.frombuffer(data, dtype=torch.bfloat16)

    with gzip.open(path, "rb") as stream:
        for _ in range(GROUPS):
            q = block(stream, QUERIES * DIM).reshape(QUERIES, DIM)
            k, v = block(stream, CONTEXT * 2 * DIM).reshape(CONTEXT, 2, DIM).unbind(dim=1)
            yield q, k, v
        if stream.read(1):
            raise ValueError("trailing BF16 capture data")


def center_keys(k):
    return (k.float() - k[:512].float().mean(dim=0)).to(torch.bfloat16)


def prepare_query(q):
    # Same float32 butterfly order, scale, and final FP16 rounding as prep_q_rot.
    x = q.float()
    for stride in (1, 2, 4, 8, 16, 32, 64):
        pair = x.reshape(QUERIES, -1, 2, stride)
        low, high = pair.unbind(dim=2)
        x = torch.stack([low + high, low - high], dim=2).reshape_as(x)
    return (x * (DIM ** -0.5)).half().float()


def encode(rows, fmt, tensor_scale):
    # Match kv4.formats.quantize with the global scale calibrated across all heads.
    blocks = rows.float().reshape(-1, DIM // 16, 16)
    maximum = blocks.abs().amax(dim=-1)
    half_scales = (maximum / E2M1_MAX / tensor_scale).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn)
    scales = half_scales.float() * tensor_scale
    codes = e2m1_encode(blocks / scales.clamp(min=TINY)[..., None])
    return QTensor(FORMATS[fmt], pack_nibbles(codes.flatten(-2)),
                   half_scales.view(torch.uint8), tensor_scale)


def validate_encoder():
    rows = torch.randn(65, DIM, generator=torch.Generator().manual_seed(4)).to(torch.bfloat16)
    for mode in ("nvfp4", "nvfp4_h"):
        reference = quantize(rows, mode)
        prepared = rotate(rows.float(), FORMATS[mode].hadamard)
        for start, chunk in enumerate(prepared.split(17)):
            actual = encode(chunk, mode, reference.tensor_scale)
            section = slice(start * 17, start * 17 + chunk.size(0))
            if not (torch.equal(actual.data, reference.data[section])
                    and torch.equal(actual.scales, reference.scales[section])):
                raise AssertionError(f"CPU encoder differs from upstream {mode}")


def export(source, output):
    k_max = v_max = 0.0
    for _, k, v in groups(source):
        for rows in center_keys(k).split(CHUNK):
            k_max = max(k_max, rotate(rows.float(), DIM).abs().amax().item())
        v_max = max(v_max, v.float().abs().amax().item())
    k_scale = max(k_max / (E2M1_MAX * E4M3_MAX), TINY)
    v_scale = max(v_max / (E2M1_MAX * E4M3_MAX), TINY)

    def write(stream, tensor):
        tensor.contiguous().numpy().astype("<f4", copy=False).tofile(stream)

    temporary = output.with_suffix(".partial")
    with temporary.open("wb") as stream:
        for q, k, v in groups(source):
            k = center_keys(k)
            write(stream, prepare_query(q))
            write(stream, q.float())
            write(stream, torch.stack([k[:SINKS].float(), v[:SINKS].float()], dim=1))
            for k_chunk, v_chunk in zip(k[SINKS:].split(CHUNK), v[SINKS:].split(CHUNK)):
                encoded_k = encode(rotate(k_chunk.float(), DIM), "nvfp4_h", k_scale)
                encoded_v = encode(v_chunk, "nvfp4", v_scale)
                key = dequantize(encoded_k, rotate_back=False)
                value = dequantize(encoded_v, rotate_back=False)
                write(stream, torch.stack([key, value], dim=1))
    temporary.replace(output)
    print(f"{source.name}: K scale {k_scale:.10g}, V scale {v_scale:.10g}; wrote {output.stat().st_size} bytes",
          flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    validate_encoder()
    export(args.capture, args.output)


if __name__ == "__main__":
    main()
