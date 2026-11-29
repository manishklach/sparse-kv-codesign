"""Experimental batch-1 centroid decode backend for the pinned kv4-hopper plugin."""

from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from kv4_vllm.backend import KV4UltraQuantBackend, KV4UltraQuantImpl

enabled = False
maintain_metadata = True
graph_plan = False
plan_override = None
stats = {"sparse_calls": 0, "update_calls": 0, "decode_update_calls": 0}


@lru_cache(maxsize=1)
def extension():
    source = Path(__file__).resolve().parents[1] / "cuda" / "quest_pages.cu"
    return load("kv4_quest_pages", [str(source)],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])


class CentroidImpl(KV4UltraQuantImpl):
    """Physical-page metadata with the upstream NVFP4 write and sink merge."""

    _centroids = None
    _centroid_pool_address = None

    def _store_kv(self, key, value, kv_cache, slot_mapping, layer):
        super()._store_kv(key, value, kv_cache, slot_mapping, layer)
        if not enabled or not maintain_metadata:
            return
        if not self._kv4_nv or self._kv4_k8 or self._kv4_c2 or self.num_kv_heads != 8:
            raise RuntimeError("centroids require the standard 8-head NVFP4 format")
        pages = self._kv4_pages(kv_cache)
        if self._centroid_pool_address != pages.data_ptr():
            self._centroids = torch.empty((pages.size(0), 8, 128), device=pages.device, dtype=torch.float16)
            self._centroid_pool_address = pages.data_ptr()
        kword, kbits, _, _, kspos, _ = self._kv4_store.tabs
        extension().update_centroids(pages, slot_mapping.long().contiguous(), kword, kbits,
                                     kspos, self._kv4_store.ts_k, self._centroids)
        stats["update_calls"] += 1
        stats["decode_update_calls"] += slot_mapping.numel() == 1

    def _decode_attention(self, query, kv_cache, attn_metadata, Pi, centroids, PiT=None, layer=None):
        length = attn_metadata.max_seq_len
        if not enabled or query.shape != (1, 32, 128) or (not graph_plan and not 2561 <= length <= 65600):
            return super()._decode_attention(query, kv_cache, attn_metadata, Pi, centroids, PiT, layer)
        from kv4.cuda import decode_fp4, merge

        if not self._kv4_sinks or (self._centroids is None and plan_override is None):
            raise RuntimeError("centroid decode requires BF16 sinks and online page metadata")
        pages = self._kv4_pages(kv_cache)
        source = attn_metadata.block_table
        qh = merge.prep_q_rot(query, 8, True)
        if graph_plan:
            blocks, lengths = extension().graph_centroid_plan(self._centroids, qh, source, attn_metadata.seq_lens)
        elif plan_override is None:
            blocks, lengths = extension().online_centroid_plan(self._centroids, qh, source, length)
        else:
            blocks, lengths = plan_override(self, qh, source, length)
        splits = 8
        partial, softmax = decode_fp4.ext().decode_fp4_paged(
            pages.view(-1, 1, 9216), blocks, lengths, qh.view(8, 1, 8, 128),
            *self._kv4_args, splits, False,
        )
        store = self._kv4_store
        stats["sparse_calls"] += 1
        return merge.ext().merge_sink_pool(
            partial.view(1, 8, splits, 4, 128), softmax.view(1, 8, splits, 4, 2),
            query.to(torch.bfloat16).contiguous(), qh, source, self._smap, self._owner_arg,
            self._sk, self._sv, self._k4, self._v4, 4, self.scale * 1.4426950408889634,
            store.ts_k, store.ts_v, merge.P_SHIFT,
        ).to(query.dtype)


def install():
    # The benchmark keeps the engine in-process so one loaded model can run
    # both arms in alternating order. Prefix caching is disabled by the driver.
    KV4UltraQuantBackend.get_impl_cls = staticmethod(lambda: CentroidImpl)
