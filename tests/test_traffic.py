import json
import unittest
from pathlib import Path

from sim.traffic import estimate


class TrafficTest(unittest.TestCase):
    def setUp(self):
        self.trace = {
            "schema_version": 1,
            "page_count": 4,
            "selected_page_ids": [1, 3],
            "weight_read_bytes": 100,
            "fp8_page_bytes": 20,
            "nvfp4_page_bytes": 12,
            "metadata_bytes_per_page": 3,
        }

    def test_charges_weights_payload_and_metadata(self):
        result = estimate(self.trace)
        self.assertEqual(
            result["total_read_bytes"],
            {"dense_fp8": 180, "dense_nvfp4": 148, "sparse_nvfp4": 136},
        )
        self.assertAlmostEqual(result["dense_fp8_to_sparse_nvfp4_byte_ratio"], 180 / 136)

    def test_rejects_invalid_page_lists(self):
        for pages in ([1, 1], [-1], [4], [True], None):
            with self.subTest(pages=pages), self.assertRaises(ValueError):
                estimate(dict(self.trace, selected_page_ids=pages))

    def test_empty_selection_and_zero_reads(self):
        trace = dict(self.trace, selected_page_ids=[], weight_read_bytes=0,
                     metadata_bytes_per_page=0)
        result = estimate(trace)
        self.assertEqual(result["total_read_bytes"]["sparse_nvfp4"], 0)
        self.assertIsNone(result["dense_fp8_to_sparse_nvfp4_byte_ratio"])

    def test_synthetic_fixture(self):
        path = Path(__file__).resolve().parents[1] / "traces" / "synthetic_64k.json"
        result = estimate(json.loads(path.read_text(encoding="utf-8")))
        self.assertEqual(result["selected_pages"], 102)
        self.assertEqual(result["total_read_bytes"]["dense_fp8"], 12_294_967_296)
        self.assertEqual(result["sparse_metadata_read_bytes"], 134_217_728)
