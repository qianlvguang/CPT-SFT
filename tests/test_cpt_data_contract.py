#!/usr/bin/env python3
"""Unit tests for Stage 1 CPT data contract & validator."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.cpt.validate_dataset import validate_cpt_jsonl


class TestCPTDataContract(unittest.TestCase):
    def test_examples_pass(self) -> None:
        res = validate_cpt_jsonl([
            REPO_ROOT / "schema/examples/cpt_text_example.jsonl",
            REPO_ROOT / "schema/examples/cpt_multimodal_example.jsonl",
        ])
        self.assertTrue(res["ok"])
        self.assertEqual(res["train"]["rows_total"], 4)

    def test_rejects_bad_rows_and_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_train = Path(td) / "train.jsonl"
            p_val = Path(td) / "val.jsonl"
            p_train.write_text(
                "\n".join([
                    json.dumps({"sample_id": "s1", "group_id": "g1", "messages": [{"role": "user", "content": "hi"}]}),
                    json.dumps({"sample_id": "s2", "group_id": "g2", "images": ["a.svg"], "messages": [{"role": "assistant", "content": "<image> <think>x</think>"}]}),
                ]) + "\n",
                encoding="utf-8",
            )
            p_val.write_text(
                json.dumps({"sample_id": "s2", "group_id": "g2", "messages": [{"role": "assistant", "content": "ok"}]}) + "\n",
                encoding="utf-8",
            )
            res = validate_cpt_jsonl([p_train], val_paths=[p_val])
            self.assertFalse(res["ok"])
            codes = {e["code"] for e in res["errors"]}
            self.assertIn("invalid_role", codes)
            self.assertIn("svg_forbidden", codes)
            self.assertIn("forbidden_control_token", codes)
            self.assertIn("group_id_leakage", codes)


if __name__ == "__main__":
    unittest.main()
