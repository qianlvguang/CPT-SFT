"""训练参数优先级和评测分母回归。"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from training.cpt.launcher import build_cpt_plan, parse_args
from training.post.eval_caption_rl import evaluate_caption_predictions
from training.post.validate_post_dataset import validate_post_jsonl


class InputGuards(unittest.TestCase):
    def test_image_limit(self):
        params = ["--model", "fixture", "--dataset", "example.jsonl", "--lr-decay-style", "cosine"]
        with patch.dict(os.environ, {"IMAGE_MAX_TOKEN_NUM": "768"}):
            self.assertEqual(build_cpt_plan(parse_args(params))["env"]["IMAGE_MAX_TOKEN_NUM"], "768")
            override = params + ["--image-max-token-num", "512"]
            self.assertEqual(build_cpt_plan(parse_args(override))["env"]["IMAGE_MAX_TOKEN_NUM"], "512")
            with self.assertRaises(ValueError):
                build_cpt_plan(parse_args(params + ["--image-max-token-num", "0"]))

    def test_exact_prediction_coverage(self):
        with tempfile.TemporaryDirectory() as temp:
            gold, pred = Path(temp) / "gold.jsonl", Path(temp) / "pred.jsonl"
            gold.write_text(json.dumps({"sample_id": "a", "solution": "{}"}) + "\n")
            for values in ([], ["a", "a"], ["other"], ["a", "b"]):
                pred.write_text("".join(json.dumps({"sample_id": i, "completion": "{}"}) + "\n" for i in values))
                with self.subTest(ids=values), self.assertRaises(ValueError):
                    evaluate_caption_predictions([gold], pred)

    def test_multimodal_prompt_audit_and_image_check(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "images").mkdir()
            (root / "images" / "a.png").write_bytes(b"png_a")
            (root / "images" / "b.png").write_bytes(b"png_b")
            train_p = root / "sft_train.jsonl"
            val_p = root / "sft_val.jsonl"
            prompt = "<image>\n请核验图中是否包含已知 IP。"
            train_row = {
                "sample_id": "s1",
                "group_id": "g1",
                "images": ["images/a.png"],
                "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": "未见。"}],
            }
            val_row = {
                "sample_id": "s2",
                "group_id": "g2",
                "images": ["images/b.png"],
                "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": "未见。"}],
            }
            train_p.write_text(json.dumps(train_row) + "\n")
            val_p.write_text(json.dumps(val_row) + "\n")

            strict_res = validate_post_jsonl([train_p], mode="sft", val_paths=[val_p], prompt_audit_mode="strict")
            self.assertFalse(strict_res["ok"])
            self.assertEqual(strict_res["errors"][0]["code"], "prompt_leakage")

            mm_res = validate_post_jsonl(
                [train_p], mode="sft", val_paths=[val_p], prompt_audit_mode="multimodal", check_images=True
            )
            self.assertTrue(mm_res["ok"])
            self.assertEqual(mm_res["val"]["prompt_text_reuse"], 1)
            self.assertEqual(mm_res["val"]["prompt_image_overlap"], 0)

            val_dup_img = root / "sft_val_dup.jsonl"
            val_dup_img.write_text(json.dumps({**val_row, "group_id": "g1", "images": ["images/a.png"]}) + "\n")
            dup_res = validate_post_jsonl(
                [train_p], mode="sft", val_paths=[val_dup_img], prompt_audit_mode="multimodal", check_images=True
            )
            self.assertFalse(dup_res["ok"])
            self.assertTrue(any(e["code"] == "prompt_image_leakage" for e in dup_res["errors"]))

            val_missing = root / "sft_val_missing.jsonl"
            val_missing.write_text(json.dumps({**val_row, "images": ["images/missing.png"]}) + "\n")
            miss_res = validate_post_jsonl(
                [train_p], mode="sft", val_paths=[val_missing], prompt_audit_mode="multimodal", check_images=True
            )
            self.assertFalse(miss_res["ok"])
            self.assertTrue(any(e["code"] == "missing_image" for e in miss_res["errors"]))

    def test_post_multi_image_and_length_stats(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "post_mm.jsonl"
            rows = [
                {
                    "sample_id": "t0",
                    "channel": "general_text",
                    "messages": [{"role": "user", "content": "问题"}, {"role": "assistant", "content": "回答"}],
                },
                {
                    "sample_id": "t1",
                    "channel": "stage2_replay",
                    "images": ["a.png"],
                    "messages": [{"role": "user", "content": "<image>\n看图"}, {"role": "assistant", "content": "单图回答"}],
                },
                {
                    "sample_id": "t2",
                    "channel": "stage2_replay",
                    "images": ["a.png", "b.png", "c.png"],
                    "messages": [{"role": "user", "content": "<image><image><image>\n多图对比"}, {"role": "assistant", "content": "多图回答"}],
                },
            ]
            p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            res = validate_post_jsonl([p], mode="sft", max_length=1024, tok_per_image=512)
            self.assertTrue(res["ok"])
            self.assertEqual(res["train"]["rows_text_only"], 1)
            self.assertEqual(res["train"]["rows_single_image"], 1)
            self.assertEqual(res["train"]["rows_multi_image"], 1)
            self.assertEqual(res["train"]["max_images_per_row"], 3)
            self.assertEqual(res["train"]["rows_over_max_length"], 1)
            self.assertEqual(res["train"]["channel_ratios"]["stage2_replay"], round(2 / 3, 4))
            self.assertEqual(res["train"]["channel_ratios"]["general_text"], round(1 / 3, 4))
            self.assertTrue(any(w["code"] == "exceeds_max_length" for w in res["warnings"]))

