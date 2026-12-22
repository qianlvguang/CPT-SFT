"""Offline unittest suite for Mistral 5 Nano serving, eval & 4xB300 LoRA toolkit."""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
PATCH_DIR = REPO_ROOT / "inference" / "mistral5_nothink_site"
TRAIN_DIR = REPO_ROOT / "training" / "mistral5_nano"
for _p in (str(TOOLS_DIR), str(PATCH_DIR), str(TRAIN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import frozen_mxfp4_lora as mxfp4  # noqa: E402
import mistral5_client as mclient  # noqa: E402
import mistral5_eval_runner as eval_runner  # noqa: E402
import mistral5_probe_nothink as probe_nothink  # noqa: E402
import prepare_nothink_sft_data as prep  # noqa: E402
import vllm_nothink_patch as npatch  # noqa: E402


class _MockMistralHandler(BaseHTTPRequestHandler):
    requests_log: list[dict[str, Any]] = []
    reject_think_chunk: bool = False
    leak_on_raw_tag: bool = False

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, code: int, obj: dict[str, Any]) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        self.__class__.requests_log.append({"path": self.path, "body": body})

        if self.path == "/tokenize":
            self._send_json(200, {"tokens": [1, 2, 3, 25, 26]})
            return
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": "not found"})
            return

        msgs = body.get("messages") or []
        if body.get("reasoning_effort") == "none":
            self._send_json(400, {"error": "reasoning_effort='none' rejected"})
            return

        last_msg = msgs[-1] if msgs else {}
        if self.__class__.reject_think_chunk and last_msg.get("role") == "assistant":
            c = last_msg.get("content")
            if isinstance(c, list) and any(p.get("type") == "thinking" for p in c):
                self._send_json(400, {"error": "thinking chunk unsupported"})
                return

        has_image = any(
            isinstance(m.get("content"), list)
            and any(p.get("type") == "image_url" for p in m["content"])
            for m in msgs
        )
        is_prefill = last_msg.get("role") == "assistant"
        is_raw = is_prefill and isinstance(last_msg.get("content"), str) and "[THINK]" in last_msg["content"]

        if is_raw and self.__class__.leak_on_raw_tag:
            msg_out = {
                "role": "assistant",
                "content": "42",
                "reasoning_content": "still thinking because raw tag was literal text",
            }
            comp_toks = 30
        elif is_prefill:
            msg_out = {"role": "assistant", "content": "红色" if has_image else "该实体为 测试品牌。"}
            comp_toks = 8
        else:
            msg_out = {
                "role": "assistant",
                "content": "红色" if has_image else "该实体为 测试品牌。",
                "reasoning_content": "先检查图像与文本线索。",
            }
            comp_toks = 40

        self._send_json(
            200,
            {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": msg_out, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": comp_toks,
                    "completion_tokens_details": {
                        "reasoning_tokens": 20 if msg_out.get("reasoning_content") else 0
                    },
                },
            },
        )


def _start_mock_server() -> tuple[HTTPServer, str]:
    _MockMistralHandler.requests_log = []
    _MockMistralHandler.reject_think_chunk = False
    _MockMistralHandler.leak_on_raw_tag = False
    server = HTTPServer(("127.0.0.1", 0), _MockMistralHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/v1"


class TestMistral5NanoRelease(unittest.TestCase):
    def test_no_hardcoded_local_paths(self) -> None:
        targets = [
            REPO_ROOT / "inference" / "serve_mistral5_nano.sh",
            PATCH_DIR / "sitecustomize.py",
            PATCH_DIR / "vllm_nothink_patch.py",
            TOOLS_DIR / "mistral5_client.py",
            TOOLS_DIR / "mistral5_probe_nothink.py",
            TOOLS_DIR / "mistral5_eval_runner.py",
            TRAIN_DIR / "frozen_mxfp4_lora.py",
            TRAIN_DIR / "prepare_nothink_sft_data.py",
            TRAIN_DIR / "launch_4xb300_lora_sft.sh",
            TRAIN_DIR / "nemochonk_4xb300_lora_sft.yaml",
            TRAIN_DIR / "nemochonk_4xb300_lora_rl.yaml",
            REPO_ROOT / "docs" / "model_guide" / "mistral5_nano_4xb300_lora.md",
        ]
        for path in targets:
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("/Users/" + "nitro", text, msg=f"Hardcoded path in {path}")

    def test_client_payload_and_auto_fallback(self) -> None:
        msgs = mclient.build_messages("hi")
        payload = mclient.build_payload(
            msgs, model="mistral5-nano", mode="no_think", nothink_strategy="think_chunk_prefill"
        )
        self.assertNotIn("chat_template_kwargs", payload)
        self.assertTrue(payload["continue_final_message"])
        self.assertFalse(payload["add_generation_prompt"])

        server, base_url = _start_mock_server()
        _MockMistralHandler.reject_think_chunk = True
        try:
            client = mclient.Mistral5Client(base_url=base_url)
            r1 = client.call("q1", mode="no_think", nothink_strategy="auto")
            self.assertEqual(r1.strategy_used, "reasoning_content_prefill")
            self.assertFalse(r1.thinking_leaked)
        finally:
            server.shutdown()
            server.server_close()

    def test_vllm_nothink_patch_concurrent_isolation(self) -> None:
        class _FakeInner:
            def get_control_token(self, tok: str) -> int:
                return {"[THINK]": 25, "[/THINK]": 26}[tok]

        class _FakeMistralTokenizer:
            def __init__(self) -> None:
                self.mistral = SimpleNamespace(
                    instruct_tokenizer=SimpleNamespace(tokenizer=_FakeInner())
                )

            def apply_chat_template(self, messages: Any, **kwargs: Any) -> tuple[list[int], dict[str, str]]:
                return ([10, 11], {"image": "preserved"})

        class _FakeServingChat:
            def __init__(self, tok: _FakeMistralTokenizer) -> None:
                self.tok = tok

            async def _preprocess_chat(self, request: Any) -> tuple[list[int], dict[str, str]]:
                await asyncio.sleep(0.01)
                return self.tok.apply_chat_template(request.messages)

        npatch.patch_mistral_tokenizer_class(_FakeMistralTokenizer)
        npatch.patch_chat_serving_class(_FakeServingChat)
        serving = _FakeServingChat(_FakeMistralTokenizer())

        async def _run() -> tuple[Any, Any]:
            r_no = SimpleNamespace(
                messages=[{"role": "user", "content": "a"}],
                reasoning_effort="none",
                chat_template_kwargs={"enable_thinking": False},
            )
            r_low = SimpleNamespace(
                messages=[{"role": "user", "content": "b"}],
                reasoning_effort="low",
                chat_template_kwargs=None,
            )
            return await asyncio.gather(
                serving._preprocess_chat(r_no),
                serving._preprocess_chat(r_low),
            )

        out_no, out_low = asyncio.run(_run())
        self.assertEqual(out_no, ([10, 11, 25, 26], {"image": "preserved"}))
        self.assertEqual(out_low, ([10, 11], {"image": "preserved"}))

    def test_probe_and_eval_runner(self) -> None:
        server, base_url = _start_mock_server()
        _MockMistralHandler.leak_on_raw_tag = True
        try:
            with tempfile.TemporaryDirectory() as td:
                tdir = Path(td)
                out_json = tdir / "probe.json"
                self.assertEqual(
                    probe_nothink.main(["--api-base", base_url, "--json-out", str(out_json)]), 0
                )
                report = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertEqual(report["recommended_strategy"], "think_chunk_prefill")

                img = tdir / "red.png"
                img.write_bytes(probe_nothink.make_solid_png())
                ds = tdir / "eval.jsonl"
                ds.write_text(
                    json.dumps(
                        {
                            "qa_id": "q1",
                            "dimension": "entity_recognition",
                            "question": "识别品牌",
                            "expected_entity": "测试品牌",
                            "answerable": True,
                            "image_rel_path": "red.png",
                        },
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                out_dir = tdir / "eval_out"
                self.assertEqual(
                    eval_runner.main(
                        [
                            "--dataset", str(ds),
                            "--output-dir", str(out_dir),
                            "--api-base", base_url,
                            "--image-root", str(tdir),
                            "--modes", "no_think,effort_low",
                        ]
                    ),
                    0,
                )
                summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["modes"]["no_think"]["thinking_leak_count"], 0)
        finally:
            server.shutdown()
            server.server_close()

    def test_prepare_sft_mxfp4_and_shell_scripts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            img = tdir / "ok.png"
            img.write_bytes(probe_nothink.make_solid_png())
            raw = tdir / "raw.jsonl"
            raw.write_text(
                json.dumps(
                    {
                        "qa_id": "q0",
                        "dimension": "entity_recognition",
                        "question": "q",
                        "gold_answer": "a",
                        "image_rel_path": "ok.png",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            stats = prep.convert_dataset(
                raw, tdir / "sft.jsonl", image_root=tdir, validate_images=True
            )
            self.assertEqual(stats["total_written"], 1)
            self.assertEqual(stats["image_rows"], 1)

        exact = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0, 0.0] * 2
        packed, s_byte = mxfp4.quantize_mxfp4_block_py(exact)
        for orig, got in zip(exact, mxfp4.dequantize_mxfp4_block_py(packed, s_byte)):
            self.assertAlmostEqual(orig, got, places=5)

        serve_sh = str(REPO_ROOT / "inference" / "serve_mistral5_nano.sh")
        launch_sh = str(TRAIN_DIR / "launch_4xb300_lora_sft.sh")
        self.assertEqual(subprocess.run(["bash", "-n", serve_sh]).returncode, 0)
        self.assertEqual(subprocess.run(["bash", "-n", launch_sh]).returncode, 0)

        # launch_4xb300_lora_sft.sh must default to safe Dry-Run (no DRY_RUN=1 needed)
        res = subprocess.run(
            ["bash", launch_sh],
            env={"PATH": "/usr/bin:/bin", "HOME": "/tmp"},
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("torchrun", res.stdout)
        self.assertIn("--nproc-per-node=4", res.stdout)
        self.assertIn("nemochonk_4xb300_lora_sft.yaml", res.stdout)

        s_res = subprocess.run(
            ["bash", serve_sh],
            env={
                "PATH": "/usr/bin:/bin",
                "HOME": "/tmp",
                "DRY_RUN": "1",
                "ENABLE_LORA": "1",
                "ENABLE_NOTHINK_PATCH": "1",
                "ALLOW_RUNTIME_LORA_UPDATE": "1",
            },
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("mistral5_nothink_site", s_res.stdout)
        self.assertIn("--enable-lora", s_res.stdout)
        self.assertIn("VLLM_ALLOW_RUNTIME_LORA_UPDATING=True", s_res.stdout)


if __name__ == "__main__":
    unittest.main()
