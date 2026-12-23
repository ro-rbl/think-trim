"""Unit tests for think-trim (100% offline, stdlib only)."""

from __future__ import annotations

import io
import json
import os
import shutil
import unittest
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from think_trim.analyzer import (
    analyze_records,
    analyze_trace,
    compute_recommendation,
    estimate_tokens,
    percentile,
    split_steps,
)
from think_trim.capture import (
    DEFAULT_OLLAMA_HOST,
    capture_prompts,
    load_prompts_file,
    resolve_ollama_host,
)
from think_trim.cli import main
from think_trim.loaders import (
    extract_think_blocks,
    load_file,
    load_json_obj,
    load_paths,
    load_text,
)
from think_trim.models import TraceRecord
from think_trim.report import format_terminal, render_html, render_json, render_svg


def _make_scratch_base() -> Path:
    env_dir = os.environ.get("THINK_TRIM_TEST_DIR")
    if env_dir:
        base = Path(env_dir)
    else:
        base = Path(__file__).resolve().parent / ".test_scratch"
    base.mkdir(parents=True, exist_ok=True)
    return base


class ScratchDirMixin:
    """Provides a per-test scratch directory without touching /tmp."""

    def setUp(self) -> None:
        super().setUp()  # type: ignore[misc]
        self._base = _make_scratch_base()
        safe_name = self.id().replace(".", "_")  # type: ignore[attr-defined]
        self.scratch = self._base / safe_name
        if self.scratch.exists():
            shutil.rmtree(self.scratch)
        self.scratch.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if self.scratch.exists():
            shutil.rmtree(self.scratch, ignore_errors=True)
        super().tearDown()  # type: ignore[misc]


class FakeHTTPResponse:
    def __init__(self, payload: dict | str) -> None:
        raw = json.dumps(payload) if isinstance(payload, dict) else payload
        self._data = raw.encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class LoaderTests(ScratchDirMixin, unittest.TestCase):
    def test_extract_think_blocks_closed_multiple_and_unclosed(self) -> None:
        t, c, unclosed = extract_think_blocks("<think>step 1</think>\nFinal answer.")
        self.assertEqual(t, "step 1")
        self.assertEqual(c, "Final answer.")
        self.assertFalse(unclosed)

        t2, c2, unclosed2 = extract_think_blocks("<THINK>a</THINK> mid <think>b</think> end")
        self.assertEqual(t2, "a\n\nb")
        self.assertEqual(c2, "mid  end")
        self.assertFalse(unclosed2)

        t3, c3, unclosed3 = extract_think_blocks("<think>started thinking and got cut off")
        self.assertEqual(t3, "started thinking and got cut off")
        self.assertEqual(c3, "")
        self.assertTrue(unclosed3)

    def test_load_ollama_and_sleep_scale_jsonl(self) -> None:
        path = self.scratch / "ollama.jsonl"
        lines = [
            json.dumps(
                {
                    "task_id": "t1",
                    "model": "qwen3:8b",
                    "done_reason": "stop",
                    "eval_count": 200,
                    "passed": True,
                    "message": {"thinking": "Reason A", "content": "Answer A"},
                }
            ),
            "",
            "{corrupt json line",
            json.dumps(
                {
                    "id": "t2",
                    "model": "deepseek-r1:8b",
                    "done_reason": "length",
                    "thinking": "Top-level thinking",
                    "content": "",
                }
            ),
        ]
        path.write_text("\n".join(lines), encoding="utf-8")

        warnings: list[str] = []
        records = load_file(path, warnings=warnings)
        self.assertEqual(len(records), 2)
        self.assertEqual(len(warnings), 1)
        self.assertIn("malformed JSON", warnings[0])

        self.assertEqual(records[0].trace_id, "t1")
        self.assertEqual(records[0].thinking, "Reason A")
        self.assertEqual(records[0].content, "Answer A")
        self.assertEqual(records[0].eval_count, 200)
        self.assertTrue(records[0].passed)

        self.assertEqual(records[1].trace_id, "t2")
        self.assertEqual(records[1].thinking, "Top-level thinking")
        self.assertEqual(records[1].done_reason, "length")

    def test_load_generic_json_variants(self) -> None:
        # Single object with reasoning
        recs = load_json_obj({"reasoning": "Step X", "content": "Done", "name": "obj1"})
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].trace_id, "obj1")
        self.assertEqual(recs[0].thinking, "Step X")

        # List of objects with <think> inside content/text
        recs2 = load_json_obj(
            [
                {"content": "<think>Inside tag</think>Out"},
                {"text": "<think>Unclosed tag"},
            ],
            source="batch.json",
        )
        self.assertEqual(len(recs2), 2)
        self.assertEqual(recs2[0].thinking, "Inside tag")
        self.assertEqual(recs2[0].content, "Out")
        self.assertTrue(recs2[1].metadata.get("unclosed_think"))

        # Wrapped dict under "records"
        recs3 = load_json_obj({"records": [{"reasoning_content": "R", "answer": "A", "success": False}]})
        self.assertEqual(len(recs3), 1)
        self.assertEqual(recs3[0].thinking, "R")
        self.assertEqual(recs3[0].content, "A")
        self.assertFalse(recs3[0].passed)

    def test_load_markdown_and_raw_text(self) -> None:
        md = self.scratch / "trace.md"
        md.write_text("# Run\n<think>\nFirst step.\n</think>\nResult is 42.\n", encoding="utf-8")
        recs = load_file(md)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].thinking, "First step.")
        self.assertIn("Result is 42.", recs[0].content)

        plain = self.scratch / "plain.txt"
        plain.write_text("Just raw thinking without tags.", encoding="utf-8")
        warnings: list[str] = []
        self.assertEqual(load_file(plain, raw=False, warnings=warnings), [])
        self.assertEqual(len(warnings), 1)

        raw_recs = load_file(plain, raw=True)
        self.assertEqual(len(raw_recs), 1)
        self.assertEqual(raw_recs[0].thinking, "Just raw thinking without tags.")
        self.assertEqual(raw_recs[0].content, "")

        # Empty text
        self.assertEqual(load_text("   "), [])

    def test_load_directory_and_missing_path(self) -> None:
        sub = self.scratch / "nested"
        sub.mkdir()
        (sub / "a.jsonl").write_text('{"thinking": "a", "content": "1"}\n', encoding="utf-8")
        (sub / "b.md").write_text("<think>b</think>2", encoding="utf-8")
        (sub / "ignore.bin").write_text("nope", encoding="utf-8")

        recs = load_paths([self.scratch])
        self.assertEqual([r.thinking for r in recs], ["a", "b"])

        with self.assertRaises(FileNotFoundError):
            load_paths([self.scratch / "does_not_exist.jsonl"])


class AnalyzerTests(unittest.TestCase):
    def test_split_steps_handles_paragraphs_bullets_sentences_and_code(self) -> None:
        text = (
            "First paragraph.\n\n"
            "- Bullet one\n"
            "- Bullet two\n\n"
            "Pi is approximately 3.14 in everyday math, e.g. for circles. "
            "This second sentence makes the paragraph exceed the sentence splitting threshold clearly.\n\n"
            "```python\ndef f(x):\n    return x + 1\n```"
        )
        steps = split_steps(text)
        self.assertEqual(len(steps), 6)
        self.assertTrue(steps[0].startswith("First"))
        self.assertEqual(steps[1], "- Bullet one")
        self.assertEqual(steps[2], "- Bullet two")
        self.assertIn("3.14", steps[3])
        self.assertIn("e.g.", steps[3])
        self.assertTrue(steps[4].startswith("This second sentence"))
        self.assertTrue(steps[5].startswith("```python"))

    def test_token_estimation_and_eval_count_scaling_invariant(self) -> None:
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens("abcd"), 1)
        self.assertEqual(estimate_tokens("a" * 40), 10)

        rec = TraceRecord(
            trace_id="scaled",
            thinking="Alpha beta gamma.\n\nDelta epsilon zeta.\n\nEta theta iota.",
            content="Final answer here.",
            eval_count=123,
        )
        rep = analyze_trace(rec)
        self.assertEqual(rep.token_source, "eval_count")
        self.assertEqual(rep.total_thinking_tokens + rep.estimated_answer_tokens, 123)
        self.assertEqual(sum(s.tokens for s in rep.steps), rep.total_thinking_tokens)
        self.assertEqual(
            rep.useful_tokens + rep.hedge_tokens + rep.loop_tokens + rep.tail_tokens,
            rep.total_thinking_tokens,
        )

    def test_classifications_loop_hedge_tail_and_truncation(self) -> None:
        # Loop detection (exact & near-duplicate)
        loop_rec = TraceRecord(
            trace_id="loop",
            thinking=(
                "A LEFT JOIN keeps every row from customers and fills NULL for unmatched orders.\n\n"
                "A LEFT JOIN keeps every row from customers and fills NULL for unmatched orders.\n\n"
                "LEFT JOIN keeps every row from customers and outputs NULL for unmatched orders."
            ),
            content="Use LEFT JOIN.",
        )
        loop_rep = analyze_trace(loop_rec)
        self.assertEqual(loop_rep.steps[0].category, "useful")
        self.assertEqual(loop_rep.steps[1].category, "loop")
        self.assertEqual(loop_rep.steps[2].category, "loop")
        self.assertGreater(loop_rep.loop_tokens, 0)

        # Hedge detection
        hedge_rec = TraceRecord(
            trace_id="hedge",
            thinking=(
                "Start by summing 2 and 3 to obtain 5.\n\n"
                "Wait, let me double check whether 2 plus 3 is really 5.\n\n"
                "Hmm, on second thought let me verify addition.\n\n"
                "Actually, hold on, could I be wrong?"
            ),
            content="The sum is 5.",
        )
        hedge_rep = analyze_trace(hedge_rec)
        self.assertEqual([s.category for s in hedge_rep.steps], ["useful", "hedge", "hedge", "hedge"])
        self.assertGreater(hedge_rep.waste_pct, 60.0)

        # Tail detection (and guard against early wrong numeric answer)
        tail_rec = TraceRecord(
            trace_id="tail",
            thinking=(
                "First compute 2 + 2 = 4.\n\n"
                "So the answer is 4.\n\n"
                "Multiply 4 by 10 to get 40.\n\n"
                "Therefore the final answer is 40.\n\n"
                "Everything looks tidy and clearly formatted.\n\n"
                "I will present the concise result shortly."
            ),
            content="The answer is 40.",
        )
        tail_rep = analyze_trace(tail_rec)
        self.assertEqual(tail_rep.convergence_step, 3)
        self.assertEqual(tail_rep.steps[4].category, "tail")
        self.assertEqual(tail_rep.steps[5].category, "tail")
        self.assertLess(tail_rep.tokens_to_convergence, tail_rep.total_thinking_tokens)

        # Truncation flags
        trunc_len = analyze_trace(TraceRecord("t1", "thinking", "ans", done_reason="length"))
        self.assertTrue(trunc_len.truncated)

        trunc_empty = analyze_trace(TraceRecord("t2", "thinking", ""))
        self.assertTrue(trunc_empty.truncated)

        trunc_unclosed = analyze_trace(
            TraceRecord("t3", "thinking", "prefix", metadata={"unclosed_think": True})
        )
        self.assertTrue(trunc_unclosed.truncated)

        ok_trace = analyze_trace(TraceRecord("t4", "thinking", "ans", done_reason="stop"))
        self.assertFalse(ok_trace.truncated)

    def test_percentiles_and_num_predict_recommendation(self) -> None:
        self.assertEqual(percentile([], 50), 0.0)
        self.assertEqual(percentile([42], 90), 42.0)
        self.assertAlmostEqual(percentile([10, 20, 30, 40], 50), 25.0)
        self.assertAlmostEqual(percentile([10, 20, 30, 40], 75), 32.5)

        empty_rec = compute_recommendation([])
        self.assertEqual(empty_rec.sample_size, 0)
        self.assertEqual(empty_rec.p75, 0)

        records = [
            TraceRecord(f"r{i}", "Step one.\n\nTherefore the answer is ok.\n\n" + ("Extra fluff.\n\n" * i), "ok")
            for i in range(1, 6)
        ]
        agg = analyze_records(records, safety_buffer=20)
        rec = agg.recommendation
        self.assertEqual(rec.sample_size, 5)
        self.assertEqual(rec.safety_buffer, 20)
        self.assertLessEqual(rec.p50, rec.p75)
        self.assertLessEqual(rec.p75, rec.p90)
        self.assertGreaterEqual(rec.savings_pct_p50, rec.savings_pct_p75)
        self.assertGreaterEqual(rec.savings_pct_p75, rec.savings_pct_p90)
        self.assertGreaterEqual(rec.savings_pct_p90, 0.0)


class ReportAndCLITests(ScratchDirMixin, unittest.TestCase):
    def test_reports_escape_special_chars_and_are_valid(self) -> None:
        rec = TraceRecord(
            trace_id='xss_<script>&"1"',
            model="test-model",
            thinking="Compute value < 10 & check.\n\nTherefore the answer is 7.\n\nExtra <tag> tail.",
            content="Answer is 7.",
            passed=True,
        )
        agg = analyze_records([rec])

        term = format_terminal(agg)
        self.assertIn("think-trim", term)
        self.assertIn("Breakdown  [", term)
        self.assertIn("Recommended num_predict", term)

        svg = render_svg(agg)
        root = ET.fromstring(svg)  # Must be well-formed XML
        self.assertTrue(root.tag.endswith("svg"))
        self.assertIn("ALL TRACES", svg)
        self.assertNotIn("<script>", svg)

        html_doc = render_html(agg)
        self.assertIn("<!DOCTYPE html>", html_doc)
        self.assertIn("<svg", html_doc)
        self.assertIn("step-useful", html_doc)
        self.assertIn("step-tail", html_doc)
        self.assertIn("CONVERGED HERE", html_doc)
        self.assertNotIn("<script>", html_doc)

        parsed = json.loads(render_json(agg))
        self.assertEqual(parsed["trace_count"], 1)
        self.assertIn("recommendation", parsed)
        self.assertEqual(len(parsed["traces"]), 1)

    def test_cli_demo_and_analyze(self) -> None:
        svg_path = self.scratch / "chart.svg"
        html_path = self.scratch / "report.html"
        json_path = self.scratch / "report.json"

        buf_out, buf_err = io.StringIO(), io.StringIO()
        with redirect_stdout(buf_out), redirect_stderr(buf_err):
            rc = main(["demo", "--svg", str(svg_path), "--html", str(html_path), "--out-json", str(json_path)])
        self.assertEqual(rc, 0)
        self.assertTrue(svg_path.exists())
        self.assertTrue(html_path.exists())
        self.assertTrue(json_path.exists())
        self.assertIn("think-trim", buf_out.getvalue())

        # Demo with --json to stdout
        buf_out2 = io.StringIO()
        with redirect_stdout(buf_out2):
            rc2 = main(["demo", "--json"])
        self.assertEqual(rc2, 0)
        data = json.loads(buf_out2.getvalue())
        self.assertGreaterEqual(data["trace_count"], 5)
        self.assertEqual(data["truncated_count"], 1)

        # Missing file returns non-zero
        buf_err3 = io.StringIO()
        with redirect_stderr(buf_err3):
            rc3 = main(["analyze", str(self.scratch / "missing.jsonl")])
        self.assertEqual(rc3, 1)
        self.assertIn("error:", buf_err3.getvalue())

        # Analyze raw file
        raw_file = self.scratch / "raw.txt"
        raw_file.write_text("Step one.\n\nWait, let me double check step one.", encoding="utf-8")
        buf_out4 = io.StringIO()
        with redirect_stdout(buf_out4):
            rc4 = main(["analyze", str(raw_file), "--raw", "--json"])
        self.assertEqual(rc4, 0)
        raw_data = json.loads(buf_out4.getvalue())
        self.assertEqual(raw_data["trace_count"], 1)


class CaptureTests(ScratchDirMixin, unittest.TestCase):
    def test_resolve_ollama_host(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_ollama_host(), DEFAULT_OLLAMA_HOST)
        with mock.patch.dict(os.environ, {"OLLAMA_HOST": "http://10.0.0.5:9999/"}, clear=True):
            self.assertEqual(resolve_ollama_host(), "http://10.0.0.5:9999")
        self.assertEqual(resolve_ollama_host("127.0.0.1:22434"), "http://127.0.0.1:22434")

    def test_load_prompts_file_formats(self) -> None:
        txt = self.scratch / "p.txt"
        txt.write_text("# comment\nFirst prompt\n\nSecond prompt\n", encoding="utf-8")
        self.assertEqual(len(load_prompts_file(txt)), 2)

        js = self.scratch / "p.json"
        js.write_text(json.dumps(["One", {"id": "custom", "prompt": "Two"}]), encoding="utf-8")
        res = load_prompts_file(js)
        self.assertEqual(res[0]["task_id"], "prompt_1")
        self.assertEqual(res[1]["task_id"], "custom")

        jl = self.scratch / "p.jsonl"
        jl.write_text('{"task_id": "a", "question": "Q1"}\n"Q2"\n', encoding="utf-8")
        res_jl = load_prompts_file(jl)
        self.assertEqual([r["prompt"] for r in res_jl], ["Q1", "Q2"])

    def test_capture_mocked_with_think_400_retry(self) -> None:
        seen_requests: list[tuple[str, dict, float]] = []

        def fake_opener(req: urllib.request.Request, timeout: float) -> FakeHTTPResponse:
            assert req.data is not None
            body = json.loads(req.data.decode("utf-8"))
            seen_requests.append((req.full_url, body, timeout))
            if body.get("think") is True:
                raise urllib.error.HTTPError(
                    req.full_url,
                    400,
                    "Bad Request",
                    hdrs=None,  # type: ignore[arg-type]
                    fp=io.BytesIO(b'{"error": "model does not support think parameter"}'),
                )
            return FakeHTTPResponse(
                {
                    "model": body["model"],
                    "message": {"role": "assistant", "content": "ok"},
                    "done_reason": "stop",
                    "eval_count": 12,
                }
            )

        out_path = self.scratch / "captured.jsonl"
        with mock.patch("think_trim.capture.os.fsync") as mock_fsync:
            results = capture_prompts(
                model="test:1b",
                prompts=[{"task_id": "t1", "prompt": "hi"}, {"task_id": "t2", "prompt": "bye"}],
                out_path=out_path,
                host="http://mock-ollama:12345",
                timeout=33.5,
                num_predict=256,
                opener=fake_opener,
            )

        self.assertEqual(len(results), 2)
        self.assertEqual(mock_fsync.call_count, 2)
        # First prompt: 2 calls (400 with think, then retry without think).
        # Second prompt: 1 call (think already disabled for remainder of batch).
        self.assertEqual(len(seen_requests), 3)
        self.assertEqual(seen_requests[0][0], "http://mock-ollama:12345/api/chat")
        self.assertEqual(seen_requests[0][2], 33.5)
        self.assertTrue(seen_requests[0][1]["think"])
        self.assertNotIn("think", seen_requests[1][1])
        self.assertNotIn("think", seen_requests[2][1])
        self.assertEqual(seen_requests[0][1]["options"], {"num_predict": 256})
        self.assertFalse(results[0]["think_enabled"])

        saved_lines = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(saved_lines), 2)
        self.assertEqual(saved_lines[0]["task_id"], "t1")
        self.assertEqual(saved_lines[1]["task_id"], "t2")

    def test_capture_non_think_400_raises(self) -> None:
        def fake_opener(req: urllib.request.Request, timeout: float) -> FakeHTTPResponse:
            raise urllib.error.HTTPError(
                req.full_url,
                400,
                "Bad Request",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error": "invalid model name"}'),
            )

        with self.assertRaises(urllib.error.HTTPError) as ctx:
            capture_prompts(
                model="bad",
                prompts=["hi"],
                out_path=self.scratch / "fail.jsonl",
                host="http://mock-ollama:12345",
                opener=fake_opener,
            )
        ctx.exception.close()


if __name__ == "__main__":
    unittest.main()
