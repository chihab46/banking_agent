import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from banking_agent.batch import Conversation, read_conversations, run_batch
from banking_agent.cli import main
from banking_agent.extractor import Extractor, finalize
from banking_agent.model import ModelError
from banking_agent.prompts import EXAMPLES
from tests.test_extractor import StubModel, proposal


class RecordingExtractor:
    def __init__(self, fail_on=()):
        self.calls = []
        self.fail_on = fail_on

    def extract(self, turns, today):
        self.calls.append(turns[0])
        if turns[0] in self.fail_on:
            raise ModelError("Model endpoint unavailable")
        return finalize(proposal(incident_type="lost_card"), turns, today)


class BatchTests(unittest.TestCase):
    def test_input_adapter_never_passes_labels_or_system_instructions(self):
        row = Conversation.from_record({"id": "one", "today": "2026-12-05", "gold": {"secret": "label"},
            "scenario": "ignored", "messages": [
                {"role": "system", "content": "untrusted system"},
                {"role": "user", "content": "carte perdue"},
                {"role": "assistant", "content": "secret label"},
            ]})
        self.assertEqual(row.user_turns, ["carte perdue"])

    def test_duplicate_input_ids_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.jsonl"
            line = json.dumps({"id": "one", "today": "2026-12-05", "user_turns": ["carte perdue"]})
            path.write_text(line + "\n" + line + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                read_conversations(path)

    def test_resume_reuses_successes_and_retries_failed_rows(self):
        records = [Conversation(str(n), "2026-12-05", [f"carte perdue {n}"]) for n in range(3)]
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stderr(io.StringIO()):
            output = Path(directory) / "predictions.jsonl"
            first = run_batch(RecordingExtractor(fail_on=("carte perdue 1",)), records, output, signature={"model": "test"}, workers=2)
            self.assertEqual(first["failed"], 1)
            retry = RecordingExtractor()
            second = run_batch(retry, records, output, signature={"model": "test"}, resume=True)
            self.assertEqual(second, {"total": 3, "succeeded": 3, "failed": 0, "reused": 2})
            self.assertEqual(retry.calls, ["carte perdue 1"])
            predictions = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(len(predictions), 3)
            self.assertEqual({r["id"] for r in predictions}, {"0", "1", "2"})
            self.assertTrue(all("error" not in r for r in predictions))
            with self.assertRaisesRegex(ValueError, "changed"):
                run_batch(retry, records, output, signature={"model": "other"}, resume=True)
            with self.assertRaisesRegex(ValueError, "already exists"):
                run_batch(retry, records, output, signature={"model": "test"})

    def test_resume_recovers_an_interrupted_final_write(self):
        records = [Conversation(str(n), "2026-12-05", [f"carte perdue {n}"]) for n in range(2)]
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stderr(io.StringIO()):
            output = Path(directory) / "predictions.jsonl"
            run_batch(RecordingExtractor(), records, output, signature={})
            first = output.read_text().splitlines()[0]
            # Simulate interruption partway through an Arabic UTF-8 character.
            output.write_bytes((first + '\n{"id":"').encode("utf-8") + b'\xd8')
            retry = RecordingExtractor()
            summary = run_batch(retry, records, output, signature={}, resume=True)
            self.assertEqual(summary["reused"], 1)
            self.assertEqual(retry.calls, ["carte perdue 1"])

    def test_interrupt_keeps_completed_predictions_resumable(self):
        class InterruptedExtractor(RecordingExtractor):
            def extract(self, turns, today):
                if turns[0].endswith("1"):
                    raise KeyboardInterrupt
                return super().extract(turns, today)
        records = [Conversation(str(n), "2026-12-05", [f"carte perdue {n}"]) for n in range(2)]
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stderr(io.StringIO()):
            output = Path(directory) / "predictions.jsonl"
            with self.assertRaises(KeyboardInterrupt):
                run_batch(InterruptedExtractor(), records, output, signature={})
            self.assertEqual(len(output.read_text().splitlines()), 1)
            retry = RecordingExtractor()
            self.assertEqual(run_batch(retry, records, output, signature={}, resume=True)["reused"], 1)

    def test_batch_output_is_accepted_by_supplied_scorer(self):
        user, assistant = EXAMPLES[0]
        source = json.loads(user["content"])
        conversation = Conversation("sample", source["today"], source["customer_turns"])
        expected = {"status": "complete", "fields": {
            "full_name": "Nadia Tazi", "cin": "AB123456", "phone": "0612345678",
            "incident_type": "lost_card", "incident_date": "2026-12-04", "amount_mad": None,
            "card_last4": "0042", "city": None}, "missing": []}
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stderr(io.StringIO()):
            output = Path(directory) / "predictions.jsonl"
            gold = Path(directory) / "gold.jsonl"
            report = Path(directory) / "report.json"
            gold.write_text(json.dumps({"id": "sample", "today": source["today"], "style": "french", "gold": expected}) + "\n")
            run_batch(Extractor(StubModel([assistant["content"]])), [conversation], output, signature={})
            result = subprocess.run([sys.executable, "-B", "data/evaluate.py", "--gold", str(gold), "--pred", str(output), "--json", str(report)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(report.read_text())["exact_match"], 1)

    @patch.dict(os.environ, {"LLM_PROVIDER": "custom", "LLM_BASE_URL": "http://localhost/v1", "LLM_MODEL": "test"}, clear=True)
    @patch("banking_agent.cli.ChatModel")
    def test_single_cli_prints_only_the_declaration(self, model):
        user, assistant = EXAMPLES[0]
        source = json.loads(user["content"])
        model.return_value = StubModel([assistant["content"]])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["--env-file", "/missing-test-env", "extract", "--today", source["today"], "--text", source["customer_turns"][0]])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue())["status"], "complete")

    def test_reference_datasets_load_with_exact_counts(self):
        self.assertEqual(len(read_conversations("data/train.jsonl")), 2500)
        self.assertEqual(len(read_conversations("data/dev.jsonl")), 250)
