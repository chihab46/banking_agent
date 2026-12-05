import contextlib
import io
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from banking_agent.cli import main as agent_main
from banking_agent.config import ConfigError, Settings
from banking_agent.extractor import ExtractionError, Extractor, finalize, parse_proposal
from banking_agent.local_model import LocalModel, adapter_fingerprint
from banking_agent.model import ModelError
from banking_agent.prompts import CANONICAL_CONTRACT, CANONICAL_SYSTEM_PROMPT, build_messages
from data.banking_schema import FIELDS
from finetuning.prepare import convert_record, prepare
from finetuning.train import main as train_main, read_prepared
from tests.test_extractor import StubModel


def canonical_proposal(**fields):
    return {"in_scope": True, "language": "french", "fields": {field: fields.get(field) for field in FIELDS}}


class CanonicalExtractionTests(unittest.TestCase):
    def test_normalized_targets_are_supported_by_original_evidence(self):
        turns = ["J'ai perdu ma carte hier. Nadia Tazi. CIN ab 123456, téléphone +212612345678, carte 0042. Casa."]
        p = canonical_proposal(full_name="Nadia Tazi", cin="AB123456", phone="0612345678",
                               incident_type="lost_card", incident_date="2026-12-04", card_last4="0042", city="Casablanca")
        result = Extractor(StubModel([json.dumps(p)]), mode="canonical").extract(turns, "2026-12-05")
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["fields"], p["fields"])
        self.assertEqual(result["missing"], [])

    def test_spoken_amount_and_phone_survive_canonical_grounding(self):
        p = canonical_proposal(incident_type="failed_transfer", amount_mad=8750, phone="0628374092")
        text = "virement tmenyat alaf w seb3mya w khamsin dirham. نمرتي صفر ستة جوج تمنية تلاتة سبعة ربعة صفر تسعة جوج"
        result = finalize(p, [text], "2026-12-05", "canonical")
        self.assertEqual(result["fields"]["amount_mad"], 8750)
        self.assertEqual(result["fields"]["phone"], "0628374092")

    def test_fabricated_canonical_values_are_cleared(self):
        p = canonical_proposal(full_name="Nadia Tazi", cin="AB123456", phone="0612345678",
                               incident_type="failed_transfer", incident_date="2026-12-04", amount_mad=1500)
        result = finalize(p, ["Mon virement n'est pas arrivé."], "2026-12-05", "canonical")
        self.assertEqual({field for field, value in result["fields"].items() if value is not None}, {"incident_type"})

    def test_canonical_amount_type_is_checked(self):
        for amount in (True, "1500", float("nan"), float("inf")):
            with self.subTest(amount=amount), self.assertRaises(ExtractionError):
                parse_proposal(json.dumps(canonical_proposal(amount_mad=amount)), "canonical")

    def test_canonical_prompt_has_no_raw_span_fewshot_examples(self):
        messages = build_messages(["carte perdue"], "2026-12-05", mode="canonical")
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["content"], CANONICAL_SYSTEM_PROMPT)


class PreparationTests(unittest.TestCase):
    def setUp(self):
        with Path("data/train.jsonl").open() as stream:
            self.rows = [json.loads(next(stream)) for _ in range(10)]

    def test_training_target_uses_canonical_fields_without_old_action_claims(self):
        converted = convert_record(self.rows[0])
        target = json.loads(converted["completion"][0]["content"])
        gold = json.loads(self.rows[0]["messages"][-1]["content"])
        self.assertEqual(target["fields"], gold["fields"])
        self.assertNotIn("reply", target)
        self.assertNotIn("status", target)
        self.assertEqual(target["language"], self.rows[0]["style"])

    def test_dev_and_test_records_are_rejected(self):
        for change in ({"id": "dev_00001"}, {"split": "test"}, {"gold": {}}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "must not enter"):
                convert_record({**self.rows[0], **change})

    def test_reproducible_disjoint_split_and_dry_run_without_gpu(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.jsonl"
            source.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
            first = prepare(source, root / "one", seed=42)
            second = prepare(source, root / "two", seed=42)
            self.assertEqual(first, second)
            self.assertEqual(first["counts"], {"train": 9, "validation": 1})
            self.assertFalse(set(first["train_ids"]) & set(first["validation_ids"]))
            train, validation, _ = read_prepared(root / "one")
            self.assertEqual((len(train), len(validation)), (9, 1))
            output = io.StringIO()
            with patch.dict(sys.modules, {"torch": None}), contextlib.redirect_stdout(output):
                code = train_main(["--data", str(root / "one"), "--dry-run"])
            self.assertEqual(code, 0)
            self.assertFalse(json.loads(output.getvalue())["gpu_libraries_imported"])
            with self.assertRaisesRegex(ValueError, "already exists"):
                prepare(source, root / "one")

    def test_modified_prepared_data_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.jsonl"
            source.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
            prepare(source, root / "prepared")
            path = root / "prepared" / "train.jsonl"
            path.write_text(path.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "changed"):
                read_prepared(root / "prepared")


class LocalBackendTests(unittest.TestCase):
    @patch.dict(os.environ, {"LLM_PROVIDER": "local", "LLM_MODEL": "test"}, clear=True)
    def test_local_configuration_does_not_require_api_token(self):
        settings = Settings.from_env()
        self.assertEqual(settings.extraction_mode, "canonical")
        self.assertEqual(settings.api_key, "")

    def test_adapter_contract_base_and_weight_fingerprint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "banking_agent.json").write_text(json.dumps({
                "contract": CANONICAL_CONTRACT, "base_model": "test",
                "prompt_sha256": hashlib.sha256(CANONICAL_SYSTEM_PROMPT.encode()).hexdigest(),
            }))
            (root / "adapter_config.json").write_text("{}")
            weights = root / "adapter_model.safetensors"
            weights.write_bytes(b"test fixture")
            first = adapter_fingerprint(str(root), "test")
            weights.write_bytes(b"changed fixture")
            self.assertNotEqual(first["sha256"], adapter_fingerprint(str(root), "test")["sha256"])
            with self.assertRaises(ConfigError):
                adapter_fingerprint(str(root), "another-base")

    def test_missing_dependencies_fail_without_attempting_model_download(self):
        settings = Settings(model="test", base_url="http://localhost/v1", provider="local")
        with patch.dict(sys.modules, {"torch": None}), self.assertRaisesRegex(ModelError, "dependencies are missing"):
            LocalModel(settings).complete([], {})

    @patch.dict(os.environ, {"LLM_PROVIDER": "local", "LLM_MODEL": "test"}, clear=True)
    @patch("banking_agent.cli.ChatModel")
    @patch("banking_agent.cli.LocalModel")
    def test_local_cli_dispatch_avoids_remote_api(self, local, remote):
        local.return_value = StubModel([json.dumps(canonical_proposal(incident_type="lost_card"))])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = agent_main(["--env-file", "/missing-test-env", "extract", "--today", "2026-12-05", "--text", "carte perdue"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue())["status"], "needs_clarification")
        remote.assert_not_called()
