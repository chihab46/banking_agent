import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from banking_agent.batch import read_conversations, run_batch
from banking_agent.config import Settings, load_env
from banking_agent.prompts import CANONICAL_CONTRACT, CANONICAL_SYSTEM_PROMPT
from data.banking_schema import FIELDS
from finetuning import pipeline
from finetuning.prepare import prepare
from finetuning.train import arguments, check_environment, latest_checkpoint, read_prepared, training_identity, validate_training_output


class EmptyExtractor:
    def extract(self, turns, today):
        return {"status": "out_of_scope", "fields": dict.fromkeys(FIELDS), "missing": [], "reply": ""}


class ControlledGpuRunner:
    """Use real data preparation/scoring, and substitute only compute-heavy stages."""
    def __init__(self, fail_once=None, inference_error=None, training_report=None):
        self.names = []
        self.fail_once = fail_once
        self.inference_error = inference_error
        self.training_report = training_report or {}

    def __call__(self, stage, environment, log):
        self.names.append(stage.name)
        if stage.name == self.fail_once:
            self.fail_once = None
            return 7
        if stage.kind in ("prepare", "metrics") or stage.name == "validate_data":
            return pipeline.subprocess_stage(stage, environment, log)
        if stage.kind == "train":
            args = arguments(stage.command[stage.command.index("finetuning.train") + 1:])
            _, _, manifest = read_prepared(args.data)
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / "training_run.json").write_text(json.dumps(training_identity(args, manifest)))
            (args.output / "adapter_config.json").write_text("{}")
            (args.output / "adapter_model.safetensors").write_bytes(b"controlled unit-test adapter; not model weights")
            (args.output / "banking_agent.json").write_text(json.dumps({
                "contract": CANONICAL_CONTRACT, "base_model": args.base_model,
                "prompt_sha256": hashlib.sha256(CANONICAL_SYSTEM_PROMPT.encode()).hexdigest(),
                "training": self.training_report,
            }))
        elif stage.kind == "predict":
            run_batch(EmptyExtractor(), read_conversations(pipeline.ROOT / "data/dev.jsonl"), stage.artifacts[0], signature={"test": True})
            if self.inference_error:
                rows = [json.loads(line) for line in stage.artifacts[0].read_text().splitlines()]
                rows[0] = {"id": rows[0]["id"], "output": "", "error": "controlled failure", "error_type": self.inference_error}
                stage.artifacts[0].write_text("".join(json.dumps(row) + "\n" for row in rows))
                return 1
        log.write_text("Controlled GPU stage.\n")
        return 0


class PipelineTests(unittest.TestCase):
    def args(self, directory, *extra):
        return pipeline.parser().parse_args(["--run-dir", str(Path(directory) / "run"), *extra])

    def test_dry_run_lists_every_stage_without_creating_files(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            args = self.args(directory, "--dry-run")
            result = pipeline.run_pipeline(args)
            self.assertIn("smoke_train", result["stages"])
            self.assertIn("baseline_score", result["stages"])
            self.assertIn("trained_score", result["stages"])
            self.assertFalse(args.run_dir.exists())

    def test_complete_orchestration_and_resume_with_controlled_gpu_stages(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            args = self.args(directory)
            runner = ControlledGpuRunner()
            summary = pipeline.run_pipeline(args, runner=runner)
            self.assertEqual(summary["trained"]["n"], 250)
            self.assertEqual(summary["baseline"]["n"], 250)
            self.assertEqual(summary["score_change"], 0)
            self.assertTrue((args.run_dir / "summary.json").is_file())
            self.assertTrue((args.run_dir / ".env.trained").is_file())
            self.assertIn("chat", summary["chat_command"])
            args.resume = True
            runner.names.clear()
            pipeline.run_pipeline(args, runner=runner)
            self.assertEqual(runner.names, ["preflight"])
            weights = args.run_dir / "adapters/trained/adapter_model.safetensors"
            weights.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                pipeline.run_pipeline(args, runner=runner)

    def test_failed_stage_is_recorded_and_resume_reuses_completed_stages(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            args = self.args(directory, "--skip-smoke", "--skip-baseline")
            runner = ControlledGpuRunner(fail_once="train")
            with self.assertRaisesRegex(RuntimeError, "exited with code 7"):
                pipeline.run_pipeline(args, runner=runner)
            state = json.loads((args.run_dir / "pipeline.json").read_text())
            self.assertEqual(state["stages"]["train"]["status"], "failed")
            args.resume = True
            runner.names.clear()
            pipeline.run_pipeline(args, runner=runner)
            self.assertNotIn("prepare", runner.names)
            self.assertIn("train", runner.names)

    def test_changed_parameters_require_new_run(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            args = self.args(directory, "--skip-smoke", "--skip-baseline")
            pipeline.run_pipeline(args, runner=ControlledGpuRunner())
            args.resume = True
            args.epochs = 3
            with self.assertRaisesRegex(ValueError, "changed"):
                pipeline.run_pipeline(args, runner=ControlledGpuRunner())

    def test_budget_stopped_adapter_is_evaluated_and_reported(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            args = self.args(directory, "--skip-smoke", "--skip-baseline", "--train-minutes", "60")
            report = {"stop_reason": "time_budget", "completed_steps": 50,
                      "time_budget": {"minutes": 60, "reached": True}}
            summary = pipeline.run_pipeline(args, runner=ControlledGpuRunner(training_report=report))
            self.assertEqual(summary["training"], report)
            self.assertEqual(summary["trained"]["n"], 250)

    def test_malformed_model_output_is_scored_as_failure_without_hiding_it(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            args = self.args(directory, "--skip-smoke", "--skip-baseline")
            summary = pipeline.run_pipeline(args, runner=ControlledGpuRunner(inference_error="ExtractionError"))
            self.assertEqual(summary["trained"]["unparsable"], 1)

    def test_compute_failure_stops_pipeline(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            args = self.args(directory, "--skip-smoke", "--skip-baseline")
            with self.assertRaisesRegex(ValueError, "compute failure"):
                pipeline.run_pipeline(args, runner=ControlledGpuRunner(inference_error="ModelError"))

    @patch.dict(os.environ, {"LLM_PROVIDER": "huggingface", "LLM_MODEL": "wrong", "OPENAI_API_KEY": "test"}, clear=True)
    def test_pipeline_uses_generated_local_configuration(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, pipeline.inference_environment({}), clear=True):
            run = Path(directory)
            args = self.args(directory)
            config = pipeline.settings(args)
            pipeline.write_configs(run, config)
            load_env(run / ".env.base")
            settings = Settings.from_env()
            self.assertEqual(settings.provider, "local")
            self.assertEqual(settings.model, args.base_model)
            self.assertIsNone(settings.adapter_path)


class TrainingRecoveryTests(unittest.TestCase):
    def test_t4_preflight_ignores_emulated_bfloat16_support(self):
        cuda = SimpleNamespace(is_available=lambda: True,
            get_device_properties=lambda index: SimpleNamespace(name="Tesla T4", total_memory=15 * 1024**3),
            is_bf16_supported=lambda including_emulation=True: including_emulation)
        output = io.StringIO()
        with patch.dict("sys.modules", {"torch": SimpleNamespace(cuda=cuda)}), contextlib.redirect_stdout(output):
            check_environment()
        self.assertEqual(json.loads(output.getvalue())["precision"], "fp16")

    def test_checkpoint_selection_ignores_partial_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            complete = root / "checkpoint-25"
            incomplete = root / "checkpoint-50"
            complete.mkdir()
            incomplete.mkdir()
            for name in ("optimizer.pt", "scheduler.pt", "adapter_model.safetensors"):
                (complete / name).write_bytes(b"test")
            (complete / "trainer_state.json").write_text(json.dumps({"global_step": 25}))
            (incomplete / "trainer_state.json").write_text(json.dumps({"global_step": 50}))
            self.assertEqual(latest_checkpoint(root), complete)

    def test_restart_requires_matching_training_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "adapter"
            args = arguments(["--output", str(output)])
            identity = {"model": "test", "data": "fixed"}
            validate_training_output(args, identity)
            args.restart_incomplete = True
            validate_training_output(args, identity)
            with self.assertRaisesRegex(ValueError, "changed"):
                validate_training_output(args, {**identity, "model": "different"})
            (output / "banking_agent.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "already completed"):
                validate_training_output(args, identity)
