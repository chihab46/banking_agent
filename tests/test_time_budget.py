import contextlib
import io
from types import SimpleNamespace
import unittest

from finetuning import pipeline
from finetuning.time_budget import TrainingTimeBudget, make_budget_callback
from finetuning.train import arguments


class TrainingTimeBudgetTests(unittest.TestCase):
    def setUp(self):
        self.now = 1000.0
        self.budget = TrainingTimeBudget(1, clock=lambda: self.now)
        self.control = SimpleNamespace(should_training_stop=False, should_save=False, should_evaluate=True)

    def test_optimizer_step_boundary_requests_stop_and_checkpoint(self):
        class CallbackBase:
            pass
        callback = make_budget_callback(CallbackBase, self.budget)
        callback.on_train_begin(None, SimpleNamespace(global_step=0), self.control)
        self.now += 59.9
        callback.on_step_end(None, SimpleNamespace(global_step=1), self.control)
        self.assertFalse(self.control.should_training_stop)
        self.assertFalse(self.control.should_save)
        self.assertTrue(self.control.should_evaluate)
        self.now += 0.1
        callback.on_step_end(None, SimpleNamespace(global_step=2), self.control)
        self.assertTrue(self.control.should_training_stop)
        self.assertTrue(self.control.should_save)
        self.assertFalse(self.control.should_evaluate)
        self.assertEqual(self.budget.report()["stopped_step"], 2)
        self.assertTrue(self.budget.report()["reached"])

    def test_clock_starts_with_training_and_excludes_later_work(self):
        self.now += 500  # Downloads/model setup before on_train_begin do not count.
        self.assertEqual(self.budget.elapsed(), 0)
        self.budget.start()
        self.now += 20
        self.budget.finish()
        self.now += 800  # Final artifact saving and downstream evaluation are outside this clock.
        self.assertEqual(self.budget.report()["elapsed_seconds"], 20)
        self.assertFalse(self.budget.reached)

    def test_invalid_budgets_are_rejected(self):
        for minutes in (0, -1, float("nan"), float("inf")):
            with self.subTest(minutes=minutes), self.assertRaises(ValueError):
                TrainingTimeBudget(minutes)

    def test_standalone_training_accepts_fractional_minutes(self):
        self.assertEqual(arguments(["--train-minutes", "1.5"]).train_minutes, 1.5)
        for value in ("0", "-1", "nan", "inf"):
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                arguments(["--train-minutes", value])

    def test_pipeline_applies_budget_only_to_main_training(self):
        args = pipeline.parser().parse_args(["--train-minutes", "60", "--dry-run"])
        stages = {stage.name: stage for stage in pipeline.plan(args)}
        command = stages["train"].command
        self.assertEqual(command[command.index("--train-minutes") + 1], "60.0")
        self.assertNotIn("--train-minutes", stages["smoke_train"].command)
        self.assertNotIn("--train-minutes", stages["trained_predict"].command)
        self.assertEqual(pipeline.settings(args)["train_minutes"], 60)

    def test_pipeline_rejects_nonpositive_and_nonfinite_limits(self):
        for value in ("0", "-1", "nan", "inf"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                pipeline.settings(pipeline.parser().parse_args(["--train-minutes", value]))
