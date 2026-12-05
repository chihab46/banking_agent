"""Cooperative training limits checked after complete optimizer updates."""
from __future__ import annotations

import math
import time


class TrainingTimeBudget:
    def __init__(self, minutes: float, *, clock=time.monotonic):
        if not math.isfinite(minutes) or minutes <= 0:
            raise ValueError("Training minutes must be a finite positive number")
        self.minutes = minutes
        self.clock = clock
        self.started = self.finished = None
        self.reached = False
        self.stopped_step = None

    def start(self):
        self.started = self.clock()

    def elapsed(self) -> float:
        if self.started is None:
            return 0.0
        end = self.finished if self.finished is not None else self.clock()
        return max(0.0, end - self.started)

    def after_step(self, control, step: int):
        if self.started is not None and self.elapsed() >= self.minutes * 60:
            self.reached = True
            self.stopped_step = step
            control.should_training_stop = True
            control.should_save = True
            # Saving must not start a fresh, potentially lengthy validation sweep.
            # Any previously evaluated best checkpoint remains eligible for selection.
            control.should_evaluate = False
        return control

    def finish(self):
        self.finished = self.clock()

    def report(self) -> dict:
        return {"minutes": self.minutes, "elapsed_seconds": round(self.elapsed(), 3),
                "reached": self.reached, "stopped_step": self.stopped_step}


def make_budget_callback(callback_base, budget: TrainingTimeBudget):
    """Inherit the actual TrainerCallback only after optional ML libraries load."""
    class TimeBudgetCallback(callback_base):
        def on_train_begin(self, args, state, control, **kwargs):
            budget.start()
            return control

        def on_step_end(self, args, state, control, **kwargs):
            return budget.after_step(control, state.global_step)

        def on_train_end(self, args, state, control, **kwargs):
            budget.finish()
            return control

    return TimeBudgetCallback()
