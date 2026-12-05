"""Resumable VM pipeline: checks, data, smoke run, baseline, training, evaluation."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

from banking_agent.batch import _atomic_write, read_conversations
from banking_agent.local_model import adapter_fingerprint
from . import DEFAULT_MODEL
from .train import arguments as training_arguments, latest_checkpoint, read_prepared, training_identity

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Stage:
    name: str
    command: list[str]
    kind: str = "command"
    artifacts: tuple[Path, ...] = ()
    always: bool = False


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--run-dir", type=Path, default=Path("runs/t4"))
    result.add_argument("--base-model", default=DEFAULT_MODEL)
    result.add_argument("--epochs", type=float, default=2)
    result.add_argument("--train-minutes", type=float, help="Soft limit for the main fine-tuning invocation; setup, smoke and evaluation are extra")
    result.add_argument("--max-length", type=int, default=2048)
    result.add_argument("--gradient-accumulation", type=int, default=16)
    result.add_argument("--learning-rate", type=float, default=2e-4)
    result.add_argument("--rank", type=int, default=16)
    result.add_argument("--save-steps", type=int, default=25)
    result.add_argument("--smoke-steps", type=int, default=5)
    result.add_argument("--max-new-tokens", type=int, default=512)
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("--skip-smoke", action="store_true")
    result.add_argument("--skip-baseline", action="store_true")
    result.add_argument("--resume", action="store_true")
    result.add_argument("--dry-run", action="store_true", help="Print commands without changing files, installing packages or using a GPU")
    result.add_argument("--chat", action="store_true", help="Open the Level 3 terminal demo after a successful pipeline")
    return result


def settings(args) -> dict:
    if (not args.base_model.strip() or "\n" in args.base_model or "\r" in args.base_model
            or not math.isfinite(args.epochs) or args.epochs <= 0 or args.max_length < 128
            or args.gradient_accumulation < 1 or args.rank < 1 or args.save_steps < 1 or args.smoke_steps < 1
            or not math.isfinite(args.learning_rate) or args.learning_rate <= 0
            or not 1 <= args.max_new_tokens <= 8192):
        raise ValueError("Invalid pipeline parameters")
    if args.train_minutes is not None and (not math.isfinite(args.train_minutes) or args.train_minutes <= 0):
        raise ValueError("train-minutes must be a finite positive number")
    run = args.run_dir.resolve()
    if run == ROOT or any(run == ROOT / name or ROOT / name in run.parents for name in (
            ".git", "data", "banking_agent", "finetuning", "tests", "scripts", ".venv")):
        raise ValueError("Use a separate run directory, outside source/data directories")
    return {key: getattr(args, key) for key in (
        "base_model", "epochs", "max_length", "gradient_accumulation", "learning_rate", "rank",
        "save_steps", "smoke_steps", "max_new_tokens", "seed", "skip_smoke", "skip_baseline", "train_minutes")}


def fingerprint(config: dict) -> str:
    sources = []
    for directory in ("banking_agent", "finetuning", "data"):
        sources.extend(sorted((ROOT / directory).glob("*.py")))
    sources.extend(ROOT / name for name in ("requirements-finetune.txt", "data/train.jsonl", "data/dev.jsonl", "data/bank_customers.json"))
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for path in sources:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    for package in ("torch", "transformers", "trl", "peft", "datasets", "bitsandbytes", "accelerate"):
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version = "not-installed"
        digest.update(f"{package}={version}".encode())
    return digest.hexdigest()


def plan(args) -> list[Stage]:
    config = settings(args)
    run = args.run_dir.resolve()
    python = [sys.executable, "-u", "-m"]
    data = run / "data"
    smoke = run / "adapters" / "smoke"
    trained = run / "adapters" / "trained"
    base_predictions = run / "evaluation" / "base.predictions.jsonl"
    trained_predictions = run / "evaluation" / "trained.predictions.jsonl"
    common = ["--base-model", args.base_model, "--data", str(data), "--epochs", str(args.epochs),
              "--max-length", str(args.max_length), "--gradient-accumulation", str(args.gradient_accumulation),
              "--learning-rate", str(args.learning_rate), "--rank", str(args.rank), "--seed", str(args.seed)]
    stages = [
        Stage("preflight", python + ["finetuning.train", "--check-env"], always=True),
        Stage("application_checks", python + ["unittest", "discover", "-v"]),
        Stage("prepare", python + ["finetuning.prepare", "--train", str(ROOT / "data/train.jsonl"), "--output", str(data), "--seed", str(args.seed), "--overwrite"],
              "prepare", (data / "manifest.json", data / "train.jsonl", data / "validation.jsonl")),
        Stage("validate_data", python + ["finetuning.train", "--data", str(data), "--dry-run"]),
    ]
    if not args.skip_smoke:
        stages.append(Stage("smoke_train", python + ["finetuning.train", *common, "--output", str(smoke),
            "--max-steps", str(args.smoke_steps), "--save-steps", str(args.smoke_steps), "--train-limit", "64", "--validation-limit", "16"],
            "train", (smoke / "banking_agent.json",)))
    if not args.skip_baseline:
        stages.extend([
            Stage("baseline_predict", python + ["banking_agent", "--env-file", str(run / ".env.base"), "predict",
                  "--input", str(ROOT / "data/dev.jsonl"), "--output", str(base_predictions), "--workers", "1"], "predict", (base_predictions,)),
            Stage("baseline_score", [sys.executable, "-u", str(ROOT / "data/evaluate.py"), "--gold", str(ROOT / "data/dev.jsonl"),
                  "--pred", str(base_predictions), "--json", str(run / "evaluation/base.metrics.json")], "metrics", (run / "evaluation/base.metrics.json",)),
        ])
    train_command = python + ["finetuning.train", *common, "--output", str(trained), "--save-steps", str(args.save_steps)]
    if args.train_minutes is not None:
        train_command.extend(["--train-minutes", str(args.train_minutes)])
    stages.extend([
        Stage("train", train_command, "train", (trained / "banking_agent.json",)),
        Stage("trained_predict", python + ["banking_agent", "--env-file", str(run / ".env.trained"), "predict",
              "--input", str(ROOT / "data/dev.jsonl"), "--output", str(trained_predictions), "--workers", "1"], "predict", (trained_predictions,)),
        Stage("trained_score", [sys.executable, "-u", str(ROOT / "data/evaluate.py"), "--gold", str(ROOT / "data/dev.jsonl"),
              "--pred", str(trained_predictions), "--json", str(run / "evaluation/trained.metrics.json")], "metrics", (run / "evaluation/trained.metrics.json",)),
    ])
    return stages


def _artifact_hashes(stage: Stage) -> dict:
    result = {}
    for path in stage.artifacts:
        if not path.is_file():
            raise ValueError(f"Stage {stage.name} did not produce {path}")
        result[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def validate_stage(stage: Stage, args) -> dict:
    if stage.kind == "prepare":
        read_prepared(stage.artifacts[0].parent)
    elif stage.kind == "train":
        training = training_arguments(stage.command[stage.command.index("finetuning.train") + 1:])
        _, _, manifest = read_prepared(training.data)
        saved_run = stage.artifacts[0].parent / "training_run.json"
        if not saved_run.is_file() or json.loads(saved_run.read_text()) != training_identity(training, manifest):
            raise ValueError("Completed adapter does not match the pipeline's training inputs and parameters")
        return {"adapter": adapter_fingerprint(str(stage.artifacts[0].parent), args.base_model)}
    elif stage.kind == "predict":
        expected = {row.id for row in read_conversations(ROOT / "data/dev.jsonl")}
        rows = [json.loads(line) for line in stage.artifacts[0].read_text().splitlines() if line.strip()]
        if len(rows) != len(expected) or {row.get("id") for row in rows} != expected:
            raise ValueError(f"{stage.name} did not produce exactly one record for each development example")
        errors = [row for row in rows if "error" in row]
        if any(row.get("error_type") != "ExtractionError" for row in errors):
            raise ValueError(f"{stage.name} had a model/compute failure; inspect its log before resuming")
        if len(errors) == len(rows):
            raise ValueError(f"{stage.name} produced no valid extractions")
        return {"predictions": len(rows), "unparsable": len(errors)}
    elif stage.kind == "metrics":
        metrics = json.loads(stage.artifacts[0].read_text())
        if metrics.get("n") != len(read_conversations(ROOT / "data/dev.jsonl")) or not isinstance(metrics.get("score"), (float, int)):
            raise ValueError("Evaluation report is incomplete")
        return {"score": metrics["score"], "unparsable": metrics.get("unparsable", 0)}
    return {}


def _adapt_command(stage: Stage) -> list[str]:
    command = list(stage.command)
    if stage.kind == "train":
        output = stage.artifacts[0].parent
        checkpoint = latest_checkpoint(output)
        if checkpoint:
            command.extend(["--resume-from-checkpoint", str(checkpoint)])
        elif output.exists() and any(output.iterdir()):
            command.append("--restart-incomplete")
    elif stage.kind == "predict" and stage.artifacts[0].with_name(stage.artifacts[0].name + ".meta.json").is_file():
        command.append("--resume")
    return command


def subprocess_stage(stage: Stage, environment: dict, log_path: Path) -> int:
    command = _adapt_command(stage)
    print("$ " + shlex.join(command), flush=True)
    process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, bufsize=1, start_new_session=True)
    try:
        with log_path.open("a", encoding="utf-8") as log:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
        return process.wait()
    except BaseException:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        raise
    finally:
        process.stdout.close()


def inference_environment(config: dict) -> dict:
    # Generated env files control this pipeline even if the shell has hosted API settings.
    environment = {key: value for key, value in os.environ.items() if not key.startswith(("LLM_", "OPENAI_"))}
    environment.update(HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1", PYTHONUNBUFFERED="1")
    return environment


def write_configs(run: Path, config: dict) -> None:
    common = (f"LLM_PROVIDER=local\nLLM_MODEL={shlex.quote(config['base_model'])}\nLLM_EXTRACTION_MODE=canonical\n"
              f"LLM_LOCAL_DEVICE=cuda\nLLM_LOAD_IN_4BIT=true\nLLM_MAX_NEW_TOKENS={config['max_new_tokens']}\n")
    for name, adapter in (("base", ""), ("trained", str(run / "adapters/trained"))):
        _atomic_write(run / f".env.{name}", common + "LLM_ADAPTER_PATH=" + shlex.quote(adapter) + "\n")


def run_pipeline(args, *, runner=subprocess_stage) -> dict:
    config = settings(args)
    stages = plan(args)
    if args.dry_run:
        for stage in stages:
            print(f"{stage.name}: {shlex.join(stage.command)}")
        return {"dry_run": True, "stages": [stage.name for stage in stages]}
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (run / "pipeline.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another pipeline process is already using this run directory") from None
        state_path = run / "pipeline.json"
        identity = fingerprint(config)
        if state_path.exists():
            if not args.resume:
                raise ValueError("This pipeline run already exists; use --resume or another --run-dir")
            state = json.loads(state_path.read_text())
            if state.get("fingerprint") != identity:
                raise ValueError("Pipeline inputs, dependencies, code or settings changed; use a new --run-dir")
        else:
            if args.resume:
                raise ValueError("There is no existing pipeline state to resume")
            state = {"version": 1, "fingerprint": identity, "config": config, "stages": {}}
        logs = run / "logs"
        logs.mkdir(exist_ok=True)
        (run / "evaluation").mkdir(exist_ok=True)
        write_configs(run, config)
        environment = inference_environment(config)
        for index, stage in enumerate(stages, 1):
            previous = state["stages"].get(stage.name, {})
            if previous.get("status") == "complete" and not stage.always:
                if _artifact_hashes(stage) != previous.get("artifacts", {}):
                    raise ValueError(f"Saved artifacts for {stage.name} changed; use a new run directory")
                if validate_stage(stage, args) != previous.get("detail", {}):
                    raise ValueError(f"Saved adapter or results for {stage.name} changed; use a new run directory")
                print(f"[{index}/{len(stages)}] Reusing {stage.name}", flush=True)
                continue
            print(f"[{index}/{len(stages)}] Running {stage.name}", flush=True)
            entry = {"status": "running", "started": time.time(), "log": str(logs / f"{stage.name}.log")}
            state["stages"][stage.name] = entry
            _atomic_write(state_path, json.dumps(state, indent=2) + "\n")
            try:
                # Recover a process that finished saving the adapter just before being interrupted.
                if stage.kind == "train" and stage.artifacts[0].is_file():
                    code = 0
                else:
                    code = runner(stage, environment, Path(entry["log"]))
                if code != 0 and not (stage.kind == "predict" and code == 1):
                    raise RuntimeError(f"Stage {stage.name} exited with code {code}; see {entry['log']}")
                detail = validate_stage(stage, args)
                entry.update(status="complete", completed=time.time(), artifacts=_artifact_hashes(stage), detail=detail)
            except BaseException as exc:
                entry.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
                _atomic_write(state_path, json.dumps(state, indent=2) + "\n")
                raise
            _atomic_write(state_path, json.dumps(state, indent=2) + "\n")
        metrics = json.loads((run / "evaluation/trained.metrics.json").read_text())
        training_metadata = json.loads((run / "adapters/trained/banking_agent.json").read_text())
        summary = {"model": args.base_model, "adapter": str(run / "adapters/trained"),
                   "trained": metrics, "training": training_metadata.get("training", {}), "chat_command": shlex.join([
                       sys.executable, "-m", "banking_agent", "--env-file", str(run / ".env.trained"), "chat", "--level", "3"])}
        if not args.skip_baseline:
            baseline = json.loads((run / "evaluation/base.metrics.json").read_text())
            summary["baseline"] = baseline
            summary["score_change"] = metrics["score"] - baseline["score"]
        _atomic_write(run / "summary.json", json.dumps(summary, indent=2) + "\n")
        print(f"Pipeline complete. Score: {metrics['score']:.2f}/100. Summary: {run / 'summary.json'}", flush=True)
        print("Level 3 demo: " + summary["chat_command"], flush=True)
        return summary


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    try:
        run_pipeline(args)
        if args.chat and not args.dry_run:
            return subprocess.call([sys.executable, "-m", "banking_agent", "--env-file",
                                    str(args.run_dir.resolve() / ".env.trained"), "chat", "--level", "3"], cwd=ROOT,
                                   env=inference_environment(settings(args)))
        return 0
    except KeyboardInterrupt:
        print("Pipeline interrupted. Rerun with --resume to continue saved progress.", file=sys.stderr)
        return 130
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
