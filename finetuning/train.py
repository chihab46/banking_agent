"""Single-GPU QLoRA training for the banking extractor. No data/model uploads."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys

from banking_agent.extractor import parse_proposal
from banking_agent.prompts import CANONICAL_CONTRACT, CANONICAL_SYSTEM_PROMPT, build_messages
from banking_agent.batch import _atomic_write
from . import DEFAULT_MODEL
from .prepare import file_hash
from .time_budget import TrainingTimeBudget, make_budget_callback


def read_prepared(directory: Path) -> tuple[list[dict], list[dict], dict]:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    prompt_hash = hashlib.sha256(CANONICAL_SYSTEM_PROMPT.encode()).hexdigest()
    if manifest.get("contract") != CANONICAL_CONTRACT or manifest.get("prompt_sha256") != prompt_hash:
        raise ValueError("Prepared data uses another extraction contract; rerun finetuning.prepare")
    train_ids, validation_ids = manifest.get("train_ids", []), manifest.get("validation_ids", [])
    if (not train_ids or not validation_ids or len(set(train_ids)) != len(train_ids)
            or len(set(validation_ids)) != len(validation_ids) or set(train_ids) & set(validation_ids)):
        raise ValueError("Training and validation IDs must be unique and disjoint")
    datasets = []
    for name, expected in (("train.jsonl", len(train_ids)), ("validation.jsonl", len(validation_ids))):
        path = directory / name
        if file_hash(path) != manifest.get("sha256", {}).get(name):
            raise ValueError(f"Prepared {name} changed; regenerate data before training")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(rows) != expected:
            raise ValueError(f"Prepared {name} count does not match its manifest")
        for row in rows:
            if (set(row) != {"prompt", "completion"} or len(row["completion"]) != 1
                    or row["completion"][0].get("role") != "assistant"):
                raise ValueError("Expected a prompt-completion training dataset")
            request = json.loads(row["prompt"][-1]["content"])
            if row["prompt"] != build_messages(request["customer_turns"], request["today"], mode="canonical", examples=False):
                raise ValueError("Training and inference prompts must match")
            parse_proposal(row["completion"][0]["content"], "canonical")
        datasets.append(rows)
    return datasets[0], datasets[1], manifest


def arguments(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=Path("training_data"))
    parser.add_argument("--output", type=Path, default=Path("models/darija-adapter"))
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--save-steps", type=int, default=25, help="Save and evaluate every N optimizer steps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=-1, help="Set a small positive value for a GPU smoke run")
    parser.add_argument("--train-minutes", type=float, help="Soft time limit for this training invocation; stop after an optimizer step and save")
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument("--restart-incomplete", action="store_true", help="Restart a matching unfinished run that has no complete checkpoint")
    parser.add_argument("--dry-run", action="store_true", help="Validate data/config without importing GPU libraries or downloading weights")
    parser.add_argument("--check-env", action="store_true", help="Check CUDA and disk; do not train or download weights")
    args = parser.parse_args(argv)
    if (not math.isfinite(args.epochs) or args.epochs <= 0 or args.max_length < 128
            or args.gradient_accumulation < 1 or args.rank < 1 or args.save_steps < 1
            or not math.isfinite(args.learning_rate) or args.learning_rate <= 0
            or args.max_steps == 0 or args.max_steps < -1):
        parser.error("Invalid training hyperparameters")
    if any(n is not None and n < 1 for n in (args.train_limit, args.validation_limit)):
        parser.error("Dataset limits must be positive")
    if args.train_minutes is not None and (not math.isfinite(args.train_minutes) or args.train_minutes <= 0):
        parser.error("train-minutes must be a finite positive number")
    return args


def latest_checkpoint(output: Path) -> Path | None:
    candidates = []
    for path in output.glob("checkpoint-*"):
        if not path.is_dir() or not path.name.removeprefix("checkpoint-").isdigit():
            continue
        required = ("trainer_state.json", "optimizer.pt", "scheduler.pt", "adapter_model.safetensors")
        if not all((path / filename).is_file() and (path / filename).stat().st_size for filename in required):
            continue
        try:
            state = json.loads((path / "trainer_state.json").read_text())
        except (ValueError, OSError):
            continue
        step = int(path.name.removeprefix("checkpoint-"))
        if state.get("global_step") == step:
            candidates.append((step, path))
    return max(candidates, default=(0, None), key=lambda item: item[0])[1]


def training_identity(args, manifest: dict) -> dict:
    return {"base_model": args.base_model, "contract": CANONICAL_CONTRACT,
            "source_sha256": manifest["source_sha256"], "prepared_sha256": manifest["sha256"],
            "prompt_sha256": manifest["prompt_sha256"],
            "parameters": {key: getattr(args, key) for key in (
                "epochs", "max_length", "gradient_accumulation", "learning_rate", "rank", "seed",
                "max_steps", "train_limit", "validation_limit", "save_steps", "train_minutes")}}


def validate_training_output(args, identity: dict) -> None:
    metadata = args.output / "training_run.json"
    nonempty = args.output.exists() and any(args.output.iterdir())
    if nonempty:
        if not args.resume_from_checkpoint and not args.restart_incomplete:
            raise ValueError("Training output is not empty; use a new --output or resume the existing run")
        if not metadata.is_file() or json.loads(metadata.read_text()) != identity:
            raise ValueError("Training inputs or settings changed; do not resume/restart this output directory")
        if (args.output / "banking_agent.json").exists():
            raise ValueError("This adapter was already completed; use a new output for another experiment")
    if args.resume_from_checkpoint:
        path = args.resume_from_checkpoint.resolve()
        if path.parent != args.output.resolve() or latest_checkpoint(path.parent) is None:
            raise ValueError("Resume requires a complete checkpoint in this training output directory")
        # Validate this exact checkpoint, not merely another complete checkpoint nearby.
        required = ("trainer_state.json", "optimizer.pt", "scheduler.pt", "adapter_model.safetensors")
        if not all((path / name).is_file() and (path / name).stat().st_size for name in required):
            raise ValueError("Resume checkpoint is incomplete")
    elif args.restart_incomplete and latest_checkpoint(args.output) is not None:
        raise ValueError("A complete checkpoint is available; resume it rather than restarting")
    args.output.mkdir(parents=True, exist_ok=True)
    _atomic_write(metadata, json.dumps(identity, sort_keys=True, indent=2) + "\n")


def check_environment():
    try:
        import torch
    except ImportError:
        raise RuntimeError("Install requirements-finetune.txt on the GPU VM first") from None
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is unavailable; run this command on the GPU VM with GPU-enabled PyTorch")
    properties = torch.cuda.get_device_properties(0)
    print(json.dumps({"gpu": properties.name, "vram_gib": round(properties.total_memory / 1024**3, 1),
                      "precision": "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16",
                      "working_disk_free_gib": round(shutil.disk_usage('.').free / 1024**3, 1)}))
    return torch


def train(args) -> dict:
    # Disable optional telemetry and external experiment trackers before library imports.
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("DO_NOT_TRACK", "1")
    torch = check_environment()
    train_rows, validation_rows, manifest = read_prepared(args.data)
    if args.train_limit:
        train_rows = train_rows[:args.train_limit]
    if args.validation_limit:
        validation_rows = validation_rows[:args.validation_limit]
    identity = training_identity(args, manifest)
    validate_training_output(args, identity)
    try:
        from datasets import Dataset
        from peft import LoraConfig, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback, set_seed
        from trl import SFTConfig, SFTTrainer
    except ImportError:
        raise RuntimeError("The training stack is incomplete; install requirements-finetune.txt") from None
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    lengths = [len(tokenizer.apply_chat_template(row["prompt"] + row["completion"], tokenize=True))
               for row in [*train_rows, *validation_rows]]
    if max(lengths) > args.max_length:
        raise ValueError(f"Some examples exceed --max-length; largest is {max(lengths)} tokens. Increase it to avoid truncating labels")
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    dtype = torch.bfloat16 if bf16 else torch.float16
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                     bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, quantization_config=quantization, torch_dtype=dtype,
        device_map={"": 0}, trust_remote_code=False, attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoraConfig(r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05,
                      bias="none", task_type="CAUSAL_LM", target_modules="all-linear")
    config = SFTConfig(
        output_dir=str(args.output), num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation, learning_rate=args.learning_rate,
        max_length=args.max_length, completion_only_loss=True, packing=False,
        bf16=bf16, fp16=not bf16, optim="paged_adamw_8bit", warmup_ratio=0.05,
        lr_scheduler_type="cosine", gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="steps", save_strategy="steps", eval_steps=args.save_steps,
        save_steps=args.save_steps, save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss",
        logging_steps=5, report_to="none", push_to_hub=False,
        eos_token=tokenizer.eos_token, seed=args.seed, data_seed=args.seed,
    )
    budget = TrainingTimeBudget(args.train_minutes) if args.train_minutes is not None else None
    callbacks = [make_budget_callback(TrainerCallback, budget)] if budget else []
    trainer = SFTTrainer(model=model, args=config, peft_config=lora, callbacks=callbacks,
                         train_dataset=Dataset.from_list(train_rows),
                         eval_dataset=Dataset.from_list(validation_rows), processing_class=tokenizer)
    result = trainer.train(resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None)
    trainer.save_model(str(args.output))
    tokenizer.save_pretrained(str(args.output))
    metadata = {
        "contract": CANONICAL_CONTRACT, "base_model": args.base_model,
        "prompt_sha256": manifest["prompt_sha256"], "source_sha256": manifest["source_sha256"],
        "training_counts": {"train": len(train_rows), "validation": len(validation_rows)},
        "training": {"epochs": args.epochs, "max_steps": args.max_steps, "rank": args.rank,
                     "learning_rate": args.learning_rate, "seed": args.seed, "max_length": args.max_length,
                     "completed_steps": trainer.state.global_step, "completed_epochs": trainer.state.epoch,
                     "stop_reason": "time_budget" if budget and budget.reached else "training_complete",
                     "time_budget": budget.report() if budget else None},
    }
    trainer.save_metrics("train", result.metrics)
    trainer.save_state()
    _atomic_write(args.output / "banking_agent.json", json.dumps(metadata, indent=2) + "\n")
    return metadata


def main(argv: list[str] | None = None) -> int:
    args = arguments(argv)
    try:
        if args.check_env:
            check_environment()
        elif args.dry_run:
            train_rows, validation_rows, manifest = read_prepared(args.data)
            print(json.dumps({"base_model": args.base_model, "counts": {"train": len(train_rows), "validation": len(validation_rows)},
                              "contract": manifest["contract"], "gpu_libraries_imported": False}, indent=2))
        else:
            print(json.dumps(train(args), indent=2))
        return 0
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
