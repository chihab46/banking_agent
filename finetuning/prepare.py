"""Create completion-only SFT data; keep dev completely outside training."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

from banking_agent.batch import Conversation, _atomic_write
from banking_agent.extractor import parse_proposal
from banking_agent.prompts import CANONICAL_CONTRACT, CANONICAL_SYSTEM_PROMPT, LANGUAGES, build_messages
from data.banking_schema import FIELDS, STATUSES, validate_fields


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def convert_record(record: dict) -> dict:
    row = Conversation.from_record(record)
    if "gold" in record or record.get("split") in ("dev", "test") or row.id.startswith(("dev_", "test_")):
        raise ValueError("Development and test examples must not enter the training pipeline")
    if record.get("style") not in LANGUAGES:
        raise ValueError("Training row needs an arabic, arabizi, or french style label")
    messages = record.get("messages", [])
    if not messages or not isinstance(messages[-1], dict) or messages[-1].get("role") != "assistant":
        raise ValueError("Training row needs a final assistant JSON target")
    target = json.loads(messages[-1]["content"])
    if (not isinstance(target, dict) or target.get("status") not in STATUSES
            or not isinstance(target.get("fields"), dict) or set(target["fields"]) != set(FIELDS)):
        raise ValueError("Malformed training declaration")
    proposal = {"in_scope": target["status"] != "out_of_scope", "language": record["style"], "fields": target["fields"]}
    parse_proposal(json.dumps(proposal), "canonical")
    if validate_fields(proposal["fields"], row.today):
        raise ValueError("Training target contains invalid field values")
    if not proposal["in_scope"] and any(value is not None for value in proposal["fields"].values()):
        raise ValueError("Out-of-scope training fields must all be null")
    return {
        "id": row.id,
        "prompt": build_messages(row.user_turns, row.today, examples=False, mode="canonical"),
        "completion": [{"role": "assistant", "content": json.dumps(proposal, ensure_ascii=False)}],
        "group": f"{record['style']}:{target['status']}",
    }


def prepare(source: Path, output: Path, *, validation_fraction: float = 0.1,
            seed: int = 42, overwrite: bool = False) -> dict:
    if not 0 < validation_fraction < 0.5:
        raise ValueError("validation-fraction must be above 0 and below 0.5")
    paths = {name: output / name for name in ("train.jsonl", "validation.jsonl", "manifest.json")}
    if source.resolve() in {path.resolve() for path in paths.values()}:
        raise ValueError("Prepared output must not overwrite the original training source")
    if not overwrite and any(path.exists() for path in paths.values()):
        raise ValueError("Prepared data already exists; use --overwrite or a new output directory")
    examples = []
    ids = set()
    prompts = {}
    duplicates = 0
    for number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            example = convert_record(json.loads(line))
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"Invalid training row {number}: {exc}") from None
        if example["id"] in ids:
            raise ValueError(f"Duplicate training id on row {number}")
        ids.add(example["id"])
        key = json.dumps(example["prompt"], ensure_ascii=False, sort_keys=True)
        if key in prompts:
            if prompts[key] != example["completion"]:
                raise ValueError("Identical training inputs have conflicting labels")
            duplicates += 1
            continue
        prompts[key] = example["completion"]
        examples.append(example)
    if len(examples) < 2:
        raise ValueError("At least two unique training examples are required")
    random.Random(seed).shuffle(examples)
    n_validation = max(1, round(len(examples) * validation_fraction))
    validation, train = examples[:n_validation], examples[n_validation:]
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.jsonl", train), ("validation.jsonl", validation)):
        payload = "".join(json.dumps({"prompt": row["prompt"], "completion": row["completion"]}, ensure_ascii=False) + "\n" for row in rows)
        _atomic_write(paths[name], payload)
    manifest = {
        "contract": CANONICAL_CONTRACT, "source": str(source), "source_sha256": file_hash(source),
        "prompt_sha256": hashlib.sha256(CANONICAL_SYSTEM_PROMPT.encode()).hexdigest(),
        "seed": seed, "validation_fraction": validation_fraction, "duplicates_removed": duplicates,
        "counts": {"train": len(train), "validation": len(validation)},
        "train_ids": [row["id"] for row in train], "validation_ids": [row["id"] for row in validation],
        "groups": {"train": dict(Counter(row["group"] for row in train)),
                   "validation": dict(Counter(row["group"] for row in validation))},
        "sha256": {name: file_hash(paths[name]) for name in ("train.jsonl", "validation.jsonl")},
    }
    _atomic_write(paths["manifest.json"], json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("training_data"))
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    try:
        manifest = prepare(args.train, args.output, validation_fraction=args.validation_fraction, seed=args.seed, overwrite=args.overwrite)
        print(json.dumps({"counts": manifest["counts"], "duplicates_removed": manifest["duplicates_removed"], "contract": manifest["contract"]}, indent=2))
        return 0
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
