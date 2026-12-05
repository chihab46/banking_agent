"""Dataset adapters and resumable JSONL prediction runs."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

from data.banking_schema import FIELDS, STATUSES

from .extractor import ExtractionError, Extractor, validate_input
from .model import ModelError


@dataclass(frozen=True)
class Conversation:
    id: str
    today: str
    user_turns: list[str]

    @classmethod
    def from_record(cls, record: dict) -> "Conversation":
        if not isinstance(record, dict) or not isinstance(record.get("id"), str) or not record["id"].strip():
            raise ValueError("Each input record needs a non-empty string id")
        turns = record.get("user_turns")
        if turns is None and isinstance(record.get("messages"), list):
            # Labels, assistant replies, system prompts, scenario and tags are never model inputs.
            turns = [m.get("content") for m in record["messages"] if isinstance(m, dict) and m.get("role") == "user"]
        today = record.get("today")
        validate_input(turns, today)
        return cls(id=record["id"], today=today, user_turns=turns)


def read_conversations(path: str | Path) -> list[Conversation]:
    records = []
    seen = set()
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                conversation = Conversation.from_record(json.loads(line))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid input at line {number}: {exc}") from None
            if conversation.id in seen:
                raise ValueError(f"Duplicate input id at line {number}")
            seen.add(conversation.id)
            records.append(conversation)
    if not records:
        raise ValueError("Input dataset has no conversations")
    return records


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def pipeline_signature(config: dict) -> dict:
    directory = Path(__file__).parent
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.glob("*.py"))}
    schema = directory.parent / "data" / "banking_schema.py"
    sources["banking_schema.py"] = hashlib.sha256(schema.read_bytes()).hexdigest()
    return {"config": config, "code": _digest(sources)}


def _atomic_write(path: Path, text: str) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent, text=True)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _read_successes(path: Path, allowed_ids: set[str]) -> dict[str, dict]:
    if not path.exists():
        return {}
    successes = {}
    seen = set()
    lines = path.read_bytes().splitlines(keepends=True)
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            # A killed process can leave an unfinished final write. Retry that row.
            if index == len(lines) - 1 and not line.endswith(b"\n"):
                break
            raise ValueError(f"Invalid checkpoint JSON at line {index + 1}") from None
        if (not isinstance(record, dict) or not isinstance(record.get("id"), str)
                or record["id"] not in allowed_ids or record["id"] in seen):
            raise ValueError("Checkpoint contains an unknown or duplicate input id")
        seen.add(record["id"])
        if "error" in record:
            continue
        if (record.get("status") not in STATUSES or not isinstance(record.get("fields"), dict)
                or set(record["fields"]) != set(FIELDS) or not isinstance(record.get("missing"), list)):
            raise ValueError("Checkpoint contains a malformed prediction")
        successes[record["id"]] = record
    return successes


def run_batch(extractor: Extractor, records: list[Conversation], output: str | Path, *,
              signature: dict, resume: bool = False, overwrite: bool = False, workers: int = 1) -> dict:
    if workers < 1 or workers > 32:
        raise ValueError("workers must be between 1 and 32")
    if resume and overwrite:
        raise ValueError("resume and overwrite cannot be combined")
    output = Path(output)
    metadata_path = output.with_name(output.name + ".meta.json")
    metadata = {"version": 1, "input_hash": _digest([asdict(row) for row in records]), "pipeline": signature}
    successes = {}
    if resume:
        if not metadata_path.exists():
            raise ValueError("Cannot resume without the prediction .meta.json file")
        try:
            previous_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            raise ValueError("Checkpoint metadata is not valid JSON") from None
        if previous_metadata != metadata:
            raise ValueError("Input, model, or pipeline changed; use a new output file or --overwrite")
        successes = _read_successes(output, {row.id for row in records})
    elif (output.exists() or metadata_path.exists()) and not overwrite:
        raise ValueError("Output already exists; use --resume, --overwrite, or another --output")
    output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(metadata_path, json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    _atomic_write(output, "".join(json.dumps(successes[row.id], ensure_ascii=False) + "\n"
                                 for row in records if row.id in successes))
    pending = [row for row in records if row.id not in successes]

    def predict(row: Conversation) -> dict:
        try:
            return {"id": row.id, **extractor.extract(row.user_turns, row.today)}
        except (ModelError, ExtractionError) as exc:
            # Scorer-compatible failure: never pretend a model outage is out_of_scope.
            return {"id": row.id, "output": "", "error": str(exc), "error_type": type(exc).__name__}

    failed = 0
    completed = len(successes)
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        with output.open("a", encoding="utf-8") as stream:
            for result in pool.map(predict, pending):
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                stream.flush()
                completed += 1
                failed += "error" in result
                if "error" in result:
                    print(f"[{completed}/{len(records)}] {result['id']}: {result['error']}", file=sys.stderr)
                elif completed % 10 == 0 or completed == len(records):
                    print(f"[{completed}/{len(records)}] predictions saved", file=sys.stderr)
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
    return {"total": len(records), "succeeded": len(records) - failed, "failed": failed, "reused": len(successes)}
