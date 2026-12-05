"""Command-line entry points for single and batch Level 1 extraction."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import datetime as dt
import json
from pathlib import Path
import sys

from .batch import pipeline_signature, read_conversations, run_batch
from .config import Settings, load_env
from .extractor import Extractor
from .model import ChatModel, ModelError
from .local_model import LocalModel
from .conversation import Conversation, simulated_bank
from .extractor import validate_input


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Darija banking incident extraction (Level 1)")
    result.add_argument("--env-file", default=".env", help="Environment file; exported variables take precedence")
    result.add_argument("--no-examples", action="store_true", help="Omit curated prompt examples")
    commands = result.add_subparsers(dest="command", required=True)
    single = commands.add_parser("extract", help="Extract one conversation; print the declaration JSON")
    single.add_argument("--today", required=True, help="Reference date, YYYY-MM-DD")
    source = single.add_mutually_exclusive_group()
    source.add_argument("--text", action="append", help="Customer turn; repeat for subsequent turns")
    source.add_argument("--text-file", type=Path, help="UTF-8 customer text file")
    batch = commands.add_parser("predict", help="Generate scorer-compatible JSONL predictions")
    batch.add_argument("--input", type=Path, default=Path("data/dev.jsonl"))
    batch.add_argument("--output", type=Path, default=Path("predictions.jsonl"))
    batch.add_argument("--workers", type=int, default=1)
    batch.add_argument("--limit", type=int, help="Run only the first N conversations for a smoke check")
    mode = batch.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="Reuse successes; retry failed or interrupted rows")
    mode.add_argument("--overwrite", action="store_true", help="Replace an existing output and its metadata")
    chat = commands.add_parser("chat", help="Live Level 2/3 conversation with the local or hosted model")
    chat.add_argument("--today", default=dt.date.today().isoformat())
    chat.add_argument("--level", type=int, choices=(2, 3), default=3)
    chat.add_argument("--show-state", action="store_true", help="Print the declaration and action results after each turn")
    chat.add_argument("--reset-bank", action="store_true", help="Reset simulated bank state and clear its action log for a fresh demo")
    return result


def chat_loop(extractor: Extractor, arguments) -> int:
    validate_input(["chat"], arguments.today)
    if arguments.reset_bank and arguments.level != 3:
        raise ValueError("--reset-bank requires Level 3")
    bank = simulated_bank() if arguments.level == 3 else None
    if arguments.reset_bank:
        bank.reset()
        Path(bank.LOG_PATH).unlink(missing_ok=True)
    conversation = Conversation(extractor, arguments.today, bank=bank)
    print(f"Darija banking agent — Level {arguments.level}. /quit to exit, /new for a new declaration, /state to inspect.")
    while True:
        try:
            text = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            continue
        if text == "/quit":
            return 0
        if text == "/new":
            conversation = Conversation(extractor, arguments.today, bank=bank)
            print("Started a new declaration.")
            continue
        if text == "/state":
            print(json.dumps(asdict(conversation.last_result) if conversation.last_result else {}, ensure_ascii=False, indent=2))
            continue
        try:
            result = conversation.handle(text)
        except (ModelError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            continue
        print("Agent> " + result.reply)
        if arguments.show_state:
            print(json.dumps(asdict(result), ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    try:
        load_env(arguments.env_file)
        settings = Settings.from_env()
        if settings.provider == "local" and arguments.command == "predict" and arguments.workers != 1:
            raise ValueError("Use --workers 1 for local GPU inference")
        model = LocalModel(settings) if settings.provider == "local" else ChatModel(settings)
        extractor = Extractor(model, examples=not arguments.no_examples, mode=settings.extraction_mode)
        if arguments.command == "chat":
            return chat_loop(extractor, arguments)
        if arguments.command == "extract":
            if arguments.text:
                turns = arguments.text
            elif arguments.text_file:
                turns = [arguments.text_file.read_text(encoding="utf-8")]
            else:
                turns = [sys.stdin.read()]
            print(json.dumps(extractor.extract(turns, arguments.today), ensure_ascii=False, indent=2))
            return 0
        if arguments.limit is not None and arguments.limit < 1:
            raise ValueError("limit must be positive")
        if arguments.input.resolve() == arguments.output.resolve():
            raise ValueError("Input and output must be different files")
        records = read_conversations(arguments.input)
        if arguments.limit:
            records = records[:arguments.limit]
        signature = pipeline_signature({
            "model": settings.model, "base_url": settings.base_url,
            "response_format": settings.response_format, "temperature": settings.temperature,
            "examples": not arguments.no_examples,
            "provider": settings.provider, "extraction_mode": settings.extraction_mode,
            "adapter": model.fingerprint if settings.provider == "local" else None,
            "local_device": settings.local_device, "load_in_4bit": settings.load_in_4bit,
            "max_new_tokens": settings.max_new_tokens,
        })
        summary = run_batch(extractor, records, arguments.output, signature=signature,
                            resume=arguments.resume, overwrite=arguments.overwrite, workers=arguments.workers)
        print(json.dumps(summary), file=sys.stderr)
        return 1 if summary["failed"] else 0
    except (ValueError, OSError, ModelError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted. Rerun with --resume to reuse saved predictions.", file=sys.stderr)
        return 130
