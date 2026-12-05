"""Optional local Transformers inference, with or without a trained LoRA adapter."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading

from .config import ConfigError, Settings
from .model import ModelError
from .prompts import CANONICAL_CONTRACT, CANONICAL_SYSTEM_PROMPT


def adapter_fingerprint(directory: str | None, model: str) -> dict | None:
    """Check the training contract and fingerprint actual adapter weights for resume."""
    if not directory:
        return None
    path = Path(directory)
    metadata_path = path / "banking_agent.json"
    if not metadata_path.is_file():
        raise ConfigError("Adapter is missing banking_agent.json; use the adapter saved by finetuning.train")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise ConfigError("Cannot read adapter metadata") from exc
    if not isinstance(metadata, dict):
        raise ConfigError("Adapter metadata must be a JSON object")
    prompt_hash = hashlib.sha256(CANONICAL_SYSTEM_PROMPT.encode()).hexdigest()
    if (metadata.get("contract") != CANONICAL_CONTRACT or metadata.get("base_model") != model
            or metadata.get("prompt_sha256") != prompt_hash):
        raise ConfigError("Adapter extraction contract or base model does not match the configuration")
    weights = sorted(path.glob("adapter_model*.safetensors"))
    config = path / "adapter_config.json"
    if not weights or not config.is_file():
        raise ConfigError("Adapter weights or adapter_config.json are missing")
    digest = hashlib.sha256()
    for file in [metadata_path, config, *weights]:
        digest.update(file.name.encode())
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return {"path": str(path.resolve()), "sha256": digest.hexdigest()}


class LocalModel:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.fingerprint = adapter_fingerprint(settings.adapter_path, settings.model)
        self._lock = threading.Lock()
        self._model = self._tokenizer = self._torch = None

    def _load(self):
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        except ImportError:
            raise ModelError("Local inference dependencies are missing; install requirements-finetune.txt on the GPU VM") from None
        cfg = self.settings
        cuda = torch.cuda.is_available() and cfg.local_device != "cpu"
        if cfg.local_device == "cuda" and not cuda:
            raise ModelError("CUDA is not available; check the VM GPU driver and PyTorch installation")
        if cfg.load_in_4bit and not cuda:
            raise ModelError("This application's 4-bit backend requires a CUDA GPU")
        dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16 if cuda else torch.float32
        kwargs = {"torch_dtype": dtype, "device_map": "auto" if cuda else "cpu", "trust_remote_code": False}
        if cfg.load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        try:
            tokenizer = AutoTokenizer.from_pretrained(cfg.model, trust_remote_code=False)
            model = AutoModelForCausalLM.from_pretrained(cfg.model, **kwargs)
            if cfg.adapter_path:
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, cfg.adapter_path, is_trainable=False)
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            model.eval()
        except (ImportError, OSError, ValueError, RuntimeError):
            raise ModelError("Cannot load the local model/adapter; check its path, dependencies, disk and GPU memory") from None
        self._torch, self._tokenizer, self._model = torch, tokenizer, model

    def complete(self, messages: list[dict], schema: dict) -> str:
        # A single loaded model serves the whole prediction run. Avoid concurrent generation.
        with self._lock:
            self._load()
            try:
                inputs = self._tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True,
                    return_tensors="pt", return_dict=True,
                ).to(self._model.device)
                with self._torch.inference_mode():
                    output = self._model.generate(
                        **inputs, max_new_tokens=self.settings.max_new_tokens,
                        do_sample=False, pad_token_id=self._tokenizer.pad_token_id,
                    )
                return self._tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
            except (ValueError, RuntimeError, OSError):
                raise ModelError("Local generation failed; check context length and GPU memory") from None
