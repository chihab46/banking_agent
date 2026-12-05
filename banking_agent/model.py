"""Standard-library client for Hugging Face and Chat Completions APIs."""
from __future__ import annotations

import json
import http.client
import math
import socket
import time
from urllib import error, request

from .config import Settings


class ModelError(RuntimeError):
    pass


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never forward a bearer token to a redirected endpoint.
        return None


class ChatModel:
    def __init__(self, settings: Settings):
        self.settings = settings

    def complete(self, messages: list[dict], schema: dict) -> str:
        cfg = self.settings
        payload = {"model": cfg.model, "messages": messages, "stream": False}
        if cfg.response_format == "json_schema":
            payload["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "banking_incident_spans", "strict": True, "schema": schema,
            }}
        elif cfg.response_format == "json_object":
            payload["response_format"] = {"type": "json_object"}
        if cfg.temperature is not None:
            payload["temperature"] = cfg.temperature
        # JSON/text endpoints also need the schema in their prompt.
        if cfg.response_format != "json_schema":
            payload["messages"] = [*messages, {"role": "system", "content":
                "Required JSON schema: " + json.dumps(schema, ensure_ascii=False)}]
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if cfg.api_key:
            headers["Authorization"] = "Bearer " + cfg.api_key
        req = request.Request(cfg.base_url.rstrip("/") + "/chat/completions",
                              data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers=headers)
        for attempt in range(cfg.max_retries + 1):
            try:
                opener = request.build_opener(_NoRedirect)
                with opener.open(req, timeout=cfg.timeout) as response:
                    raw = response.read(2_000_001)
                if len(raw) > 2_000_000:
                    raise ModelError("Model response exceeded the size limit")
                return self._content(raw)
            except error.HTTPError as exc:
                code = exc.code
                retry_after = exc.headers.get("Retry-After", "") if exc.headers else ""
                exc.close()
                retryable = code in (408, 409, 429) or 500 <= code <= 599
                if not retryable or attempt == cfg.max_retries:
                    hint = " Check token and model access." if code in (401, 403) else ""
                    if code == 400:
                        hint = " Check the model and LLM_RESPONSE_FORMAT supported by its provider."
                    raise ModelError(f"Model API returned HTTP {code}.{hint}") from None
                self._backoff(attempt, retry_after)
            except (error.URLError, TimeoutError, socket.timeout, ConnectionError, http.client.HTTPException):
                if attempt == cfg.max_retries:
                    raise ModelError("Model endpoint could not be reached or timed out") from None
                self._backoff(attempt)
        raise ModelError("Model request failed")

    @staticmethod
    def _backoff(attempt: int, retry_after: str = "") -> None:
        try:
            delay = min(max(float(retry_after), 0), 10) if retry_after else min(2 ** attempt, 8)
            if not math.isfinite(delay):
                delay = min(2 ** attempt, 8)
        except ValueError:
            delay = min(2 ** attempt, 8)
        time.sleep(delay)

    @staticmethod
    def _content(raw: bytes) -> str:
        try:
            body = json.loads(raw)
            choice = body["choices"][0]
            message = choice["message"]
            if message.get("refusal"):
                raise ModelError("Model refused the extraction request")
            if choice.get("finish_reason") == "length":
                raise ModelError("Model response was truncated")
            content = message.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ModelError("Model response contained no text")
            return content
        except (json.JSONDecodeError, UnicodeDecodeError, KeyError, IndexError, TypeError, AttributeError):
            raise ModelError("Model endpoint returned an invalid Chat Completions response") from None
