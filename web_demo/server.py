"""Optional, single-process web demo around the existing Level 3 agent.

One model instance and one inference worker serve all browser sessions. Requests
are accepted immediately and polled, so slow GPU generation survives a refresh.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
import datetime as dt
import logging
from pathlib import Path
import secrets
import threading
import time
from urllib.parse import urlsplit

from banking_agent.config import Settings, load_env
from banking_agent.conversation import Conversation, simulated_bank
from banking_agent.extractor import Extractor, validate_input
from banking_agent.local_model import LocalModel
from banking_agent.model import ChatModel, ModelError


FRONTEND = Path(__file__).resolve().parent.parent / "frontend" / "dist"
COOKIE = "darija_demo_session"
SESSION_TTL = 2 * 60 * 60
MAX_SESSIONS = 32
MAX_PENDING = 4
MAX_TURNS = 50
LOGGER = logging.getLogger(__name__)

SCENARIOS = [
    {"id": "lost", "title": "Lost card", "customer": "Hicham", "language": "Français", "icon": "card",
     "text": "J'ai perdu ma carte hier. Je m'appelle Hicham Skalli. Ma CIN est L22700. Mon téléphone est 0668772018. Ma carte se termine par 3686."},
    {"id": "stolen", "title": "Stolen card", "customer": "Ayoub", "language": "Darija", "icon": "lock",
     "text": "Salam, smiti Ayoub Bennani. CIN dyali K533009, téléphone 0635444208. Tser9at li l carte lbare7, katsali b 6987."},
    {"id": "atm", "title": "ATM retained card", "customer": "Samira", "language": "العربية", "icon": "atm",
     "text": "السلام، سميتي سميرة التازي. رقم البطاقة الوطنية ديالي B967479 ورقم الهاتف 0701965919. البارح شد ليا الصراف الآلي الكارط فمدينة الرباط، وآخر 4 أرقام ديالها 5406."},
]


def timestamp() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def public_origin(value: str | None) -> str | None:
    if value is None:
        return None
    parsed = urlsplit(value)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
        raise ValueError("public-url must be an HTTP(S) origin without credentials, path, query or fragment")
    host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
    port = parsed.port
    if port is not None and port != {"http": 80, "https": 443}[parsed.scheme]:
        host += f":{port}"
    return f"{parsed.scheme}://{host}"


@dataclass
class Session:
    conversation: Conversation
    touched: float = field(default_factory=time.monotonic)
    messages: list[dict] = field(default_factory=list)
    actions: list[dict] = field(default_factory=list)
    requests: dict[str, str] = field(default_factory=dict)
    busy: bool = False
    started_at: str | None = None
    error: dict | None = None

    def snapshot(self) -> dict:
        result = self.conversation.last_result
        return {
            "messages": list(self.messages), "actions": list(self.actions),
            "result": asdict(result) if result else None,
            "busy": self.busy, "started_at": self.started_at, "error": self.error,
        }


class DemoService:
    def __init__(self, extractor, bank, today: str):
        self.extractor, self.bank, self.today = extractor, bank, today
        self.sessions: dict[str, Session] = {}
        self.lock = threading.RLock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="banking-demo")
        self.pending = 0

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)

    def _prune(self):
        cutoff = time.monotonic() - SESSION_TTL
        expired = [key for key, session in self.sessions.items() if not session.busy and session.touched < cutoff]
        for key in expired:
            del self.sessions[key]

    def get(self, token: str | None) -> Session | None:
        self._prune()
        session = self.sessions.get(token)
        if session:
            session.touched = time.monotonic()
        return session

    def start(self, old_token: str | None, reset: bool) -> tuple[str, Session]:
        from fastapi import HTTPException
        with self.lock:
            old = self.get(old_token)
            if old and not reset:
                return old_token, old
            if old and old.busy:
                raise HTTPException(409, "Wait for the current reply before starting a new conversation.")
            if len(self.sessions) >= MAX_SESSIONS and not old:
                raise HTTPException(503, "The demo has reached its session limit. Try again later.")
            if old:
                del self.sessions[old_token]
            token = secrets.token_urlsafe(32)
            session = Session(Conversation(self.extractor, self.today, bank=self.bank))
            self.sessions[token] = session
            return token, session

    def submit(self, session: Session, request_id: str, text: str):
        from fastapi import HTTPException
        with self.lock:
            if request_id in session.requests:
                if session.requests[request_id] != text:
                    raise HTTPException(409, "This request ID belongs to a different message.")
                return  # Network retries must not execute a bank action twice.
            if session.busy:
                raise HTTPException(409, "Your agent is still working on the previous message.")
            if len(session.requests) >= MAX_TURNS:
                raise HTTPException(409, "Start a new conversation to continue this demo.")
            if self.pending >= MAX_PENDING:
                raise HTTPException(503, "The model is busy with other conversations. Try again shortly.")
            session.requests[request_id] = text
            session.messages.append({"id": request_id, "role": "user", "content": text, "at": timestamp()})
            session.busy, session.error = True, None
            session.started_at = timestamp()
            self.pending += 1
            self.executor.submit(self._reply, session, request_id, text)

    def _reply(self, session: Session, request_id: str, text: str):
        try:
            result = session.conversation.handle(text)
            with self.lock:
                session.messages.append({"id": request_id + "-reply", "role": "assistant", "content": result.reply, "at": timestamp()})
                session.actions.extend({**action, "id": f"{request_id}-{i}", "at": timestamp()}
                                       for i, action in enumerate(result.actions))
        except (ModelError, ValueError, OSError) as exc:
            with self.lock:
                session.error = {"message": str(exc), "text": text, "request_id": request_id}
        except Exception:
            LOGGER.exception("Unexpected error in the web demo")
            with self.lock:
                session.error = {"message": "The agent could not complete this message. Check the server log and try again.",
                                 "text": text, "request_id": request_id}
        finally:
            with self.lock:
                session.busy = False
                session.touched = time.monotonic()
                self.pending -= 1


def create_app(extractor, *, bank=None, today: str | None = None,
               frontend: Path = FRONTEND, model_info: dict | None = None, public_url: str | None = None):
    # Imports stay optional: the CLI, extraction and training need no web stack.
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse
    from fastapi.staticfiles import StaticFiles

    today = today or dt.date.today().isoformat()
    validate_input(["web demo"], today)
    browser_origin = public_origin(public_url)
    service = DemoService(extractor, bank if bank is not None else simulated_bank(), today)

    @asynccontextmanager
    async def lifespan(app):
        yield
        service.close()

    app = FastAPI(title="Darija Bank demo", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.service = service

    @app.middleware("http")
    async def same_origin(request: Request, call_next):
        # Browser mutations must originate from this app, including when tunneled.
        if request.method == "POST":
            origin = request.headers.get("origin")
            expected = browser_origin or str(request.base_url).rstrip("/")
            if origin != expected:
                return JSONResponse({"detail": "Open the demo page on this server before sending a message."}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    # FastAPI resolves endpoint annotations against module globals; Request is an
    # optional import, so use explicit dependencies through unannotated wrappers
    # with the concrete annotation set before registering routes.
    def current(request):
        with service.lock:
            session = service.get(request.cookies.get(COOKIE))
            if session is None:
                raise HTTPException(401, "This demo session expired. Start a new conversation.")
            return session

    async def info():
        return {"today": today, "bank": "simulated", "model": model_info or {}, "scenarios": SCENARIOS}

    async def start(request):
        try:
            body = await request.json()
        except ValueError:
            raise HTTPException(400, "Send a JSON object.") from None
        if not isinstance(body, dict) or type(body.get("reset", False)) is not bool:
            raise HTTPException(422, "reset must be true or false.")
        token, session = service.start(request.cookies.get(COOKIE), body.get("reset", False))
        with service.lock:
            response = JSONResponse(session.snapshot())
        response.set_cookie(COOKIE, token, httponly=True, samesite="strict", max_age=SESSION_TTL,
                            secure=(browser_origin or str(request.base_url)).startswith("https://"))
        return response

    async def snapshot(request):
        with service.lock:
            return current(request).snapshot()

    async def message(request):
        # Bound request bodies before parsing; no credentials or model options
        # can be supplied by the browser.
        size = 0
        chunks = []
        async for chunk in request.stream():
            size += len(chunk)
            if size > 40_000:
                raise HTTPException(413, "The message is too long.")
            chunks.append(chunk)
        import json
        import re
        try:
            body = json.loads(b"".join(chunks))
        except (ValueError, UnicodeDecodeError):
            raise HTTPException(400, "Send a JSON object.") from None
        text = body.get("text") if isinstance(body, dict) else None
        request_id = body.get("request_id") if isinstance(body, dict) else None
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= 8_000:
            raise HTTPException(422, "Write a message between 1 and 8,000 characters.")
        if not isinstance(request_id, str) or not re.fullmatch(r"[A-Za-z0-9-]{1,80}", request_id):
            raise HTTPException(422, "A valid request ID is required.")
        with service.lock:
            session = current(request)
            service.submit(session, request_id, text.strip())
            return JSONResponse(session.snapshot(), status_code=202)

    app.add_api_route("/api/info", info, methods=["GET"])
    for path, handler, methods in [("/api/session", start, ["POST"]),
                                    ("/api/session", snapshot, ["GET"]),
                                    ("/api/messages", message, ["POST"])]:
        handler.__annotations__["request"] = Request
        app.add_api_route(path, handler, methods=methods)

    async def unknown_api():
        raise HTTPException(404, "Unknown API route.")
    app.add_api_route("/api/{path:path}", unknown_api, methods=["GET", "POST"])
    if frontend.is_dir():
        app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Darija Bank hackathon web demo")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--today", default=dt.date.today().isoformat())
    parser.add_argument("--public-url", help="Browser origin for an HTTPS proxy, such as Cloud Shell Web Preview")
    args = parser.parse_args(argv)
    try:
        import uvicorn
        if not (FRONTEND / "index.html").is_file():
            raise ValueError("Build the interface first: npm --prefix frontend ci && npm --prefix frontend run build")
        load_env(args.env_file)
        settings = Settings.from_env()
        model = LocalModel(settings) if settings.provider == "local" else ChatModel(settings)
        extractor = Extractor(model, mode=settings.extraction_mode)
        label = "Fine-tuned model" if settings.adapter_path else "Local model" if settings.provider == "local" else "Hosted model"
        app = create_app(extractor, today=args.today, public_url=args.public_url,
                         model_info={"name": settings.model, "label": label, "provider": settings.provider})
        print(f"Darija Bank demo: http://{args.host}:{args.port} — simulated bank, model loads on the first message", flush=True)
        if args.public_url:
            print(f"Browser URL: {public_origin(args.public_url)}", flush=True)
        uvicorn.run(app, host=args.host, port=args.port, workers=1, proxy_headers=False)
        return 0
    except ImportError:
        print("Install the web server dependencies: python -m pip install -r requirements-web.txt")
        return 1
    except (OSError, ValueError, ModelError) as exc:
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
