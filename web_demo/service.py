"""Shared background inference and conversation sessions for the demo UIs."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import datetime as dt
import logging
import secrets
import threading
import time

from banking_agent.conversation import Conversation
from banking_agent.model import ModelError

SESSION_TTL = 2 * 60 * 60
MAX_SESSIONS = 32
MAX_PENDING = 4
MAX_TURNS = 50
LOGGER = logging.getLogger(__name__)


class ServiceError(RuntimeError):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code, self.detail = status_code, detail


def timestamp() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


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
        with self.lock:
            old = self.get(old_token)
            if old and not reset:
                return old_token, old
            if old and old.busy:
                raise ServiceError(409, "Wait for the current reply before starting a new conversation.")
            if len(self.sessions) >= MAX_SESSIONS and not old:
                raise ServiceError(503, "The demo has reached its session limit. Try again later.")
            if old:
                del self.sessions[old_token]
            token = secrets.token_urlsafe(32)
            session = Session(Conversation(self.extractor, self.today, bank=self.bank))
            self.sessions[token] = session
            return token, session

    def submit(self, session: Session, request_id: str, text: str):
        with self.lock:
            if request_id in session.requests:
                if session.requests[request_id] != text:
                    raise ServiceError(409, "This request ID belongs to a different message.")
                return  # Network retries must not execute a bank action twice.
            if session.busy:
                raise ServiceError(409, "Your agent is still working on the previous message.")
            if len(session.requests) >= MAX_TURNS:
                raise ServiceError(409, "Start a new conversation to continue this demo.")
            if self.pending >= MAX_PENDING:
                raise ServiceError(503, "The model is busy with other conversations. Try again shortly.")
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
