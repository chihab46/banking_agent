"""Streamlit UI with shared inference and independent browser conversations."""
from __future__ import annotations

import argparse
import atexit
from dataclasses import asdict
import datetime as dt
import hashlib
import html
import json
from pathlib import Path
import uuid

import streamlit as st

from banking_agent.config import Settings, load_env
from banking_agent.conversation import simulated_bank
from banking_agent.extractor import Extractor, validate_input
from banking_agent.local_model import LocalModel
from banking_agent.model import ChatModel, ModelError
from web_demo.server import SCENARIOS
from web_demo.service import DemoService, ServiceError
from .preview import PREVIEW_NOTICE, PreviewModel


FIELD_LABELS = [("full_name", "Full name"), ("cin", "CIN"), ("phone", "Phone"), ("incident_type", "Incident"),
                ("incident_date", "Date"), ("card_last4", "Card"), ("amount_mad", "Amount"), ("city", "City")]
INCIDENTS = {"lost_card": "Lost card", "stolen_card": "Stolen card", "card_swallowed_atm": "ATM retained card",
             "unrecognized_transaction": "Unrecognized transaction", "failed_transfer": "Failed transfer"}
CSS = """
<style>
[data-testid="stMainBlockContainer"] {padding:4.5rem 1.75rem 2rem !important; max-width:1600px;}
[data-testid="stMainBlockContainer"] h1 {font-size:3rem; font-weight:750; line-height:1.15;}
h1,h2,h3 {color:#142e39; letter-spacing:-.025em;}
[data-testid="stVerticalBlock"] {gap:.65rem;}
[data-testid="stMainBlockContainer"] hr, [data-testid="stSidebar"] hr {margin:.75rem 0 !important;}
[data-testid="stAlertContainer"] {padding:.6rem .75rem !important;}
[data-testid="stCaptionContainer"] p {margin-bottom:0;}
div[data-testid="stSidebar"] {background:#f5f7f8;}
[data-testid="stSidebar"] button {min-height:44px;}
[data-testid="stSidebar"] button p {font-size:1rem; font-weight:600;}
.bank-brand {display:flex; align-items:center; gap:.85rem; font-size:1.65rem; font-weight:750; color:#142e39;}
.bank-diamond {display:inline-block; width:20px; height:20px; border-radius:2px; background:#15765e; transform:rotate(45deg);}
.bank-message {white-space:pre-wrap; overflow-wrap:anywhere; line-height:1.65;}
.bank-fields {width:100%; border-collapse:collapse; font-size:.88rem; margin-bottom:1rem;}
[data-testid="stMarkdownContainer"] .bank-fields td {border-bottom:1px solid #dae0e4; padding:.35rem .5rem; vertical-align:top; font-size:.95rem; line-height:1.3;}
.bank-fields td:first-child {width:36%; background:#f5f7f8; font-weight:600;}
.bank-fields td:last-child {overflow-wrap:anywhere; color:#145b49;}
.bank-welcome {color:#56636e; padding:2.5rem .5rem; line-height:1.8;}
@media (max-width:640px) {
  [data-testid="stMainBlockContainer"] {padding:4.5rem 1rem 2rem !important;}
  [data-testid="stMainBlockContainer"] h1 {font-size:2.25rem;}
}
</style>
"""


@st.cache_resource(show_spinner="Preparing the banking agent…")
def shared_service(preview: bool, identity: str, today: str | None, _settings: Settings | None):
    today = today or dt.date.today().isoformat()
    validate_input(["Streamlit demo"], today)
    if preview:
        extractor = Extractor(PreviewModel(), mode="canonical")
    else:
        model = LocalModel(_settings) if _settings.provider == "local" else ChatModel(_settings)
        extractor = Extractor(model, mode=_settings.extraction_mode)
    service = DemoService(extractor, simulated_bank(), today)
    atexit.register(service.close)
    return service


def current_session(service):
    with service.lock:
        token, session = service.start(st.session_state.get("bank_token"), False)
        st.session_state["bank_token"] = token
        return session


def reset_session(service):
    with service.lock:
        token, session = service.start(st.session_state.get("bank_token"), True)
        st.session_state["bank_token"] = token
        return session


def snapshot(service):
    with service.lock:
        return current_session(service).snapshot()


def field_text(key, value):
    if value is None:
        return "—"
    if key == "incident_type":
        return INCIDENTS.get(value, str(value))
    if key == "card_last4":
        return "•••• " + str(value)
    if key == "amount_mad":
        return f"{value:,.2f} MAD"
    return str(value)


def render_details(state):
    result = state["result"] or {}
    declaration = result.get("declaration", {})
    fields = declaration.get("fields", {})
    st.subheader("Incident details")
    if result.get("verification") == "verified":
        st.success("Identity verified", icon="✅")
    elif result.get("verification") == "failed":
        st.warning("Identity needs verification")
    else:
        st.info("Waiting for identity verification")
    if result.get("handed_off"):
        st.info("Sent to an advisor")
    rows = "".join(f'<tr><td>{label}</td><td dir="auto">{html.escape(field_text(key, fields.get(key)))}</td></tr>'
                   for key, label in FIELD_LABELS)
    st.markdown('<table class="bank-fields">' + rows + '</table>', unsafe_allow_html=True)
    count = sum(fields.get(key) is not None for key, _ in FIELD_LABELS)
    st.caption(f"{count} of 8 fields supplied")
    st.progress(count / 8)
    st.divider()
    st.subheader("Bank activity")
    if not state["actions"]:
        st.caption("Verified actions will appear here.")
    for action in state["actions"]:
        tool, outcome = action["tool"], action["result"]
        if tool == "find_customer":
            text, ok = ("Customer found" if outcome.get("found") else "Customer not found"), outcome.get("found")
        elif tool == "block_card":
            text, ok = ("Card already blocked" if outcome.get("already_blocked") else "Card blocked"), outcome.get("ok")
        elif tool == "create_ticket":
            text, ok = f"Ticket {outcome.get('ticket_id', 'creation failed')}", outcome.get("ok")
        else:
            text, ok = "Sent to an advisor", outcome.get("ok")
        if ok:
            st.success(text, icon="✅")
        else:
            st.error(text if tool == "find_customer" else f"Action failed: {tool}")
    with st.expander("Declaration JSON"):
        st.json({**declaration, "verification": result.get("verification", "pending"), "ticket_id": result.get("ticket_id")})


def main(argv=None):
    parser = argparse.ArgumentParser(description="Streamlit interface for Darija Bank")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--today")
    args = parser.parse_args(argv)
    st.set_page_config(page_title="Darija Bank · Streamlit", page_icon="💠", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    try:
        settings = None
        if not args.preview:
            load_env(args.env_file)
            settings = Settings.from_env()
        identity = hashlib.sha256(json.dumps(asdict(settings), sort_keys=True).encode()).hexdigest() if settings else "offline-preview-v1"
        service = shared_service(args.preview, identity, args.today, settings)
        state = snapshot(service)
    except (ValueError, OSError, ModelError, ServiceError) as exc:
        st.error(f"Could not prepare the agent: {exc}")
        st.stop()

    if args.preview:
        st.warning(PREVIEW_NOTICE, icon="ℹ️")
    else:
        label = "Fine-tuned model" if settings.adapter_path else "Local model" if settings.provider == "local" else "Hosted model"
        st.caption(f"{label} · {settings.model}")
    st.title("Darija Bank")
    st.write("Darija, Arabic and French. One conversation, a clear declaration.")

    with st.sidebar:
        st.markdown('<div class="bank-brand"><span class="bank-diamond" aria-hidden="true"></span>Darija Bank</div>', unsafe_allow_html=True)
        st.divider()
        st.subheader("Demo scenarios")
        for scenario in SCENARIOS:
            title = "ATM retained" if scenario["id"] == "atm" else scenario["title"]
            if st.button(f"{title} · {scenario['customer']}", key="scenario_" + scenario["id"],
                         use_container_width=True, disabled=state["busy"], type="primary" if scenario["id"] == "lost" else "secondary"):
                try:
                    session = reset_session(service) if state["messages"] else current_session(service)
                    service.submit(session, str(uuid.uuid4()), scenario["text"])
                    st.rerun()
                except ServiceError as exc:
                    st.error(str(exc))
        st.caption("Verified synthetic customers")
        st.write("")
        if st.button("New conversation", disabled=state["busy"], use_container_width=True):
            reset_session(service)
            st.rerun()
        st.download_button("Download session JSON", json.dumps(state, ensure_ascii=False, indent=2),
                           file_name="darija-bank-session.json", mime="application/json", use_container_width=True)
        st.divider()
        st.caption("Simulated bank · No real accounts")

    @st.fragment(run_every=1.0 if state["busy"] else None)
    def workspace():
        state = snapshot(service)
        if st.session_state.get("bank_was_busy", False) and not state["busy"]:
            st.session_state["bank_was_busy"] = False
            st.rerun()
        st.session_state["bank_was_busy"] = state["busy"]
        chat, details = st.columns([1.6, 1], gap="medium")
        with chat, st.container(border=True):
            st.subheader("Conversation")
            with st.container(height=535, border=False):
                if not state["messages"]:
                    st.markdown('<div class="bank-welcome">A little clarity. A lot of reassurance.<br>Choose a scenario or describe what happened.</div>', unsafe_allow_html=True)
                for message in state["messages"]:
                    with st.chat_message(message["role"]):
                        st.markdown('<div class="bank-message" dir="auto">' + html.escape(message["content"]) + '</div>', unsafe_allow_html=True)
                if state["busy"]:
                    start = dt.datetime.fromisoformat(state["started_at"])
                    elapsed = max(0, int((dt.datetime.now(dt.timezone.utc) - start).total_seconds()))
                    st.info(f"Your agent is working… {elapsed}s elapsed. The first real-model reply includes loading the model.")
                if state["error"]:
                    st.error(state["error"]["message"])
            text = st.chat_input("Choose a demo scenario to preview" if args.preview else "Describe your banking incident…",
                                 disabled=state["busy"] or args.preview, max_chars=8000)
            if text:
                try:
                    service.submit(current_session(service), str(uuid.uuid4()), text)
                    st.rerun()
                except ServiceError as exc:
                    st.error(str(exc))
        with details, st.container(border=True):
            render_details(state)

    workspace()
