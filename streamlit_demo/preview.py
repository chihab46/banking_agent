"""Explicit, offline example extraction for UI preview; never a trained model."""
from __future__ import annotations

import datetime as dt
import json

from banking_agent.model import ModelError
from data.banking_schema import FIELDS
from web_demo.server import SCENARIOS


PREVIEW_NOTICE = "Preview mode — scripted examples. No trained LLM is running."
PROFILES = [
    ("Hicham Skalli", "L22700", "0668772018", "3686", "lost_card", "french", None),
    ("Ayoub Bennani", "K533009", "0635444208", "6987", "stolen_card", "arabizi", None),
    ("سميرة التازي", "B967479", "0701965919", "5406", "card_swallowed_atm", "arabic", "Rabat"),
]


class PreviewModel:
    def complete(self, messages, schema):
        source = json.loads([message["content"] for message in messages if message["role"] == "user"][-1])
        turns = source["customer_turns"]
        index = next((i for i, scenario in enumerate(SCENARIOS) if turns == [scenario["text"]]), None)
        if index is None:
            raise ModelError("Preview supports the three supplied examples only. Connect a real model for free-form conversation.")
        name, cin, phone, card, incident, language, city = PROFILES[index]
        fields = dict.fromkeys(FIELDS)
        fields.update(full_name=name, cin=cin, phone=phone, card_last4=card,
                      incident_type=incident, city=city,
                      incident_date=(dt.date.fromisoformat(source["today"]) - dt.timedelta(days=1)).isoformat())
        return json.dumps({"in_scope": True, "language": language, "fields": fields}, ensure_ascii=False)
