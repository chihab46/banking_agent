"""Stateful declaration collection and deterministic verification/action policy."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Protocol

from data.banking_schema import APPLICABLE_BY_TYPE, FIELDS, normalize_field, required_fields, validate_fields

from .extractor import Extractor, question_for


class Bank(Protocol):
    def find_customer(self, cin: str) -> dict: ...
    def block_card(self, cin: str, card_last4: str) -> dict: ...
    def create_ticket(self, declaration: dict, today: str) -> dict: ...
    def escalate_to_human(self, reason: str, cin: str | None = None) -> dict: ...


def simulated_bank():
    from data import bank_tools
    return bank_tools


_TEXT = {
    "french": {
        "verify_cin": "Je n'ai pas pu vérifier votre identité. Pouvez-vous vérifier votre numéro de CIN ?",
        "verify_identity": "Les informations ne correspondent pas au dossier. Pouvez-vous vérifier votre numéro de téléphone ?",
        "verify_card": "Cette carte ne correspond pas au dossier. Pouvez-vous vérifier ses quatre derniers chiffres ?",
        "blocked": "La carte se terminant par {last4} est bloquée.",
        "ticket": "Votre déclaration est enregistrée sous le numéro {ticket}.",
        "handoff": "Votre dossier est transmis à un conseiller qui vous rappellera.",
        "failed_handoff": "La transmission a échoué. Veuillez contacter votre conseiller bancaire.",
        "complete": "Merci, les informations nécessaires à votre déclaration sont complètes.",
    },
    "arabizi": {
        "verify_cin": "Ma 9dertch nverifyi lhowiya. 3afak, wach t9der t2kked numéro dyal CIN dyalk ?",
        "verify_identity": "Lma3loumat ma tatab9atch m3a dossier. 3afak, t2kked numéro dyal téléphone dyalk ?",
        "verify_card": "Had l carte ma tatab9atch m3a dossier. 3afak, t2kked akhir 4 ar9am dyalha ?",
        "blocked": "L carte li katsali b {last4} tblokat.",
        "ticket": "Tasri7 dyalk tsjjel b numéro {ticket}.",
        "handoff": "Dossier dyalk t7awwel l mostachar, ghadi y3ayet lik.",
        "failed_handoff": "Ma t7awwelch dossier. 3afak twasel m3a mostachar dyal lbank.",
        "complete": "Choukran, lma3loumat li khasin ltasri7 dyalk kamlin.",
    },
    "arabic": {
        "verify_cin": "ما قدرتش نتحقق من الهوية. عافاك تقدر تتأكد من رقم البطاقة الوطنية ديالك؟",
        "verify_identity": "المعلومات ما تطابقاتش مع الملف. عافاك تقدر تتأكد من رقم التيليفون ديالك؟",
        "verify_card": "هاد الكارط ما تطابقاتش مع الملف. عافاك تقدر تتأكد من آخر 4 أرقام ديالها؟",
        "blocked": "تبلوكات الكارط اللي كتسالي ب {last4}.",
        "ticket": "تسجل التصريح ديالك بالرقم {ticket}.",
        "handoff": "تحول الملف ديالك لمستشار وغادي يتاصل بيك.",
        "failed_handoff": "ما تحولش الملف. عافاك تواصل مع المستشار البنكي ديالك.",
        "complete": "شكرا، المعلومات اللازمة للتصريح ديالك كاملة.",
    },
}

_CORRECTION = re.compile(r"ghle?tt|ghl[ae]t|s7i7|corrig|tromp|plut[oô]t|غلط|الصحيح|لا لا|\bnon\b|la la", re.I)
_LABELS = {
    "cin": r"\bcin\b|البطاقة الوطنية",
    "phone": r"t[eé]l[eé]phone|t[eé]l|tilifon|numro|t[eé]l[eé]fon|التليفون|التيليفون|نمرتي|هاتف",
    "card_last4": r"last.?4|derniers? chiffres|akhir.?4|آخر.?4|كتسالي|katsali",
    "full_name": r"nom|smiti|سمية|سميتي|الاسم",
    "incident_date": r"date|fo9ach|تاريخ|نهار",
    "amount_mad": r"montant|mablagh|ch7al|مبلغ|المبلغ",
    "city": r"ville|mdina|مدينة",
}


@dataclass
class TurnResult:
    declaration: dict
    reply: str
    language: str
    verification: str = "pending"
    actions: list[dict] = field(default_factory=list)
    ticket_id: str | None = None
    handed_off: bool = False


class Conversation:
    def __init__(self, extractor: Extractor, today: str, *, bank: Bank | None = None):
        self.extractor, self.today, self.bank = extractor, today, bank
        self.turns: list[str] = []
        self.fields = dict.fromkeys(FIELDS)
        self.pending_field: str | None = None
        self.language = "french"
        self.verification = "pending"
        self.retry_reason: str | None = None
        self.profile: dict | None = None
        self.profile_cin: str | None = None
        self.blocked: set[tuple[str, str]] = set()
        self.ticket_id: str | None = None
        self.ticket_fields: dict | None = None
        self.handed_off = False
        self.handoff_ok = False
        self.last_result: TurnResult | None = None

    def _declaration(self) -> dict:
        if self.fields["incident_type"] in APPLICABLE_BY_TYPE:
            applicable = APPLICABLE_BY_TYPE[self.fields["incident_type"]]
            for field in FIELDS:
                if field not in applicable:
                    self.fields[field] = None
        for field in validate_fields(self.fields, self.today):
            self.fields[field] = None
        missing = [f for f in required_fields(self.fields["incident_type"]) if self.fields[f] is None]
        return {"status": "needs_clarification" if missing else "complete", "fields": dict(self.fields), "missing": missing}

    def _call(self, actions: list, tool: str, **arguments) -> dict:
        try:
            result = getattr(self.bank, tool)(**arguments)
        except (OSError, RuntimeError, ValueError):
            result = {"ok": False, "error": "bank tool unavailable"}
        if not isinstance(result, dict):
            result = {"ok": False, "error": "invalid bank response"}
        # Customer-visible state contains action results, never the customer profile.
        actions.append({"tool": tool, "result": result if tool != "find_customer" else {"found": bool(result.get("found"))}})
        return result

    def _handoff(self, actions: list, reason: str) -> str:
        if not self.handed_off:
            result = self._call(actions, "escalate_to_human", reason=reason, cin=self.fields["cin"])
            self.handoff_ok = bool(result.get("ok"))
            self.handed_off = True
        return _TEXT[self.language]["handoff" if self.handoff_ok else "failed_handoff"]

    def _verification_failure(self, reason: str, pending: str, actions: list) -> str:
        self.verification = "failed"
        if self.retry_reason is not None:
            self.pending_field = None
            return self._handoff(actions, "Identity/card verification failed after one correction attempt")
        self.retry_reason = reason
        self.pending_field = pending
        return _TEXT[self.language]["verify_" + reason]

    def _verify(self, actions: list) -> str | None:
        fields = self.fields
        cin = fields["cin"]
        if not cin:
            if self.retry_reason:
                return self._handoff(actions, "Identity verification could not be completed after correction")
            return None
        if self.profile is None or self.profile_cin != cin or self.retry_reason:
            self.profile = self._call(actions, "find_customer", cin=cin)
            self.profile_cin = cin
        profile = self.profile
        if profile.get("ok") is False:
            self.verification = "failed"
            return self._handoff(actions, "Customer records service unavailable")
        if not profile.get("found"):
            return self._verification_failure("cin", "cin", actions)
        matches = any(fields[f] is not None and normalize_field(f, fields[f]) == normalize_field(f, profile.get(f))
                      for f in ("full_name", "phone"))
        if not matches:
            if fields["full_name"] is None and fields["phone"] is None and not self.retry_reason:
                return None
            return self._verification_failure("identity", "phone", actions)
        card = fields["card_last4"]
        if card and card not in [item.get("last4") for item in profile.get("cards", [])]:
            return self._verification_failure("card", "card_last4", actions)
        if fields["incident_type"] != "failed_transfer" and not card:
            # Identity matches, but ownership cannot be confirmed until a card is supplied.
            self.verification = "pending"
            self.retry_reason = None
            return None
        self.verification = "verified"
        self.retry_reason = None
        return None

    def _collect_question(self, missing: list[str]) -> str:
        priority = ["incident_type", "cin", "full_name", "card_last4", "phone", "incident_date", "amount_mad", "city"] if self.bank else missing
        self.pending_field = next(f for f in priority if f in missing)
        return question_for(self.pending_field, self.language)

    def handle(self, text: str) -> TurnResult:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("A customer message is required")
        if self.handed_off and self.last_result:
            return TurnResult(self.last_result.declaration, _TEXT[self.language]["handoff" if self.handoff_ok else "failed_handoff"],
                              self.language, self.verification, ticket_id=self.ticket_id, handed_off=True)
        candidate_turns = [*self.turns, text]
        details = self.extractor.extract_details(candidate_turns, self.today, context={
            "known_fields": self.fields, "pending_field": self.pending_field,
            "conversation_language": self.language,
        })
        self.turns = candidate_turns  # Commit the turn only after successful extraction.
        self.language = details.language
        declaration = details.declaration
        actions: list[dict] = []
        if declaration["status"] == "out_of_scope":
            # Preserve an active declaration while redirecting a side request.
            result = TurnResult(declaration, declaration["reply"], self.language, self.verification, ticket_id=self.ticket_id)
            self.last_result = result
            return result
        correction = bool(_CORRECTION.search(text))
        previous_fields = dict(self.fields)
        for name, value in declaration["fields"].items():
            invalidate = correction and (name == self.pending_field or re.search(_LABELS.get(name, r"(?!)"), text, re.I))
            proposed = details.proposed_fields.get(name)
            invalid_answer = proposed is not None and (name == self.pending_field or isinstance(proposed, str) and proposed in text)
            if value is not None or invalid_answer or invalidate:
                self.fields[name] = value
        if any(self.fields[f] != previous_fields[f] for f in ("cin", "full_name", "phone", "card_last4", "incident_type")):
            self.verification = "pending"
        declaration = self._declaration()
        messages = []
        if self.bank:
            if self.ticket_id and self.fields != self.ticket_fields:
                messages.append(self._handoff(actions, "Customer corrected a declaration after ticket creation; manual update required"))
            else:
                verification_reply = self._verify(actions)
                if verification_reply:
                    messages.append(verification_reply)
                elif self.verification == "verified":
                    card_key = (self.fields["cin"], self.fields["card_last4"])
                    if self.fields["incident_type"] in ("lost_card", "stolen_card", "unrecognized_transaction") and card_key not in self.blocked:
                        blocked = self._call(actions, "block_card", cin=card_key[0], card_last4=card_key[1])
                        if blocked.get("ok"):
                            self.blocked.add(card_key)
                            messages.append(_TEXT[self.language]["blocked"].format(last4=card_key[1]))
                        else:
                            messages.append(self._handoff(actions, "Verified card could not be blocked"))
                    if not self.handed_off and declaration["status"] == "complete" and not self.ticket_id:
                        ticket = self._call(actions, "create_ticket", declaration=dict(self.fields), today=self.today)
                        if ticket.get("ok") and ticket.get("ticket_id"):
                            self.ticket_id = ticket["ticket_id"]
                            self.ticket_fields = dict(self.fields)
                        else:
                            messages.append(self._handoff(actions, "Verified declaration could not be ticketed"))
                    if self.ticket_id:
                        messages.append(_TEXT[self.language]["ticket"].format(ticket=self.ticket_id))
                        if self.fields["amount_mad"] is not None and self.fields["amount_mad"] > 10000:
                            messages.append(self._handoff(actions, "Incident amount exceeds 10000 MAD"))
        if not self.handed_off and self.retry_reason is None:
            if declaration["missing"]:
                messages.append(self._collect_question(declaration["missing"]))
            else:
                self.pending_field = None
                if not self.bank:
                    messages.append(_TEXT[self.language]["complete"])
        reply = " ".join(messages)
        declaration["reply"] = reply
        result = TurnResult(declaration, reply, self.language, self.verification, actions, self.ticket_id, self.handed_off)
        self.last_result = result
        return result
