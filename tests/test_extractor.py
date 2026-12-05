import json
import unittest

from data.banking_schema import FIELDS
from banking_agent.extractor import ExtractionError, Extractor, finalize
from banking_agent.prompts import EXAMPLES


class StubModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.messages = []

    def complete(self, messages, schema):
        self.messages.append(list(messages))
        return next(self.responses)


def proposal(**fields):
    return {"in_scope": True, "language": "french", "fields": {f: fields.get(f) for f in FIELDS}}


class ExtractionTests(unittest.TestCase):
    def test_complete_lost_card(self):
        user, answer = EXAMPLES[0]
        request = json.loads(user["content"])
        result = Extractor(StubModel([answer["content"]])).extract(request["customer_turns"], request["today"])
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["missing"], [])
        self.assertEqual(result["fields"], {
            "full_name": "Nadia Tazi", "cin": "AB123456", "phone": "0612345678",
            "incident_type": "lost_card", "incident_date": "2026-12-04", "amount_mad": None,
            "card_last4": "0042", "city": None,
        })
        self.assertNotIn("enregistr", result["reply"])

    def test_source_grounding_prevents_invented_values(self):
        p = proposal(full_name="Nadia Tazi", cin="AB123456", phone="0612345678", incident_type="lost_card",
                     incident_date="hier", card_last4="0042", city="Casablanca")
        result = finalize(p, ["J'ai perdu ma carte hier, CIN AB123456."], "2026-12-05")
        for field in ("full_name", "phone", "card_last4", "city"):
            self.assertIsNone(result["fields"][field])
        self.assertEqual(result["missing"], ["full_name", "phone", "card_last4"])
        self.assertEqual(result["reply"].count("?"), 1)

    def test_invalid_fields_are_cleared_then_missing_is_recomputed(self):
        p = proposal(full_name="Nadia Tazi", cin="AB12", phone="0512345678", incident_type="lost_card",
                     incident_date="2026-12-06", card_last4="42")
        result = finalize(p, ["Nadia Tazi AB12 0512345678 2026-12-06 42"], "2026-12-05")
        self.assertEqual(result["missing"], ["cin", "phone", "incident_date", "card_last4"])
        self.assertEqual(result["status"], "needs_clarification")

    def test_transfer_drops_card_and_keeps_optional_city(self):
        p = proposal(incident_type="failed_transfer", amount_mad="1.500 DH", card_last4="0042", city="Casa")
        result = finalize(p, ["virement 1.500 DH, carte 0042, Casa"], "2026-12-05")
        self.assertEqual(result["fields"]["amount_mad"], 1500)
        self.assertIsNone(result["fields"]["card_last4"])
        self.assertEqual(result["fields"]["city"], "Casablanca")

    def test_all_five_types_have_the_right_required_fields(self):
        base = {"full_name": "Sara Idrissi", "cin": "AB123456", "phone": "0612345678", "incident_date": "hier"}
        for incident, expected in {
            "lost_card": ["card_last4"], "stolen_card": ["card_last4"],
            "card_swallowed_atm": ["card_last4", "city"],
            "unrecognized_transaction": ["card_last4", "amount_mad"], "failed_transfer": ["amount_mad"],
        }.items():
            with self.subTest(incident=incident):
                result = finalize(proposal(**base, incident_type=incident),
                                  ["Sara Idrissi AB123456 0612345678 hier"], "2026-12-05")
                self.assertEqual(result["missing"], expected)

    def test_out_of_scope_clears_all_fields(self):
        p = proposal(cin="AB123456")
        p["in_scope"] = False
        result = finalize(p, ["Quels horaires ? CIN AB123456"], "2026-12-05")
        self.assertEqual(result["status"], "out_of_scope")
        self.assertEqual(result["fields"], dict.fromkeys(FIELDS))
        self.assertEqual(result["missing"], [])

    def test_multiturn_correction_and_distractor_contract(self):
        turns = ["Virement de 1500 DH hier. Mon solde est de 38000 DH.", "Non, le montant correct est 250,50 DH."]
        p = proposal(incident_type="failed_transfer", amount_mad="250,50 DH", incident_date="hier")
        model = StubModel([json.dumps(p)])
        result = Extractor(model).extract(turns, "2026-12-05")
        self.assertEqual(result["fields"]["amount_mad"], 250.5)
        self.assertEqual(json.loads(model.messages[0][-1]["content"])["customer_turns"], turns)
        self.assertNotIn(38000, result["fields"].values())

    def test_model_output_is_retried_then_rejected(self):
        p = proposal(incident_type="lost_card")
        model = StubModel(["not json", json.dumps(p)])
        self.assertEqual(Extractor(model).extract(["carte perdue"], "2026-12-05")["status"], "needs_clarification")
        self.assertEqual(len(model.messages), 2)
        with self.assertRaises(ExtractionError):
            Extractor(StubModel(["{}", "{}"])).extract(["carte perdue"], "2026-12-05")

    def test_invalid_input_fails_before_calling_model(self):
        model = StubModel([])
        for turns, today in (([], "2026-12-05"), (["hello"], "2026-02-30"), ([""], "2026-12-05")):
            with self.assertRaises(ValueError):
                Extractor(model).extract(turns, today)
        self.assertEqual(model.messages, [])

    def test_all_curated_spans_are_grounded_and_normalizable(self):
        for user, assistant in EXAMPLES:
            request = json.loads(user["content"])
            p = json.loads(assistant["content"])
            result = finalize(p, request["customer_turns"], request["today"])
            for field, raw in p["fields"].items():
                if raw is not None:
                    with self.subTest(field=field, raw=raw):
                        self.assertIsNotNone(result["fields"][field])
