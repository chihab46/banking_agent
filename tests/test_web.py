import contextlib
import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

from banking_agent.model import ModelError
from tests.test_conversation import FakeBank, ScriptedExtractor, fields
from web_demo.server import COOKIE, SCENARIOS, create_app, public_origin

WEB_AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ("fastapi", "httpx"))
if WEB_AVAILABLE:
    from fastapi.testclient import TestClient


@unittest.skipUnless(WEB_AVAILABLE, "Install requirements-web.txt and httpx to test the optional demo")
class WebTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.contexts = contextlib.ExitStack()
        self.addCleanup(self.contexts.close)
        self.frontend = Path(self.directory.name)
        (self.frontend / "index.html").write_text("<title>Darija Bank</title>")
        self.bank = FakeBank()

    def client(self, extractor=None):
        app = create_app(extractor or ScriptedExtractor([fields()] * 4), bank=self.bank,
                         today="2026-12-05", frontend=self.frontend,
                         model_info={"name": "test-model", "label": "UI test model"})
        client = self.contexts.enter_context(TestClient(app, headers={"Origin": "http://testserver"}))
        return client, app.state.service

    def start(self, client):
        response = client.post("/api/session", json={})
        self.assertEqual(response.status_code, 200, response.text)
        return response

    def wait_for_reply(self, client):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            response = client.get("/api/session")
            self.assertEqual(response.status_code, 200, response.text)
            snapshot = response.json()
            if not snapshot["busy"]:
                return snapshot
            time.sleep(.005)
        self.fail("Background inference did not complete")

    def test_real_conversation_policy_reaches_bank_actions_and_hides_profile(self):
        client, _ = self.client()
        self.start(client)
        response = client.post("/api/messages", json={"request_id": "one", "text": "Carte perdue"})
        self.assertEqual(response.status_code, 202, response.text)
        state = self.wait_for_reply(client)
        self.assertEqual(state["result"]["verification"], "verified")
        self.assertEqual(state["result"]["ticket_id"], "INC-00001")
        self.assertEqual([a["tool"] for a in state["actions"]], ["find_customer", "block_card", "create_ticket"])
        self.assertEqual(state["actions"][0]["result"], {"found": True})
        self.assertNotIn("cards", json.dumps(state))
        self.assertEqual([m["role"] for m in state["messages"]], ["user", "assistant"])

    def test_refresh_recovers_session_and_retries_do_not_duplicate_actions(self):
        client, _ = self.client()
        response = self.start(client)
        cookie = client.cookies.get(COOKIE)
        self.assertIn("HttpOnly", response.headers["set-cookie"])
        self.assertIn("SameSite=strict", response.headers["set-cookie"])
        payload = {"request_id": "network-retry", "text": "Carte perdue"}
        client.post("/api/messages", json=payload)
        self.wait_for_reply(client)
        again = client.post("/api/messages", json=payload)
        self.assertEqual(again.status_code, 202)
        self.assertEqual(len(again.json()["messages"]), 2)
        self.assertEqual(len(self.bank.calls), 3)
        self.start(client)
        self.assertEqual(client.cookies.get(COOKIE), cookie)
        self.assertEqual(len(client.get("/api/session").json()["messages"]), 2)
        different = client.post("/api/messages", json={**payload, "text": "Different content"})
        self.assertEqual(different.status_code, 409)

    def test_new_conversation_clears_browser_state_and_rotates_cookie(self):
        client, _ = self.client()
        self.start(client)
        cookie = client.cookies.get(COOKIE)
        client.post("/api/messages", json={"request_id": "one", "text": "Carte perdue"})
        self.wait_for_reply(client)
        response = client.post("/api/session", json={"reset": True})
        self.assertEqual(response.status_code, 200)
        self.assertNotEqual(cookie, client.cookies.get(COOKIE))
        self.assertEqual(response.json()["messages"], [])
        self.assertEqual(response.json()["actions"], [])
        self.assertIsNone(response.json()["result"])

    def test_sessions_are_isolated(self):
        client, _ = self.client()
        self.start(client)
        cookie = client.cookies.get(COOKIE)
        client.post("/api/messages", json={"request_id": "one", "text": "Carte perdue"})
        self.wait_for_reply(client)
        client.cookies.clear()
        self.start(client)
        self.assertNotEqual(client.cookies.get(COOKIE), cookie)
        self.assertEqual(client.get("/api/session").json()["messages"], [])

    def test_working_session_rejects_new_turn_and_reset_but_accepts_same_request(self):
        entered, release = threading.Event(), threading.Event()
        class SlowExtractor(ScriptedExtractor):
            def extract_details(self, *args, **kwargs):
                entered.set()
                release.wait(3)
                return super().extract_details(*args, **kwargs)
        client, _ = self.client(SlowExtractor([fields()]))
        self.addCleanup(release.set)
        self.start(client)
        payload = {"request_id": "slow", "text": "Carte perdue"}
        try:
            self.assertEqual(client.post("/api/messages", json=payload).status_code, 202)
            self.assertTrue(entered.wait(1))
            self.assertTrue(client.get("/api/session").json()["busy"])
            self.assertEqual(client.post("/api/messages", json=payload).status_code, 202)
            self.assertEqual(client.post("/api/messages", json={**payload, "request_id": "second"}).status_code, 409)
            self.assertEqual(client.post("/api/session", json={"reset": True}).status_code, 409)
        finally:
            release.set()
        self.wait_for_reply(client)
        self.assertEqual(len(self.bank.calls), 3)

    def test_model_failure_remains_visible_and_does_not_claim_a_bank_action(self):
        class BrokenExtractor:
            def extract_details(self, *args, **kwargs):
                raise ModelError("Local generation failed; check GPU memory")
        client, _ = self.client(BrokenExtractor())
        self.start(client)
        client.post("/api/messages", json={"request_id": "failed", "text": "Carte perdue"})
        state = self.wait_for_reply(client)
        self.assertIn("GPU memory", state["error"]["message"])
        self.assertEqual(state["actions"], [])
        self.assertIsNone(state["result"])
        self.assertEqual(self.bank.calls, [])

    def test_message_validation_origin_session_and_static_routing(self):
        client, _ = self.client()
        self.assertEqual(client.get("/").status_code, 200)
        self.assertEqual(client.get("/api/missing").status_code, 404)
        self.assertEqual(client.get("/api/session").status_code, 401)
        self.assertEqual(client.post("/api/session", json={}, headers={"Origin": "http://other-site"}).status_code, 403)
        self.assertEqual(client.post("/api/session", content="not-json").status_code, 400)
        self.assertEqual(client.post("/api/session", json={"reset": "yes"}).status_code, 422)
        self.start(client)
        for payload in (None, {}, {"request_id": "one", "text": " "}, {"request_id": "x" * 81, "text": "x"}, {"request_id": "one", "text": "x" * 8001}):
            self.assertEqual(client.post("/api/messages", content=json.dumps(payload), headers={"Content-Type": "application/json"}).status_code, 422)
        self.assertEqual(client.post("/api/messages", content="x" * 40001).status_code, 413)
        response = client.get("/api/info")
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(response.json()["bank"], "simulated")

    def test_demo_scenarios_match_shipped_customers(self):
        customers = json.loads(Path("data/bank_customers.json").read_text())
        for scenario in SCENARIOS:
            matches = [c for c in customers if c["cin"] in scenario["text"]]
            self.assertEqual(len(matches), 1, scenario["id"])
            customer = matches[0]
            for key in ("full_name", "phone"):
                self.assertIn(customer[key], scenario["text"])
            self.assertIn(customer["cards"][0]["last4"], scenario["text"])

    def test_cloud_shell_origin_works_through_http_backend_with_secure_cookie(self):
        origin = "https://8000-example.cloudshell.dev"
        app = create_app(ScriptedExtractor([fields()]), bank=self.bank, today="2026-12-05",
                         frontend=self.frontend, public_url=origin + "/")
        # Simulate TLS termination at Cloud Shell and an HTTP connection to the
        # backend over SSH. Keep a HTTPS browser cookie jar to test Secure cookies.
        @app.middleware("http")
        async def http_backend(request, call_next):
            request.scope["scheme"] = "http"
            return await call_next(request)
        client = self.contexts.enter_context(TestClient(app, base_url=origin, headers={"Origin": origin}))
        response = self.start(client)
        self.assertIn("Secure", response.headers["set-cookie"])
        self.assertEqual(client.post("/api/messages", json={"request_id": "proxied", "text": "Carte perdue"}).status_code, 202)
        state = self.wait_for_reply(client)
        self.assertEqual(state["result"]["verification"], "verified")
        self.assertEqual(state["result"]["ticket_id"], "INC-00001")
        self.assertEqual(client.post("/api/session", json={}, headers={"Origin": "https://another.cloudshell.dev"}).status_code, 403)

    def test_public_url_requires_one_explicit_origin(self):
        self.assertIsNone(public_origin(None))
        self.assertEqual(public_origin("https://EXAMPLE.com:443/"), "https://example.com")
        self.assertEqual(public_origin("http://localhost:8000"), "http://localhost:8000")
        for value in ("*", "https://host/path", "https://host/?authuser=0", "https://user:password@host", "ftp://host", "https://host#fragment"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                public_origin(value)


if __name__ == "__main__":
    unittest.main()
