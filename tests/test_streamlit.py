import importlib.util
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from banking_agent.config import Settings
from banking_agent.conversation import Conversation
from banking_agent.extractor import Extractor
from banking_agent.model import ModelError
from data import bank_tools
from streamlit_demo.launcher import command
from streamlit_demo.preview import PREVIEW_NOTICE, PreviewModel
from tests.test_conversation import FakeBank, ScriptedExtractor, fields
from web_demo.server import SCENARIOS
from web_demo.service import DemoService

STREAMLIT_AVAILABLE = importlib.util.find_spec("streamlit") is not None
if STREAMLIT_AVAILABLE:
    from streamlit.testing.v1 import AppTest


class PreviewTests(unittest.TestCase):
    def test_three_preview_cases_use_grounded_fields_and_real_simulated_tools(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(bank_tools, "LOG_PATH", str(Path(directory) / "actions.jsonl")):
            for index, scenario in enumerate(SCENARIOS):
                bank_tools.reset()
                conversation = Conversation(Extractor(PreviewModel(), mode="canonical"), "2026-12-05", bank=bank_tools)
                result = conversation.handle(scenario["text"])
                self.assertEqual(result.declaration["status"], "complete")
                self.assertEqual(result.verification, "verified")
                self.assertTrue(result.ticket_id)
                tools = [action["tool"] for action in result.actions]
                self.assertEqual("block_card" in tools, index < 2)
                self.assertEqual(result.declaration["fields"]["incident_date"], "2026-12-04")

    def test_preview_rejects_free_form_requests_without_claiming_model_inference(self):
        with self.assertRaisesRegex(ModelError, "Preview supports"):
            Extractor(PreviewModel(), mode="canonical").extract(["Find someone else"], "2026-12-05")

    def test_launcher_cloud_shell_is_explicit_and_uses_documented_proxy_flags(self):
        args = SimpleNamespace(host="127.0.0.1", port=8000, env_file=Path(".env"), preview=True, cloud_shell=True, today=None)
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(ValueError, "plain Cloud Shell"):
            command(args)
        with patch.dict(os.environ, {"WEB_HOST": "example.cloudshell.dev"}, clear=True):
            cmd = command(args)
        self.assertIn("--preview", cmd)
        self.assertIn("--server.enableXsrfProtection=false", cmd)
        self.assertIn("--browser.serverAddress=localhost", cmd)
        args.cloud_shell = False
        self.assertNotIn("--server.enableXsrfProtection=false", command(args))


@unittest.skipUnless(STREAMLIT_AVAILABLE, "Install requirements-streamlit.txt for native UI tests")
class StreamlitAppTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.log_patch = patch.object(bank_tools, "LOG_PATH", str(Path(self.directory.name) / "actions.jsonl"))
        self.log_patch.start()
        self.addCleanup(self.log_patch.stop)
        bank_tools.reset()

    def wait(self, service):
        deadline = time.monotonic() + 3
        while service.pending and time.monotonic() < deadline:
            time.sleep(.005)
        self.assertEqual(service.pending, 0)

    def test_preview_screen_and_scenario_reruns_do_not_repeat_actions(self):
        import streamlit_demo.app as ui
        ui.shared_service.clear()
        self.addCleanup(ui.shared_service.clear)
        with patch.object(ui, "load_env", side_effect=AssertionError("Preview must not read credentials")):
            app = AppTest.from_string("from streamlit_demo.app import main\nmain(['--preview', '--today', '2026-12-05'])").run()
            self.assertEqual(len(app.exception), 0)
            self.assertIn(PREVIEW_NOTICE, [element.value for element in app.warning])
            self.assertTrue(app.chat_input[0].disabled)
            app.button(key="scenario_lost").click().run()
            service = ui.shared_service(True, "offline-preview-v1", "2026-12-05", None)
            self.wait(service)
            app.run()
            self.assertEqual(len(app.exception), 0)
            self.assertIn("Identity verified", [element.value for element in app.success])
            self.assertEqual(len(app.chat_message), 2)
            before = Path(bank_tools.LOG_PATH).read_text().splitlines()
            self.assertEqual(len(before), 3)
            app.run()
            self.assertEqual(Path(bank_tools.LOG_PATH).read_text().splitlines(), before)
            next(button for button in app.button if button.label == "New conversation").click().run()
            self.assertEqual(len(app.chat_message), 0)

    def test_real_mode_uses_the_conversation_service_and_accepts_free_form_chat(self):
        import streamlit_demo.app as ui
        bank = FakeBank()
        service = DemoService(ScriptedExtractor([fields()]), bank, "2026-12-05")
        self.addCleanup(service.close)
        settings = Settings(model="controlled-test-model", base_url="http://localhost/v1", provider="custom", extraction_mode="canonical")
        with patch.object(ui, "shared_service", return_value=service), patch.object(ui, "load_env"), \
                patch.object(ui.Settings, "from_env", return_value=settings):
            app = AppTest.from_string("from streamlit_demo.app import main\nmain([])").run()
            self.assertEqual(len(app.exception), 0)
            self.assertFalse(app.chat_input[0].disabled)
            self.assertNotIn(PREVIEW_NOTICE, [element.value for element in app.warning])
            app.chat_input[0].set_value("Déclaration complète").run()
            self.wait(service)
            app.run()
            self.assertEqual(len(app.exception), 0)
            self.assertIn("Identity verified", [element.value for element in app.success])
            self.assertEqual([call[0] for call in bank.calls], ["find_customer", "block_card", "create_ticket"])
            app.run()
            self.assertEqual(len(bank.calls), 3)


if __name__ == "__main__":
    unittest.main()
