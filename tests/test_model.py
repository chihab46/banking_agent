import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from banking_agent.config import ConfigError, Settings, load_env
from banking_agent.model import ChatModel, ModelError
from banking_agent.prompts import proposal_schema


class ConfigurationTests(unittest.TestCase):
    @patch.dict(os.environ, {"HF_TOKEN": "private-token", "LLM_MODEL": "example/model"}, clear=True)
    def test_huggingface_defaults_and_secret_repr(self):
        cfg = Settings.from_env()
        self.assertEqual(cfg.base_url, "https://router.huggingface.co/v1")
        self.assertEqual(cfg.api_key, "private-token")
        self.assertNotIn("private-token", repr(cfg))

    @patch.dict(os.environ, {"HF_TOKEN": "private-token", "LLM_MODEL": "local", "LLM_BASE_URL": "http://localhost:8000/v1"}, clear=True)
    def test_hf_token_is_not_forwarded_to_custom_host(self):
        self.assertEqual(Settings.from_env().api_key, "")

    @patch.dict(os.environ, {}, clear=True)
    def test_missing_credentials_and_bad_settings_fail_early(self):
        with self.assertRaises(ConfigError):
            Settings.from_env()
        for kwargs in ({"model": ""}, {"base_url": "https://token@example.org/v1"},
                       {"timeout": float("nan")}, {"response_format": "unknown"}):
            values = {"model": "test", "base_url": "http://localhost/v1", **kwargs}
            with self.assertRaises(ConfigError):
                Settings(**values)

    @patch.dict(os.environ, {"LLM_MODEL": "exported"}, clear=True)
    def test_env_file_is_data_and_exported_values_win(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text("LLM_MODEL=file\nexport HF_TOKEN='literal-$(not-executed)' # comment\n", encoding="utf-8")
            load_env(path)
            self.assertEqual(os.environ["LLM_MODEL"], "exported")
            self.assertEqual(os.environ["HF_TOKEN"], "literal-$(not-executed)")


def response(content, **choice):
    return io.BytesIO(json.dumps({"choices": [{"message": {"content": content}, **choice}]}).encode())


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Settings(model="example/model", base_url="https://router.huggingface.co/v1", api_key="private-token", max_retries=1)

    @patch("banking_agent.model.request.build_opener")
    def test_hf_request_auth_schema_and_unicode(self, build):
        build.return_value.open.return_value = response('{"test": true}')
        result = ChatModel(self.cfg).complete([{"role": "user", "content": "سلام"}], proposal_schema())
        self.assertEqual(result, '{"test": true}')
        req = build.return_value.open.call_args.args[0]
        self.assertEqual(req.full_url, "https://router.huggingface.co/v1/chat/completions")
        self.assertEqual(req.get_header("Authorization"), "Bearer private-token")
        body = json.loads(req.data)
        self.assertEqual(body["model"], "example/model")
        self.assertEqual(body["messages"][0]["content"], "سلام")
        self.assertEqual(body["response_format"]["json_schema"]["schema"], proposal_schema())
        self.assertNotIn("temperature", body)

    @patch("banking_agent.model.time.sleep")
    @patch("banking_agent.model.request.build_opener")
    def test_rate_limit_then_success(self, build, sleep):
        build.return_value.open.side_effect = [HTTPError("https://example", 429, "limit", {"Retry-After": "0"}, None), response("{}")]
        self.assertEqual(ChatModel(self.cfg).complete([], proposal_schema()), "{}")
        self.assertEqual(build.return_value.open.call_count, 2)
        sleep.assert_called_once_with(0)

    @patch("banking_agent.model.time.sleep")
    @patch("banking_agent.model.request.build_opener")
    def test_auth_errors_are_not_retried_or_echoed(self, build, sleep):
        build.return_value.open.side_effect = HTTPError("https://example", 401, "private-token", {}, io.BytesIO(b"private-token"))
        with self.assertRaises(ModelError) as caught:
            ChatModel(self.cfg).complete([], proposal_schema())
        self.assertNotIn("private-token", str(caught.exception))
        self.assertEqual(build.return_value.open.call_count, 1)
        sleep.assert_not_called()

    @patch("banking_agent.model.time.sleep")
    @patch("banking_agent.model.request.build_opener")
    def test_network_failure_is_bounded(self, build, sleep):
        build.return_value.open.side_effect = URLError("unavailable")
        with self.assertRaises(ModelError):
            ChatModel(self.cfg).complete([], proposal_schema())
        self.assertEqual(build.return_value.open.call_count, 2)

    @patch("banking_agent.model.request.build_opener")
    def test_text_mode_gets_schema_in_prompt(self, build):
        cfg = Settings(model="local", base_url="http://localhost/v1", response_format="text")
        build.return_value.open.return_value = response("{}")
        ChatModel(cfg).complete([], proposal_schema())
        body = json.loads(build.return_value.open.call_args.args[0].data)
        self.assertNotIn("response_format", body)
        self.assertIn("incident_type", body["messages"][-1]["content"])

    def test_invalid_refused_and_truncated_responses_fail(self):
        for body in (b"not json", b"[]", b"{}", b'{"choices":[]}',
                     b'{"choices":[{"message":{"content":null,"refusal":"no"}}]}',
                     b'{"choices":[{"message":{"content":"{}"},"finish_reason":"length"}]}'):
            with self.subTest(body=body), self.assertRaises(ModelError):
                ChatModel._content(body)
