import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tradingagents.llm_clients.codex_client import (
    CodexClient,
    DEFAULT_CODEX_BASE_URL,
    DEFAULT_CODEX_INSTRUCTIONS,
    NormalizedChatCodexOpenAI,
    load_codex_access_token,
)


class CodexClientTests(unittest.TestCase):
    def _write_auth_file(self, payload: dict) -> str:
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        auth_path = Path(tmpdir.name) / "auth.json"
        auth_path.write_text(json.dumps(payload))
        return str(auth_path)

    def test_load_codex_access_token_reads_auth_file(self):
        auth_path = self._write_auth_file({"tokens": {"access_token": "codex-token-123"}})
        self.assertEqual(load_codex_access_token(auth_path), "codex-token-123")

    def test_load_codex_access_token_requires_token(self):
        auth_path = self._write_auth_file({"tokens": {}})

        with self.assertRaises(RuntimeError) as ctx:
            load_codex_access_token(auth_path)

        self.assertIn("access token", str(ctx.exception))

    @patch("tradingagents.llm_clients.codex_client._build_proxy_clients", return_value={})
    @patch("tradingagents.llm_clients.codex_client.NormalizedChatCodexOpenAI")
    def test_get_llm_uses_codex_auth_and_responses_api(self, mock_chat, _mock_proxy):
        auth_path = self._write_auth_file({"tokens": {"access_token": "codex-token-123"}})

        client = CodexClient(
            "gpt-5.4-mini",
            auth_path=auth_path,
            reasoning_effort="high",
        )
        client.get_llm()

        call_kwargs = mock_chat.call_args[1]
        self.assertEqual(call_kwargs["model"], "gpt-5.4-mini")
        self.assertEqual(call_kwargs["base_url"], DEFAULT_CODEX_BASE_URL)
        self.assertEqual(call_kwargs["api_key"], "codex-token-123")
        self.assertTrue(call_kwargs["use_responses_api"])
        self.assertEqual(call_kwargs["reasoning_effort"], "high")


    def test_payload_uses_default_instructions_and_store_false(self):
        llm = NormalizedChatCodexOpenAI(model='gpt-5.4-mini', api_key='test', base_url=DEFAULT_CODEX_BASE_URL, use_responses_api=True)
        payload = llm._get_request_payload('Reply with exactly: pong')
        self.assertEqual(payload['instructions'], DEFAULT_CODEX_INSTRUCTIONS)
        self.assertFalse(payload['store'])

    def test_payload_lifts_system_message_into_instructions(self):
        from langchain_core.messages import HumanMessage, SystemMessage

        llm = NormalizedChatCodexOpenAI(model='gpt-5.4-mini', api_key='test', base_url=DEFAULT_CODEX_BASE_URL, use_responses_api=True)
        payload = llm._get_request_payload([SystemMessage(content='You are strict.'), HumanMessage(content='Reply with exactly: pong')])
        self.assertEqual(payload['instructions'], 'You are strict.')
        self.assertEqual(len(payload['input']), 1)
        self.assertEqual(payload['input'][0]['role'], 'user')


if __name__ == "__main__":
    unittest.main()
