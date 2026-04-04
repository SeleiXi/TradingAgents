import json
import os
import socket
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import httpx
from langchain_core.language_models.chat_models import agenerate_from_stream, generate_from_stream

from .base_client import BaseLLMClient
from .openai_client import NormalizedChatOpenAI, _PASSTHROUGH_KWARGS
from .validators import validate_model


DEFAULT_CODEX_BASE_URL = "https://chatgpt.com/backend-api/codex"
DEFAULT_CODEX_AUTH_PATH = Path.home() / ".codex" / "auth.json"
DEFAULT_CODEX_PROXY = "http://127.0.0.1:17890"
DEFAULT_CODEX_INSTRUCTIONS = "You are a helpful investment analysis assistant."


def load_codex_access_token(auth_path: Optional[str] = None) -> str:
    """Load the Codex access token from the local auth.json file."""
    path = Path(auth_path or os.environ.get("CODEX_AUTH_PATH") or DEFAULT_CODEX_AUTH_PATH)

    try:
        payload = json.loads(path.read_text())
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"Codex auth file not found at '{path}'. Run `codex login` or set CODEX_AUTH_PATH."
        ) from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Codex auth file at '{path}' is not valid JSON.") from exc

    tokens = payload.get("tokens") or {}
    access_token = tokens.get("access_token")
    if not isinstance(access_token, str) or not access_token.strip():
        raise RuntimeError(
            f"Codex auth file at '{path}' does not contain a usable access token."
        )

    return access_token.strip()


def _proxy_is_reachable(proxy_url: str) -> bool:
    parsed = urlparse(proxy_url)
    if not parsed.hostname or not parsed.port:
        return False

    try:
        with socket.create_connection((parsed.hostname, parsed.port), timeout=0.5):
            return True
    except OSError:
        return False


def _build_proxy_clients() -> dict[str, Any]:
    """Use the server's local Codex proxy when the caller did not configure one."""
    if any(
        os.environ.get(name)
        for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
    ):
        return {}

    proxy_url = os.environ.get("CODEX_PROXY_URL", DEFAULT_CODEX_PROXY)
    if not _proxy_is_reachable(proxy_url):
        return {}

    return {
        "http_client": httpx.Client(proxy=proxy_url, trust_env=False),
        "http_async_client": httpx.AsyncClient(proxy=proxy_url, trust_env=False),
    }


class NormalizedChatCodexOpenAI(NormalizedChatOpenAI):
    """ChatOpenAI variant compatible with the Codex ChatGPT endpoint."""

    def _get_request_payload(self, input_, *, stop=None, **kwargs):
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)

        instructions = []
        filtered_input = []
        for item in payload.get("input", []):
            role = item.get("role")
            content = item.get("content")
            if role in {"system", "developer"}:
                if isinstance(content, str) and content.strip():
                    instructions.append(content.strip())
                continue
            filtered_input.append(item)

        payload["input"] = filtered_input or payload.get("input", [])
        payload["instructions"] = "\n\n".join(instructions) or self.model_kwargs.get(
            "instructions", DEFAULT_CODEX_INSTRUCTIONS
        )
        payload["store"] = False
        return payload

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return generate_from_stream(
            self._stream_responses(messages, stop=stop, run_manager=run_manager, **kwargs)
        )

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return await agenerate_from_stream(
            self._astream_responses(messages, stop=stop, run_manager=run_manager, **kwargs)
        )


class CodexClient(BaseLLMClient):
    """Client for ChatGPT/Codex-authenticated OpenAI models."""

    def __init__(
        self,
        model: str,
        base_url: Optional[str] = None,
        provider: str = "codex",
        **kwargs,
    ):
        super().__init__(model, base_url, **kwargs)
        self.provider = provider.lower()

    def get_llm(self) -> Any:
        """Return a Responses-API ChatOpenAI client backed by Codex auth."""
        self.warn_if_unknown_model()

        llm_kwargs = {
            "model": self.model,
            "base_url": self.base_url or os.environ.get("CODEX_BASE_URL") or DEFAULT_CODEX_BASE_URL,
            "api_key": load_codex_access_token(self.kwargs.get("auth_path")),
            "use_responses_api": True,
        }

        if "http_client" not in self.kwargs and "http_async_client" not in self.kwargs:
            llm_kwargs.update(_build_proxy_clients())

        for key in _PASSTHROUGH_KWARGS:
            if key in self.kwargs:
                llm_kwargs[key] = self.kwargs[key]

        return NormalizedChatCodexOpenAI(**llm_kwargs)

    def validate_model(self) -> bool:
        """Validate model for Codex-authenticated OpenAI access."""
        return validate_model(self.provider, self.model)
