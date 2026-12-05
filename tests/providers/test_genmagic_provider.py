import json

import httpx
import pytest
from openai import AsyncOpenAI

from nanobot.config.schema import Config
from nanobot.providers.factory import make_provider
from nanobot.providers.openai_compat_provider import OpenAICompatProvider
from nanobot.webui.settings_models import provider_models_payload


@pytest.mark.parametrize("api_base", [None, "https://proxy.example/v1"])
async def test_chat_preserves_upstream_model_id_with_custom_endpoint(api_base: str | None) -> None:
    config = Config.model_validate({
        "providers": {"genmagic": {"apiKey": "test-key", "apiBase": api_base}},
        "agents": {"defaults": {"provider": "genmagic", "model": "anthropic/claude-sonnet-4-6"}},
    })
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert json.loads(request.content)["model"] == "anthropic/claude-sonnet-4-6"
        assert request.headers["Authorization"] == "Bearer test-key"
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 0, "model": "anthropic/claude-sonnet-4-6",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
        })

    provider = make_provider(config)
    assert isinstance(provider, OpenAICompatProvider)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        provider._client = AsyncOpenAI(api_key="test-key", base_url=provider._effective_base, http_client=http)
        result = await provider.chat([{"role": "user", "content": "Hello"}])
        assert result.content == "OK"
    assert str(requests[0].url) == f"{api_base or 'https://genmagic.co/api/v1'}/chat/completions"


def test_catalog_filters_non_text_models_from_genmagic_response() -> None:
    config = Config.model_validate({"providers": {"genmagic": {"apiKey": "test-key"}}})

    def get(url: str, **kwargs: object) -> httpx.Response:
        assert url == "https://genmagic.co/api/v1/models"
        return httpx.Response(200, json={"object": "list", "data": [
            {
                "id": "anthropic/claude-sonnet-4-6",
                "object": "model",
                "name": "Anthropic: Claude Sonnet 4.6",
                "category": "text",
                "context_length": 200000,
                "max_output_tokens": 64000,
            },
            {
                "id": "recraft/recraft-v2",
                "object": "model",
                "name": "Recraft: Recraft V2",
                "category": "image",
            },
            {
                "id": "google/veo-3-1",
                "object": "model",
                "name": "Google: Veo 3.1",
                "category": "video",
            },
            {
                "id": "openai/gpt-5",
                "object": "model",
                "name": "OpenAI: GPT-5",
                "category": "text",
            },
        ]}, request=httpx.Request("GET", url))

    payload = provider_models_payload(config, {"provider": ["genmagic"]}, http_get=get)
    assert payload["status"] == "available"
    assert [item["id"] for item in payload["models"]] == ["anthropic/claude-sonnet-4-6", "openai/gpt-5"]
    assert payload["models"][0]["context_window"] == 200000
    assert payload["models"][0]["max_output_tokens"] == 64000


def test_custom_endpoint_accepts_standard_openai_model_catalog() -> None:
    config = Config.model_validate({"providers": {"genmagic": {
        "apiKey": "test-key", "apiBase": "https://proxy.example/v1",
    }}})

    def get(url: str, **kwargs: object) -> httpx.Response:
        assert url == "https://proxy.example/v1/models"
        return httpx.Response(200, json={"object": "list", "data": [
            {"id": "openai/gpt-5", "object": "model"},
            {"id": "google/veo-3-1", "object": "model", "category": "video"},
        ]}, request=httpx.Request("GET", url))

    payload = provider_models_payload(config, {"provider": ["genmagic"]}, http_get=get)
    assert payload["status"] == "available"
    assert [item["id"] for item in payload["models"]] == ["openai/gpt-5"]
