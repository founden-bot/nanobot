from unittest.mock import patch

from nanobot.config.schema import Config, ProvidersConfig
from nanobot.providers.openai_compat_provider import OpenAICompatProvider
from nanobot.providers.registry import PROVIDERS, find_by_name


def test_genmagic_config_field_exists() -> None:
    assert hasattr(ProvidersConfig(), "genmagic")


def test_genmagic_registry_contract() -> None:
    specs = {spec.name: spec for spec in PROVIDERS}

    assert "genmagic" in specs
    genmagic = specs["genmagic"]
    assert genmagic.backend == "openai_compat"
    assert genmagic.env_key == "GENMAGIC_API_KEY"
    assert genmagic.display_name == "GenMagic"
    assert genmagic.is_gateway is True
    assert genmagic.detect_by_base_keyword == "genmagic"
    assert genmagic.default_api_base == "https://genmagic.co/api/v1"
    assert genmagic.strip_model_prefix is False
    assert genmagic.gateway_reasoning_style == ""


def test_genmagic_forced_provider_uses_default_api_base() -> None:
    config = Config.model_validate(
        {
            "providers": {"genmagic": {"apiKey": "gm_test_key"}},
            "agents": {
                "defaults": {
                    "provider": "genmagic",
                    "model": "google/gemma-4-31b-it:free",
                }
            },
        }
    )

    model = "google/gemma-4-31b-it:free"
    assert config.get_provider_name(model) == "genmagic"
    assert config.get_api_key(model) == "gm_test_key"
    assert config.get_api_base(model) == "https://genmagic.co/api/v1"


def test_genmagic_preserves_model_id_and_reasoning_effort() -> None:
    spec = find_by_name("genmagic")
    with patch("nanobot.providers.openai_compat_provider.AsyncOpenAI"):
        provider = OpenAICompatProvider(
            api_key="gm_test_key",
            default_model="google/gemma-4-31b-it:free",
            spec=spec,
        )

    kwargs = provider._build_kwargs(
        messages=[{"role": "user", "content": "hi"}],
        tools=None,
        model="google/gemma-4-31b-it:free",
        max_tokens=1024,
        temperature=0.7,
        reasoning_effort="medium",
        tool_choice=None,
    )

    assert kwargs["model"] == "google/gemma-4-31b-it:free"
    assert kwargs["reasoning_effort"] == "medium"
    assert "reasoning" not in kwargs.get("extra_body", {})
