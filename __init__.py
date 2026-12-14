"""FarsiRouter as a Hermes model provider: pick FarsiRouter in ``hermes model`` or pass ``--provider farsirouter``.

FarsiRouter is an AI API gateway for Persian-speaking users, paid in Toman. One key reaches
Anthropic, OpenAI, Google, DeepSeek, Moonshot, Z.ai, Qwen and MiniMax models through an
OpenAI-compatible API at https://api.farsirouter.ir/v1. What this plugin adds over pointing a
custom endpoint there:

* The picker offers the chat models below. FarsiRouter's model list also carries image, video,
  audio and other non-chat models; they stay out. A new model is added here in a reviewed
  release. Any other FarsiRouter chat model id still works with ``--model``.
* Context window, tool support and image input are declared for each model, so Hermes does not
  have to guess them.
* Reasoning effort goes out as the top-level ``reasoning_effort`` field, clamped to the levels each
  model accepts, and ``hermes model`` offers only those levels. ``none`` turns thinking off where
  the model allows it. With no effort configured nothing is sent and the model's own default
  applies. For a model not listed here nothing is sent either.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

API_KEY_ENV = "FARSIROUTER_API_KEY"
BASE_URL_ENV = "FARSIROUTER_BASE_URL"
BASE_URL = "https://api.farsirouter.ir/v1"

# Hermes' reasoning-effort levels, weakest first.
EFFORT_LADDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra")

# Models offered in the picker: id -> (context window in tokens, accepts image input, effort levels).
# Context window and image input from FarsiRouter's public GET /v1/models; the effort levels each
# model accepts from its page on farsirouter.ir/models, both read on 2026-12-15. An empty tuple
# means the model takes no reasoning_effort. Order sets the picker order: the first entry is the
# setup default, the rest follow FarsiRouter's usage ranking.
MODELS: dict[str, tuple[int, bool, tuple[str, ...]]] = {
    "deepseek-v4.1-flash": (1_048_576, True, ("none", "low", "high", "max")),
    "claude-opus-5.5": (1_000_000, True, ("low", "medium", "high", "xhigh", "max")),
    "glm-5.3": (1_000_000, False, ("low", "high", "max")),
    "kimi-k3.1-pro": (1_048_576, True, ("none", "low", "high", "max")),
    "qwen3.8-max-0902": (1_000_000, True, ("minimal", "low", "medium", "high", "xhigh")),
    "glm-5.4": (1_000_000, True, ()),
    "qwen-3-8-27b": (262_144, True, ("none", "low", "medium", "xhigh")),
    "gpt-6.2-sol": (1_050_000, True, ("low", "medium", "high", "xhigh", "max")),
    "kimi-k3": (1_000_000, True, ("none", "low", "high", "max")),
    "glm-5.3-flash": (1_048_576, True, ("low", "high", "max")),
    "gpt-6.2-astra": (1_050_000, True, ("low", "medium", "high", "xhigh", "max")),
    "claude-sonnet-5.5": (1_000_000, True, ("low", "medium", "high", "xhigh", "max")),
    "gpt-6-luna": (1_050_000, True, ("none", "low", "medium", "high", "xhigh", "max")),
    "deepseek-v4-pro": (1_000_000, False, ("none", "high", "xhigh")),
    "qwen4-max": (1_000_000, True, ("none", "low", "high", "xhigh")),
    "claude-opus-4.6": (1_000_000, True, ("none", "low", "medium", "high", "max")),
    "glm-5.2": (1_048_576, False, ("none", "high", "xhigh")),
    "claude-haiku-5.5": (1_000_000, True, ("none", "low", "medium", "high", "xhigh", "max")),
    "gpt-6-astra": (1_050_000, True, ("low", "medium", "high", "xhigh", "max")),
    "claude-fable-5.2": (1_000_000, True, ("low", "medium", "high", "xhigh", "max")),
    "claude-opus-4.7": (1_000_000, True, ("none", "low", "medium", "high", "xhigh", "max")),
    "deepseek-v4-pro-0813": (1_048_576, False, ("none", "low", "high", "max")),
    "minimax-m3-1-flash": (1_000_000, True, ("low", "medium", "high", "xhigh", "max")),
    "gpt-6.1-sol": (1_050_000, True, ("low", "medium", "high", "xhigh", "max")),
    "gpt-5.6-sol": (1_050_000, True, ("none", "low", "medium", "high", "xhigh", "max")),
    "gemini-3.1-flash-lite": (1_048_576, True, ("none", "minimal", "low", "medium", "high")),
}


def is_listed_model(model_id: Any) -> bool:
    """Whether *model_id* is one of the listed chat models (exact, case-sensitive)."""
    return isinstance(model_id, str) and model_id in MODELS


def reasoning_levels(model: Any) -> tuple[str, ...] | None:
    """Levels *model* accepts (``()`` for none), or None for a model not listed here."""
    return MODELS[model][2] if is_listed_model(model) else None


def reasoning_effort_for(model: Any, reasoning_config: Any) -> str | None:
    """The ``reasoning_effort`` to send for *model*, or None to leave the field out.

    Unset sends nothing, and so does a model that is not listed or takes no effort. Turning
    reasoning off sends ``none``, or the weakest level of a model that cannot turn thinking off.
    With reasoning on, a level the model does not take becomes the nearest weaker one it does
    (the weakest when none is weaker), and never ``none``. A name that is not a Hermes level is
    never sent.
    """
    levels = reasoning_levels(model)
    if not levels or not isinstance(reasoning_config, dict):
        return None
    requested = str(reasoning_config.get("effort") or "").strip().lower()
    if reasoning_config.get("enabled") is False:
        requested = "none"
    if requested not in EFFORT_LADDER:
        return None
    if requested == "none":
        return "none" if "none" in levels else levels[0]
    enabled = [level for level in levels if level != "none"]
    if not enabled:
        return None
    rank = EFFORT_LADDER.index(requested)
    weaker = [level for level in enabled if EFFORT_LADDER.index(level) <= rank]
    return weaker[-1] if weaker else enabled[0]


class FarsiRouterProfile(ProviderProfile):
    """FarsiRouter's OpenAI-compatible endpoint: listed chat models and per-model reasoning levels."""

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, **context: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        effort = reasoning_effort_for(context.get("model"), reasoning_config)
        return {}, ({"reasoning_effort": effort} if effort else {})

    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...] | None:
        return reasoning_levels(model)

    def get_model_context_length(self, model: str) -> int | None:
        return MODELS[model][0] if is_listed_model(model) else None

    def fetch_models(
        self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 8.0
    ) -> list[str] | None:
        models = super().fetch_models(api_key=api_key, base_url=base_url, timeout=timeout)
        if models is None:
            return None
        # FarsiRouter's list also holds image, video, audio and other non-chat models: keep only
        # the chat models listed here, in picker order, each once. A model FarsiRouter retires
        # drops out of the live list; Hermes uses fallback_models when the fetch fails.
        available = {model for model in models if is_listed_model(model)}
        return [model for model in MODELS if model in available]


farsirouter = FarsiRouterProfile(
    name="farsirouter",
    aliases=("farsi-router",),
    display_name="FarsiRouter",
    description="FarsiRouter - one OpenAI-compatible key for Claude, GPT, Gemini, DeepSeek, Kimi, GLM and Qwen, paid in Toman",
    signup_url="https://farsirouter.ir/keys",
    env_vars=(API_KEY_ENV, BASE_URL_ENV),
    base_url=BASE_URL,
    auth_type="api_key",
    default_aux_model="deepseek-v4.1-flash",
    fallback_models=tuple(MODELS),
    model_capabilities={
        model_id: {
            "context_window": context_window,
            "supports_tools": True,
            "supports_reasoning": True,
            "supports_vision": vision,
        }
        for model_id, (context_window, vision, _levels) in MODELS.items()
    },
)

# The per-model effort step of `hermes model` (newer Hermes; the field is absent from older releases).
if "setup_reasoning_efforts" in {f.name for f in dataclasses.fields(ProviderProfile)}:
    farsirouter.setup_reasoning_efforts = reasoning_levels

register_provider(farsirouter)
