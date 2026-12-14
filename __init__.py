"""FarsiRouter as a Hermes model provider: pick FarsiRouter in ``hermes model`` or pass ``--provider farsirouter``.

FarsiRouter is an AI API gateway for Persian-speaking users, paid in Toman. One key reaches
Anthropic, OpenAI, Google, DeepSeek, Moonshot, Z.ai, Qwen and MiniMax models through an
OpenAI-compatible API at https://api.farsirouter.ir/v1. What this plugin adds over pointing a
custom endpoint there:

* The model list, and each model's context window, tool support, image input and reasoning levels,
  come from FarsiRouter's public catalog, ``GET /v1/models``. A model FarsiRouter adds or retires
  shows up in Hermes without a plugin release. Image, video, audio and embedding models in that
  catalog stay out of the picker.
* Reasoning effort goes out as the top-level ``reasoning_effort`` field, clamped to the levels the
  catalog lists for each model, and ``hermes model`` offers only those levels. ``none`` turns
  thinking off where the model allows it. With no effort configured nothing is sent and the model's
  own default applies; the same goes for a model whose levels the catalog does not list.

The catalog is cached in memory and in ``<HERMES_HOME>/cache/farsirouter_catalog.json``. Chat
requests never wait on it: a missing copy, or one older than a day, is refreshed by one background
thread.
"""

from __future__ import annotations

import contextvars
import dataclasses
import json
import logging
import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

logger = logging.getLogger(__name__)

API_KEY_ENV = "FARSIROUTER_API_KEY"
BASE_URL_ENV = "FARSIROUTER_BASE_URL"
BASE_URL = "https://api.farsirouter.ir/v1"
CACHE_FILE = "farsirouter_catalog.json"
# A copy on disk older than this is refreshed in the background.
CACHE_TTL_SECONDS = 24 * 60 * 60
FETCH_TIMEOUT_SECONDS = 8.0
USER_AGENT = "hermes-farsirouter-provider/1.1.0"

# Hermes' reasoning-effort levels, weakest first.
EFFORT_LADDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra")


@dataclasses.dataclass(frozen=True)
class ModelInfo:
    """One chat model from the catalog. None means the catalog does not say."""

    context_window: int
    tools: bool | None = None
    vision: bool | None = None
    reasoning: bool | None = None
    # Effort levels the model accepts, weakest first; () when the catalog states none (nothing is sent).
    levels: tuple[str, ...] | None = None


def _is_chat_row(item: Any) -> bool:
    """A priced text model with a context window that answers in text and is not an embedding model."""
    if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"].strip():
        return False
    if item.get("category") != "text" or not isinstance(item.get("pricing"), dict):
        return False
    context = item.get("context_length")
    if isinstance(context, bool) or not isinstance(context, int) or context <= 0:
        return False
    features = item.get("supported_features")
    if isinstance(features, list) and "embedding" in features:
        return False
    outputs = item.get("output_modalities")
    return not (isinstance(outputs, list) and "text" not in outputs)


def _levels(reasoning: Any) -> tuple[str, ...] | None:
    """Hermes levels from the catalog's ``reasoning`` object, weakest first, or None when unknown.

    An empty ``supported_efforts`` means FarsiRouter states no levels for the model: ``()``, so no
    level is offered or sent. Names Hermes does not know are dropped; a list of nothing but such names
    counts as unknown.
    """
    if not isinstance(reasoning, dict) or not isinstance(reasoning.get("supported_efforts"), list):
        return None
    named = {e.strip().lower() for e in reasoning["supported_efforts"] if isinstance(e, str)}
    levels = tuple(level for level in EFFORT_LADDER if level in named)
    if named and not levels:
        return None
    return levels


def parse_catalog(items: Any) -> dict[str, ModelInfo] | None:
    """Chat models from a ``/v1/models`` ``data`` array, in catalog order, or None when there are none."""
    if not isinstance(items, list):
        return None
    models: dict[str, ModelInfo] = {}
    for item in items:
        if not _is_chat_row(item):
            continue
        model_id = item["id"].strip()
        if model_id in models:
            continue
        features = item.get("supported_features")
        inputs = item.get("input_modalities")
        reasoning = item.get("reasoning")
        models[model_id] = ModelInfo(
            context_window=item["context_length"],
            tools=("tools" in features) if isinstance(features, list) else None,
            vision=("image" in inputs) if isinstance(inputs, list) else None,
            reasoning=True if isinstance(reasoning, dict) else None,
            levels=_levels(reasoning),
        )
    return models or None


def _capabilities(info: ModelInfo) -> dict[str, Any]:
    """Hermes ``model_capabilities`` entry (canonical ``model_overrides`` keys); unknowns left out."""
    caps: dict[str, Any] = {"context_window": info.context_window}
    if info.tools is not None:
        caps["supports_tools"] = info.tools
    if info.vision is not None:
        caps["supports_vision"] = info.vision
    if info.reasoning:
        caps["supports_reasoning"] = True
    return caps


# ── Cache: memory, then the copy on disk, then one background refresh. Never HTTP on a request. ──

_lock = threading.RLock()
_models: dict[str, ModelInfo] | None = None
_disk_checked = False
_refresh_started = False


class _LiveCapabilities(dict):
    """The profile's ``model_capabilities``: filled from the catalog the first time Hermes reads it."""

    def get(self, key: Any, default: Any = None) -> Any:
        _catalog()
        return super().get(key, default)

    def __getitem__(self, key: Any) -> Any:
        _catalog()
        return super().__getitem__(key)

    def __contains__(self, key: Any) -> bool:
        _catalog()
        return super().__contains__(key)


CAPABILITIES = _LiveCapabilities()


def _env(name: str) -> str:
    """*name* from the profile's ``.env`` first, then the process environment."""
    try:
        from hermes_cli.config import get_env_value_prefer_dotenv
    except Exception:
        get_env_value_prefer_dotenv = None
    for resolve in filter(None, (get_env_value_prefer_dotenv, os.environ.get)):
        try:
            value = str(resolve(name) or "").strip()
        except Exception:
            value = ""
        if value:
            return value
    return ""


def _base_url() -> str:
    return (_env(BASE_URL_ENV) or BASE_URL).rstrip("/")


def _cache_path() -> Path:
    try:
        from hermes_constants import get_hermes_home

        home = Path(get_hermes_home())
    except Exception:
        home = Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes")
    return home / "cache" / CACHE_FILE


def _install(models: dict[str, ModelInfo]) -> None:
    global _models
    with _lock:
        _models = models
        dict.clear(CAPABILITIES)
        dict.update(CAPABILITIES, {model_id: _capabilities(info) for model_id, info in models.items()})


def _save(models: dict[str, ModelInfo]) -> None:
    path = _cache_path()
    try:
        try:
            from hermes_constants import mkdir_under_hermes_home

            mkdir_under_hermes_home(path.parent)
        except ImportError:
            path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"ts": time.time(), "models": {k: dataclasses.asdict(v) for k, v in models.items()}}
        tmp = path.with_suffix(".tmp")  # write, then rename: a reader never sees half a file
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(path)
    except Exception as exc:
        logger.debug("farsirouter: catalog cache write failed: %s", exc)


def _load() -> tuple[dict[str, ModelInfo] | None, float]:
    """The copy on disk and its age in seconds; (None, 0) when there is none or it is unreadable."""
    try:
        data = json.loads(_cache_path().read_text(encoding="utf-8"))
        models = {}
        for model_id, row in data["models"].items():
            levels = row.get("levels")
            models[str(model_id)] = ModelInfo(
                context_window=int(row["context_window"]),
                tools=row.get("tools"),
                vision=row.get("vision"),
                reasoning=row.get("reasoning"),
                levels=tuple(levels) if isinstance(levels, list) else None,
            )
        age = max(0.0, time.time() - float(data.get("ts") or 0))
        return (models or None), age
    except Exception:
        return None, 0.0


def fetch_catalog(base_url: str = "", timeout: float = FETCH_TIMEOUT_SECONDS) -> list | None:
    """The raw ``data`` array of ``GET <base>/models``, or None on any failure. Sends no API key:
    the catalog is public."""
    request = urllib.request.Request((base_url or _base_url()).rstrip("/") + "/models")
    request.add_header("Accept", "application/json")
    request.add_header("User-Agent", USER_AGENT)
    try:
        try:
            from hermes_cli.urllib_security import open_credentialed_url
        except ImportError:
            open_credentialed_url = None
        if open_credentialed_url is not None:
            response = open_credentialed_url(request, timeout=timeout)
        else:
            response = urllib.request.urlopen(request, timeout=timeout)
        with response:
            data = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        logger.debug("farsirouter: catalog fetch failed: %s", exc)
        return None
    items = data if isinstance(data, list) else data.get("data") if isinstance(data, dict) else None
    return items if isinstance(items, list) else None


def _seed(items: Any) -> dict[str, ModelInfo] | None:
    models = parse_catalog(items)
    if models is not None:
        _install(models)
        _save(models)
    return models


def _refresh_in_background() -> None:
    """Fetch the catalog once per process on a daemon thread."""
    global _refresh_started
    with _lock:
        if _refresh_started:
            return
        _refresh_started = True

    def refresh() -> None:
        items = fetch_catalog()
        if items is not None:
            _seed(items)

    try:
        # copy_context: Hermes keeps the active profile home in a ContextVar.
        threading.Thread(
            target=contextvars.copy_context().run, args=(refresh,), name="farsirouter-catalog", daemon=True
        ).start()
    except Exception as exc:
        logger.debug("farsirouter: catalog refresh did not start: %s", exc)


def _catalog() -> dict[str, ModelInfo] | None:
    """The catalog from memory, else from disk (read once). Never waits on the network: a missing or
    stale copy starts the background refresh, and the caller gets what is cached now."""
    global _disk_checked
    with _lock:
        read_disk = _models is None and not _disk_checked
        _disk_checked = True
    stale = False
    if read_disk:
        loaded, age = _load()
        if loaded is not None:
            with _lock:
                if _models is None:
                    _install(loaded)
        stale = loaded is None or age >= CACHE_TTL_SECONDS
    with _lock:
        models = _models
    if models is None or stale:
        _refresh_in_background()
    return models


def model_info(model: Any) -> ModelInfo | None:
    if not isinstance(model, str):
        return None
    models = _catalog()
    return models.get(model) if models else None


def reasoning_levels(model: Any) -> tuple[str, ...] | None:
    """Levels *model* accepts (``()`` when none are stated), or None when the model is not in the catalog."""
    info = model_info(model)
    return info.levels if info is not None else None


def reasoning_effort_for(model: Any, reasoning_config: Any) -> str | None:
    """The ``reasoning_effort`` to send for *model*, or None to leave the field out.

    Unset sends nothing, and so does a model with no known levels. Turning reasoning off sends
    ``none``, or the weakest level of a model that cannot turn thinking off. With reasoning on, a
    level the model does not take becomes the nearest weaker one it does (the weakest when none is
    weaker), and never ``none``. A name that is not a Hermes level is never sent.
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
    """FarsiRouter's OpenAI-compatible endpoint, with the model list and levels from its catalog."""

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, **context: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        effort = reasoning_effort_for(context.get("model"), reasoning_config)
        return {}, ({"reasoning_effort": effort} if effort else {})

    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...] | None:
        return reasoning_levels(model)

    def get_model_context_length(self, model: str) -> int | None:
        info = model_info(model)
        return info.context_window if info is not None else None

    def fetch_models(
        self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 8.0
    ) -> list[str] | None:
        """Chat models from the live catalog in FarsiRouter's order; the last cached list when the
        fetch fails; None when there is neither."""
        models = _seed(fetch_catalog(base_url or "", timeout))
        if models is None:
            models = _catalog()
        return list(models) if models else None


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
    fallback_models=(),  # the picker uses fetch_models(), which falls back to the cached catalog
    model_capabilities=CAPABILITIES,
)

# The per-model effort step of `hermes model` (newer Hermes; the field is absent from older releases).
if "setup_reasoning_efforts" in {f.name for f in dataclasses.fields(ProviderProfile)}:
    farsirouter.setup_reasoning_efforts = reasoning_levels

register_provider(farsirouter)
