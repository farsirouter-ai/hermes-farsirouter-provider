# FarsiRouter provider for Hermes Agent

A [Hermes Agent](https://github.com/NousResearch/hermes-agent) model-provider plugin for
[FarsiRouter](https://farsirouter.ir), an AI API gateway for Persian-speaking users, paid in Toman.
One OpenAI-compatible key reaches chat models from Anthropic, OpenAI, Google, DeepSeek, Moonshot
(Kimi), Z.ai (GLM), Alibaba (Qwen) and MiniMax at `https://api.farsirouter.ir/v1`.

FarsiRouter maintains this plugin. It is not affiliated with Nous Research.

## Install

```bash
hermes plugins install farsirouter-provider
```

## Configure

1. Sign in at [farsirouter.ir](https://farsirouter.ir), add credit, and create an API key at
   [farsirouter.ir/keys](https://farsirouter.ir/keys). Keys start with `sk-fr-` and are shown once.
2. Add the key to `~/.hermes/.env`:

   ```bash
   FARSIROUTER_API_KEY=sk-fr-your-key
   ```

3. Pick **FarsiRouter** in `hermes model`, or run:

   ```bash
   hermes chat --provider farsirouter --model claude-sonnet-5.5
   ```

Set `FARSIROUTER_BASE_URL` only to send requests somewhere other than `https://api.farsirouter.ir/v1`,
such as your own proxy.

## What it does

- **Models.** The picker lists every chat model in FarsiRouter's public catalog,
  `GET https://api.farsirouter.ir/v1/models`, in FarsiRouter's order. Image, video, audio and
  embedding models in that catalog stay out. A model FarsiRouter adds or retires shows up in Hermes
  without a plugin update. Model ids and prices are also listed at
  [farsirouter.ir/models](https://farsirouter.ir/models).
- **Capabilities.** Context window, tool calling, image input and reasoning come from the same
  catalog, per model.
- **Reasoning.** Hermes's effort setting (`/reasoning`, `agent.reasoning_effort`) is sent as the
  top-level `reasoning_effort`, clamped to the levels the catalog lists for that model (the nearest
  weaker level). Turning reasoning off sends `none`, or the lowest level on models that cannot turn
  thinking off. With no effort configured, and for a model whose levels the catalog does not list,
  nothing is sent and the model uses its own default.
- **Auxiliary tasks** (context compression, summaries, vision) use `deepseek-v4.1-flash`.
- **Cache.** The catalog is kept in memory and in `~/.hermes/cache/farsirouter_catalog.json`.
  Requests never wait for it. When that copy is missing or more than a day old, one background
  thread fetches the catalog again. `hermes model` always fetches a fresh copy and falls back to the
  saved one when FarsiRouter cannot be reached.

Prices are per token and change over time; current prices in USD and Toman are on
[farsirouter.ir/models](https://farsirouter.ir/models). Usage is billed to your FarsiRouter credit.

## Security and footprint

- **Network:** Hermes sends your requests, including prompts, tool definitions and results and any
  images in them, to `https://api.farsirouter.ir/v1` (or to `FARSIROUTER_BASE_URL` when you set it)
  with your `FARSIROUTER_API_KEY`. The plugin itself makes one kind of request: `GET /models` on
  the same endpoint, FarsiRouter's public model catalog, sent without the API key. It runs when
  `hermes model` lists models and, in the background, when the saved copy is missing or more than a
  day old.
- **Files:** the plugin writes one file, `<HERMES_HOME>/cache/farsirouter_catalog.json` (model
  ids, context windows, capability flags and reasoning levels), and reads it back.
- **Code:** the plugin registers one provider profile at import. It adds no tools, hooks,
  middleware or commands, runs no shell commands and has no Python dependencies. The background
  fetch runs on one daemon thread, at most once per Hermes process.
- **Credentials:** Hermes holds the key. The plugin only declares the variable name and never sends
  the key itself.
- **Telemetry:** none.

## Compatibility

Requires Hermes `>=0.23.0`.

## Changelog

- **1.1.0:** the model list, context windows, tool and image support and reasoning levels come
  from FarsiRouter's live catalog instead of a fixed list in the plugin.
- **1.0.0:** first release.

## License

MIT
