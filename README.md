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

- **Models.** The picker lists the chat models below. FarsiRouter's model list also holds image,
  video, audio and other non-chat models; they stay out. Any other FarsiRouter chat model id still
  works with `--model`; ids are listed at [farsirouter.ir/models](https://farsirouter.ir/models).
- **Capabilities.** Context window, tool calling, reasoning and image input are declared per model.
- **Reasoning.** Hermes's effort setting (`/reasoning`, `agent.reasoning_effort`) is sent as the
  top-level `reasoning_effort`, clamped to the levels each model accepts (the nearest weaker level).
  Turning reasoning off sends `none`, or the lowest level on models that cannot turn thinking off.
  With no effort configured, and for models not listed here, nothing is sent and the model uses its
  own default.
- **Auxiliary tasks** (context compression, summaries, vision) use `deepseek-v4.1-flash`.

The first model is the setup default; the rest follow FarsiRouter's usage ranking.

| Model id | Model | Context (tokens) | Image input | Reasoning levels |
| --- | --- | --- | --- | --- |
| `deepseek-v4.1-flash` | DeepSeek V4.1 Flash | 1,048,576 | yes | none, low, high, max |
| `claude-opus-5.5` | Claude Opus 5.5 | 1,000,000 | yes | low, medium, high, xhigh, max |
| `glm-5.3` | GLM 5.3 | 1,000,000 | no | low, high, max |
| `kimi-k3.1-pro` | Kimi K3.1 Pro | 1,048,576 | yes | none, low, high, max |
| `qwen3.8-max-0902` | Qwen3.8 Max (0902) | 1,000,000 | yes | minimal, low, medium, high, xhigh |
| `glm-5.4` | GLM 5.4 | 1,000,000 | yes | not adjustable |
| `qwen-3-8-27b` | Qwen3.8 27B | 262,144 | yes | none, low, medium, xhigh |
| `gpt-6.2-sol` | GPT-6.2 Sol | 1,050,000 | yes | low, medium, high, xhigh, max |
| `kimi-k3` | Kimi K3 | 1,000,000 | yes | none, low, high, max |
| `glm-5.3-flash` | GLM 5.3 Flash | 1,048,576 | yes | low, high, max |
| `gpt-6.2-astra` | GPT-6.2 Astra | 1,050,000 | yes | low, medium, high, xhigh, max |
| `claude-sonnet-5.5` | Claude Sonnet 5.5 | 1,000,000 | yes | low, medium, high, xhigh, max |
| `gpt-6-luna` | GPT-6 Luna | 1,050,000 | yes | none, low, medium, high, xhigh, max |
| `deepseek-v4-pro` | DeepSeek V4 Pro | 1,000,000 | no | none, high, xhigh |
| `qwen4-max` | Qwen4 Max | 1,000,000 | yes | none, low, high, xhigh |
| `claude-opus-4.6` | Claude Opus 4.6 | 1,000,000 | yes | none, low, medium, high, max |
| `glm-5.2` | GLM 5.2 | 1,048,576 | no | none, high, xhigh |
| `claude-haiku-5.5` | Claude Haiku 5.5 | 1,000,000 | yes | none, low, medium, high, xhigh, max |
| `gpt-6-astra` | GPT-6 Astra | 1,050,000 | yes | low, medium, high, xhigh, max |
| `claude-fable-5.2` | Claude Fable 5.2 | 1,000,000 | yes | low, medium, high, xhigh, max |
| `claude-opus-4.7` | Claude Opus 4.7 | 1,000,000 | yes | none, low, medium, high, xhigh, max |
| `deepseek-v4-pro-0813` | DeepSeek V4 Pro (0813) | 1,048,576 | no | none, low, high, max |
| `minimax-m3-1-flash` | MiniMax M3.1 Flash | 1,000,000 | yes | low, medium, high, xhigh, max |
| `gpt-6.1-sol` | GPT-6.1 Sol | 1,050,000 | yes | low, medium, high, xhigh, max |
| `gpt-5.6-sol` | GPT-5.6 Sol | 1,050,000 | yes | none, low, medium, high, xhigh, max |
| `gemini-3.1-flash-lite` | Gemini 3.1 Flash Lite | 1,048,576 | yes | none, minimal, low, medium, high |

Prices are per token and change over time; current prices in USD and Toman are on
[farsirouter.ir/models](https://farsirouter.ir/models). Usage is billed to your FarsiRouter credit.

## Security and footprint

- **Network:** Hermes sends your requests, including prompts, tool definitions and results and any
  images in them, to `https://api.farsirouter.ir/v1` (or to `FARSIROUTER_BASE_URL` when you set it)
  with your `FARSIROUTER_API_KEY`. Hermes also reads the model list from the same endpoint's
  `/models`. The plugin itself opens no connections.
- **Code:** the plugin registers one provider profile at import. It adds no tools, hooks,
  middleware or commands, runs no shell commands or background processes, reads and writes no
  files, and has no Python dependencies.
- **Credentials:** Hermes holds the key. The plugin only declares the variable name.
- **Telemetry:** none.

## Compatibility

Requires Hermes `>=0.23.0`.

## Changelog

- **1.0.0:** first release.

## License

MIT
