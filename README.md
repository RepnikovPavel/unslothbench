# unslothbench

Catalogs every model published by [Unsloth](https://huggingface.co/unsloth) on
HuggingFace (~1400 repos), classifies each, and serves a filterable web UI on
top. Updates automatically once a day.

The catalog DB is the foundation for a future on-hardware benchmark subsystem
(stubbed at `/benchmark`).

## What you get

```
$ curl -s http://localhost:48231/catalog/api/table | head
# 24 agentic models from the last 90 days, sorted by Q4_K_M size, biggest first:
#   Ornith-1.0-397B-GGUF, Qwen-AgentWorld-35B-A3B-GGUF, Ornith-1.0-35B-GGUF, ...
```

Each model carries: categories (text / vlm / coding / agentic / ocr / audio /
image / embedding / multimodal), family, params (B), per-quant sizes (Q2_K …
BF16), pipeline tag, downloads, likes, dates. Click a model name for a
generated overview + the cached HuggingFace README.

## Install

Requires Docker and `docker compose`.

```sh
git clone https://github.com/RepnikovPavel/unslothbench.git
cd unslothbench
cp .env.example .env          # then edit .env to set HF_TOKEN
docker compose up -d --build
```

Open `http://localhost:48231/catalog`.

One-line remote install, agent-facing guide, and a Docker-image guide are in
[`read_me_if_it_is_not_installed/`](read_me_if_it_is_not_installed/).

## Usage

The UI lives at `/catalog`. Filters in the sidebar:

- **Categories** — text · vlm · coding · agentic · ocr · audio · image · embedding · multimodal
- **Family** — Qwen3.6, gemma-4, Ornith, Kimi-K2, mistral, … (200+)
- **Params (B)** — min/max (size ranking without quantization)
- **Quant variant** — only models with this quant (Q4_K_M, BF16, …)
- **Size ranking toggle** — `no quant` (params) vs `with quant` (est. bytes)
- **Freshness** — not older than N days

Defaults on first load: **agentic**, **≤ 90 days**, **size (with quant) desc**.

Programmatic access:

```sh
curl 'http://localhost:48231/catalog/api/table?categories=vlm&max_age_days=30&sort=downloads'
curl 'http://localhost:48231/catalog/model/unsloth/Qwen3.6-27B-MTP-GGUF'
curl -X POST http://localhost:48231/catalog/refresh      # queue an async re-crawl
```

## For AI agents

Feed agents [`prompt.txt`](prompt.txt) — a minimal, low-token brief of what
unslothbench does and how to call it. Project structure is intentionally
self-describing:

- [`dont_read_me_src/`](dont_read_me_src) — the source code (no need to read it).
- [`if_necessary_you_can_read_me/`](if_necessary_you_can_read_me) — architecture notes.
- [`read_me_if_it_is_not_installed/`](read_me_if_it_is_not_installed) — install guides.

## License

0BSD — do whatever you want. See [LICENSE](LICENSE).
