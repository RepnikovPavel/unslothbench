# subsystem: `catalog`

Сбор всех моделей `unsloth/*` с HuggingFace, классификация, хранение в `catalog.db`,
чтение под фильтры UI.

## Data flow

```
HuggingFace API  →  hf.fetch_all_models()  →  classify.classify_model()
                                                      ↓
                              crawl.run_full_crawl() → db.upsert()
                                                      ↓
                                  web /catalog  ←  queries.filter_models()
```

## Schema (catalog.db)

- `models`             — одна строка на репозиторий Unsloth
- `quant_variants`     — квантизации (Q4_K_M, BF16, …) с оценкой размера
- `model_categories`   — many-to-many: модель × категория
- `crawl_runs`         — журнал запусков сборщика

## Категории (НЕ взаимоисключающие)

| Категория | Источник |
|---|---|
| text | `pipeline_tag=text-generation` |
| vlm | `pipeline_tag=image-text-to-text` |
| coding | имя/base_model содержит `coder`/`code` |
| agentic | base_model ∈ {Kimi-K2, gpt-oss, Ornith, GLM-4.5/4.6, Qwen3-Instruct} — **эвристика** |
| ocr | имя/base_model содержит `ocr`/`got-ocr` |
| audio | TTS/ASR pipeline или имя `whisper`/`tts`/`orpheus`/`bark` |
| image | text-to-image / image-to-image / image-to-video |
| embedding | feature-extraction / sentence-similarity |
| multimodal | `pipeline_tag=any-to-any` или тег `omni` |

## Размеры

- `params_b` (млрд параметров) — парсится из имени regex `(\d+(?:\.\d+)?)[BM]`
- `quant_variants.est_bytes` — теоретическая оценка `params_b * bpp`
  (BF16=2.0, Q8_0≈0.85, Q6_K≈0.65, Q5_K_M≈0.55, Q4_K_M≈0.45, Q3_K_M≈0.35, Q2_K≈0.25, FP8≈1.0)
- `FETCH_SIZES=1` уточняет реальные размеры HEAD-запросами (опционально, ~7K запросов/день)

## Тесты

```bash
pytest subsystems/catalog/tests/
```
