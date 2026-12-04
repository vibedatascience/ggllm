# GGLLM

A 13.8M-parameter language model that writes ggplot2 + tidyverse code, trained from scratch on a 2-core CPU.

Runs in Python or fully in the browser (JavaScript model + R via webR).

![Examples on real TidyTuesday data](docs/gallery.png)

## Quick start

Python (CPU is fine):

```bash
pip install torch
cd python
python serve_ggllm.py prompt --ckpt ../weights/ggllm-v8.pt \
  --schema "beer_awards(medal:cat_few, state:cat_many, category:cat_many, year:num)" \
  --prompt "top 15 states by number of medals, make it polished" --temp 0
# add --verify-r to run the code with ggplot_build() (needs R + ggplot2, dplyr, tidyr, forcats, stringr, lubridate, scales)
```

Browser: `web/ggllm.js` is a plain-JavaScript copy of the model (same output as PyTorch), with `web/weights.bin` (fp16) and `web/model.json`.

## What you can ask

| You type | You get |
|---|---|
| `do eda` / `explore the data` | 5 to 7 plots: distributions, counts, a boxplot, a scatter, rows per year |
| `explore genre` / `tell me about tempo` | 3 to 6 plots on one column |
| `top 10 subgenres` / `most common genre` | `count`, `head`, `fct_reorder`, horizontal bars |
| `top 5 genre by average energy` / `bottom 5 ...` | `group_by`, `summarize`, `arrange`, `head` |
| `energy over time` / `average energy by decade` | yearly or decade summaries as a line |
| `energy vs danceability colored by genre with a trend line` | scatter + `geom_smooth` |
| `... make it polished` / `dark mode` / `on a paper background` | one background colour, a highlight colour, left title |

Schema format: `name(col:num, col:cat, col:date)`. Optional tags: `num_skew` (log axes), `cat_few` (6 or fewer levels), `cat_many` (more than 15 levels, gets lumped to the top 10 to 15).

## How it was trained

1. Mined plotting idioms from public TidyTuesday code (count, fct_lump, fct_reorder, pivot_longer + facets, log axes) and recurring polish choices.
2. Wrote a generator: 60,000 schema + request + code rows over random profiled schemas, many phrasings per request type (every 5th phrasing held out), 15% with polish, plus 8,000 original template rows.
3. Checked a 1,500-row sample in R with `ggplot_build()`: 1,499 built.
4. Replaced column names with placeholders (`@N1@`, `@C1@`, `@D1@`, `@S1@`) so the model works on any data frame.
5. Trained from scratch, then fine-tuned (1,800 + 1,100 + 600 steps x 32 rows, 2-core CPU).
6. Tested: every generated plot is run in R.

## Model report

| Item | Value |
|---|---|
| Parameters | 13.8M: 8 layers, d_model 384, 6 heads (2 KV), SwiGLU, RoPE, QK-norm, hashed n-gram memory, tied embeddings |
| Observations | 68,000 training rows, 600 validation rows |
| y | next token of the code (584-token vocabulary); loss only on code tokens |
| X | schema with profile tags + request, names replaced by placeholders |
| Preprocessing | placeholders for column names and quoted strings; no scaling |
| Loss | cross-entropy |
| Testing | greedy decoding; each plot run in R on real or schema-matched fake data |

## Results

Share of requests where the code runs in R and does what was asked (`docs/results.json`):

| Test | v5 (before) | v8 (this release) |
|---|---|---|
| 29 requests from 10 unseen screencast notebooks, real data | 24.1% | 37.9% |
| 100 polish requests | 0% | 99.0% |
| 300 requests in wording never seen in training | 73.0% | 81.7% |
| 40 natural requests on real TidyTuesday data | 95.0% | 90.0% |
| 150 original template prompts | 100% | 100% |

Known gaps: monthly totals and monthly counts (only yearly versions are in the data), copying small numbers like "top 3", and column names must be typed as in the schema (plurals and capitals are fine).

## Layout

| Path | What |
|---|---|
| `weights/ggllm-v8.pt` | PyTorch checkpoint (fp16, 28 MB) |
| `python/` | tokenizer + model (`ggllm_core.py`), data generators (`data_pipeline.py`, `data_v5.py`, `data_v6.py`, `data_v7.py`), training (`train_ggllm.py`, `finetune.py`), R checking (`verify_v5.py`), evaluation (`eval_v5.py`, `eval_v7.py`), CLI (`serve_ggllm.py`) |
| `web/` | JavaScript model, fp16 weights, fake-data builder, 10 TidyTuesday datasets, example gallery |
| `docs/` | gallery image and results |

Datasets in `web/data` come from the TidyTuesday project (rfordatascience/tidytuesday); each keeps its original source and terms.

## License

Code and weights: MIT.
