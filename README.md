# warthemes

**Research question:** How has the way U.S. presidents talk about war changed from the
Civil War to Iraq/Afghanistan, in **stance** (pro / anti / neutral / mixed) and **theme**
(justification, sacrifice, unity, peace, ...)?

- **Primary corpus:** presidential speeches (American Presidency Project), the only genre
  with consistent coverage of every conflict. Claims are about *official rhetoric*, not
  public opinion.
- **Secondary comparison:** songs, poems, novels, news, analyzed per genre and never pooled
  with speeches, so a change in genre mix can't look like a change over time.
- **Validation:** before trusting any trend, show that the classifier tracks stance/theme
  (agreement with hand labels) and not surface features like genre or era vocabulary.

DSAN 5400 final project — Blue, Moy, Hanrahan.

## Setup

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env   # add your LLM API key
pytest
```

## Pipeline

Run the scripts in order. Each reads/writes files under `data/` or `results/`.

| Step | Script | Output |
|---|---|---|
| 1 | `scripts/01_collect.py` | `data/documents.jsonl` |
| 2 | `scripts/02_segment.py` | `data/passages.jsonl` |
| 3 | `scripts/03_sample_for_labeling.py` | `data/labels/annotator_*.csv` templates |
| 4 | `scripts/04_run_experiment.py` | `results/runs/<run_id>/` |
| 5 | `scripts/05_evaluate.py` | `results/runs/<run_id>/metrics.json` |
| 6 | `scripts/06_timeline.py` | `results/figures/` (stance and theme by conflict) |
| 7 | `scripts/07_model_scores.py` | `results/figures/model_scores.{png,csv}` |

### Collecting presidential speeches

Choosing which speeches to include is a research decision, so it goes through a
reviewed CSV instead of happening silently inside the scraper:

```bash
python -m warthemes.loaders.presidency discover          # search per conflict -> data/raw/presidency/candidates.csv
python -m warthemes.loaders.presidency select --per-conflict 40   # fill blank `include` cells
python -m warthemes.loaders.presidency status            # included/excluded/blank per conflict
# review candidates.csv: set include to 1 or 0 by hand where the auto-pick is wrong
python -m warthemes.loaders.presidency download          # fetch include=1 pages (cached)
python scripts/01_collect.py presidency --no-download    # parse -> data/documents.jsonl
```

- Search terms and date ranges per conflict are in `config/presidency_queries.yaml`.
- `select` never changes a 0 or 1 you set by hand, and `discover` can be rerun without losing them.
- The site asks for a 10 s crawl delay, which the loader follows: discovery takes a few
  minutes and ~300 speeches take ~50 min to download, once. After that everything comes from
  the cache in `data/raw/presidency/html/`.
- Cite the source: Gerhard Peters and John T. Woolley, *The American Presidency Project*.

## Data files

- **`data/documents.jsonl`** — one whole text per line (see `Document` in `src/warthemes/schema.py`).
- **`data/passages.jsonl`** — segmented passages; document metadata is copied onto each
  passage so no joins are needed. `split` (dev/test) is assigned per *document*.
- **`data/labels/`** — one `.xlsx` sheet per annotator; `adjudication.xlsx`, where the group
  settles disagreements (`scripts/adjudicate.py`); and the resulting `gold.csv`.
  Each passage gets a **stance** and a **theme**, labeled independently. Definitions live in
  `config/codebook.yaml`. **Agree on the codebook before labeling.**

All enums (genre, conflict, party, rights, stance, theme) are defined once in `schema.py`, and every JSONL
line is validated on read and write.

## Conventions

- Logic lives in `src/warthemes/`; `scripts/` are thin entry points; `notebooks/` are for
  exploration only.
- Tune prompts and parameters on `split == "dev"`; report final numbers on `test`.
- Don't commit copyrighted text: `data/raw/` is gitignored, and passages with
  `rights: copyrighted_excerpt` should be regenerated from loaders rather than shared.
- LLM calls go through `warthemes.llm.cached_call` so reruns are free and reproducible.

## Who owns what

| Area | Owner |
|---|---|
| Loaders: presidency, gutenberg | TBD |
| Loaders: lyrics, news | TBD |
| Vectorizers + clustering | TBD |
| Evaluation + timeline | TBD |
| Codebook + labeling coordination | TBD |
