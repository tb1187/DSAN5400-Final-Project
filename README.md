DSAN 5400 final project
Tyler Blue, Andrew Moy, Cole Hanrahan

# Presidential Rhetoric for War: Stance and Theme

**Research question:** How has the way U.S. presidents talk about war changed from the
Civil War to Iraq/Afghanistan, in **stance** (pro / anti / neutral / mixed) and **theme**
(justification, sacrifice, unity, peace, ...)?

- **Primary corpus:** presidential speeches (American Presidency Project), the only genre
  with consistent coverage of every conflict. Claims are about *official rhetoric*, not
  public opinion.

## Setup

Create a virtual environment, install dependencies from `pyproject.toml`, 
add your LLM API key to environment variables, and run tests:

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env   # add your LLM API key
pytest
```

## Pipeline

Run the scripts in order. Each reads/writes files under `data/` or `results/`.
Steps 3a–3e are the labeling steps: step 4 needs `gold.csv` and `dev_v1`; step 5 needs `corpus_labels.csv`.
See the docstring of each script for its full arguments.

| Step | Script | Output | Purpose |
|---|---|---|--|
| 1 | `scripts/01_collect.py` | `data/documents.jsonl` | Download raw data|
| 2 | `scripts/02_segment.py` | `data/passages.jsonl` | Chunk speeches into passages |
| 3 | `scripts/03_sample_for_labeling.py` | `data/labels/annotator_*.xlsx` templates | Samples passages for manual annotation|
| 3a | `scripts/check_agreement.py`, `scripts/adjudicate.py make` → meeting → `apply` | `data/labels/gold.csv` | Write gold labels after clarifying disagreements |
| 3b | `scripts/llm_label.py prepare/api/collect --run dev_v1` | `data/llm_labels/dev_v1/` | Claude labels the hand-labeled dev passages |
| 3c | `scripts/llm_label.py prepare/api/collect --run full_v1` -> `combine --runs dev_v1 full_v1` | `data/llm_labels/corpus_labels.csv` | Claude labels the rest of the corpus; one label per passage |
| 4 | `scripts/04_model_scores.py` | `results/figures/model_scores.{png,csv}` | Train TF-IDF; score TF-IDF and Claude against the gold labels (dev) |
| 5 | `scripts/05_timeline.py` | `results/figures/`  | Results -- stance and theme by conflict|

### Collecting presidential speeches

Before running `01_collect.py`, first choose the corpus/documents to include from the source using the following commands.

```bash
python -m warthemes.loaders.presidency discover          # data/raw/presidency/candidates.csv includes documents related to X conflict.
python -m warthemes.loaders.presidency select --per-conflict 40   # Flags the top 40 options of each conflict for inclusion based on the title.
python -m warthemes.loaders.presidency status            # shows the number of documents included/excluded/blank by conflict
# review candidates.csv and manually change flags of speeches you want to include/exclude

# Below two steps can be combined into one collect.py call if desired.
python -m warthemes.loaders.presidency download          # Download all flagged documents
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
