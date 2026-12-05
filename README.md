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

## ruff
Use ruff to fix code formatting. Run manually using:

```bash
ruff check .  
ruff check --fix .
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

- All config options can be found in `config/presidency_queries.yaml`, including war names, title searches, scoring settings, etc.
- Gerhard Peters and John T. Woolley, *The American Presidency Project*.

## Data files

- `data/documents.jsonl` — one document per line 
- `data/passages.jsonl` — chunked/segmented passages (metadata attached to each passage)
- `data/labels/` — one `.xlsx` sheet per annotator 
- `config/codebook.yaml` -- definitions of stance and theme labels


## Repository layout

```
.
├── .env.example                          #
├── .gitignore                            #
├── Final-Project-Deliverable-II (Blue, Moy, Hanrahan).pdf  #
├── README.md                             #
├── pyproject.toml                        #
├── config/
│   ├── codebook.yaml                     #
│   ├── experiment.yaml                   #
│   ├── presidency_queries.yaml           #
│   └── prompts/
│       ├── classify_stance_theme.txt     #
│       ├── cluster_label.txt             #
│       └── theme_statements.txt          #
├── data/
│   ├── documents.jsonl                   #
│   ├── passages.jsonl                    #
│   ├── cache/llm/                        #
│   ├── raw/presidency/candidates.csv     #
│   ├── labels/
│   │   ├── INSTRUCTIONS.md               #
│   │   ├── annotator_am.xlsx             #
│   │   ├── annotator_ch.xlsx             #
│   │   ├── annotator_tb.xlsx             #
│   │   ├── adjudication.xlsx             #
│   │   ├── gold.csv                      #
│   │   └── recall_check_ids.txt          #
│   └── llm_labels/
│       ├── corpus_labels.csv             #
│       ├── dev_v1/
│       │   ├── batches/                  #
│       │   ├── disagreements.csv         #
│       │   ├── labels.csv                #
│       │   ├── manifest.json             #
│       │   └── scores.json               #
│       └── full_v1/
│           ├── batches/                  #
│           ├── labels.csv                #
│           └── manifest.json             #
├── docs/worklog/2026-11-28.md            #
├── notebooks/                            #
├── results/
│   ├── runs/                             #
│   └── figures/
│       ├── model_scores.{png,csv}        #
│       ├── stance_all_passages.{png,csv} #
│       ├── stance_war_related.{png,csv}  #
│       └── theme_war_related.{png,csv}   #
├── scripts/
│   ├── 01_collect.py                     #
│   ├── 02_segment.py                     #
│   ├── 03_sample_for_labeling.py         #
│   ├── 04_model_scores.py                #
│   ├── 05_timeline.py                    #
│   ├── adjudicate.py                     #
│   ├── check_agreement.py                #
│   ├── check_labels.py                   #
│   ├── llm_label.py                      #
│   └── train_baseline.py                 #
├── src/warthemes/
│   ├── __init__.py                       #
│   ├── adjudicate.py                     #
│   ├── classify.py                       #
│   ├── cluster.py                        #
│   ├── codebook.py                       #
│   ├── collect.py                        #
│   ├── evaluate.py                       #
│   ├── filters.py                        #
│   ├── io.py                             #
│   ├── label.py                          #
│   ├── labelsheet.py                     #
│   ├── llm.py                            #
│   ├── llm_classify.py                   #
│   ├── model_scores.py                   #
│   ├── schema.py                         #
│   ├── segment.py                        #
│   ├── timeline.py                       #
│   ├── loaders/
│   │   ├── __init__.py                   #
│   │   ├── base.py                       #
│   │   ├── chronicling_america.py        #
│   │   ├── guardian.py                   #
│   │   ├── gutenberg.py                  #
│   │   ├── lyrics.py                     #
│   │   └── presidency.py                 #
│   └── vectorize/
│       ├── __init__.py                   #
│       ├── embed.py                      #
│       ├── llm_theme.py                  #
│       └── tfidf.py                      #
└── tests/
    ├── test_adjudicate.py                #
    ├── test_classify.py                  #
    ├── test_codebook.py                  #
    ├── test_collect.py                   #
    ├── test_filters.py                   #
    ├── test_labelsheet.py                #
    ├── test_llm_classify.py              #
    ├── test_presidency.py                #
    ├── test_schema.py                    #
    ├── test_segment_evaluate.py          #
    └── test_timeline.py                  #
```
