DSAN 5400 final project
Tyler Blue, Andrew Moy, Cole Hanrahan

# Presidential Rhetoric for War: Stance and Theme

Research question: How has the way U.S. presidents talk about war changed from the
Civil War to Iraq/Afghanistan, in **stance** (pro / anti / neutral / mixed) and **theme**
(justification, sacrifice, unity, peace, ...)?

- Primary corpus: presidential speeches (American Presidency Project), the only genre
  with consistent coverage of every conflict. Claims are about *official rhetoric*, not
  public opinion.

- Primary package - `src/warthemes`
  - Python package for collecting, segmenting, labeling, and analyzing speeches
  - `warthemes.loaders.presidency` for downloading speeches from the American Presidency Project 
- Entry Points - `scripts/`
  - Scripts that call package functions to run the full pipeline
  - See ## Pipeline below for the order of execution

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

## Architecture

### Data flow

Each box is a file; each arrow is the script that makes the next file. Dashed boxes are manual steps.

```mermaid
flowchart TD
    Q[config/presidency_queries.yaml] -->|presidency discover + select| C[data/raw/presidency/candidates.csv]
    C -.->|manual review: include 1/0| C
    C -->|presidency download| H[data/raw/presidency/html/]
    H -->|01_collect.py| D[data/documents.jsonl]
    D -->|02_segment.py| P[data/passages.jsonl]

    P -->|03_sample_for_labeling.py<br/>war filter + sample| S[data/labels/annotator_*.xlsx]
    S -.->|annotators label by hand| S
    S -->|check_agreement.py| K[/kappa report/]
    S -->|adjudicate.py make| A[data/labels/adjudication.xlsx]
    A -.->|group meeting| A
    A -->|adjudicate.py apply| G[data/labels/gold.csv]

    P -->|llm_label.py --run dev_v1<br/>300 hand-labeled passages| L1[data/llm_labels/dev_v1/]
    P -->|llm_label.py --run full_v1<br/>other 1,116 passages| L2[data/llm_labels/full_v1/]
    L1 & L2 -->|llm_label.py combine| CL[data/llm_labels/corpus_labels.csv]

    G & L1 & S -->|04_model_scores.py<br/>Claude vs. TF-IDF baseline| F1[results/figures/model_scores]
    CL -->|05_timeline.py| F2[results/figures/stance_* and theme_*]
```

### Package structure

Scripts in `scripts/` are thin entry points; the logic is in the `warthemes` package (`src/warthemes/`).
Arrows point from a module to the modules it imports.

```mermaid
flowchart LR
    subgraph scripts["scripts/"]
        s1[01_collect]
        s2[02_segment]
        s3[03_sample_for_labeling]
        s4[04_model_scores]
        s5[05_timeline]
        sa[adjudicate]
        sk[check_agreement / check_labels]
        sl[llm_label]
        sb[train_baseline]
    end

    subgraph pkg["src/warthemes/"]
        loaders[loaders/<br/>base, presidency]
        collect
        segment
        filters
        codebook
        labelsheet
        adjudicate
        evaluate
        classify[classify<br/>TF-IDF baseline]
        llmc[llm_classify]
        llm
        model_scores
        timeline
        io
        schema[schema<br/>record types + enums]
    end

    s1 --> loaders & collect & io
    s2 --> segment & io
    s3 --> filters & codebook & labelsheet & io
    s4 --> model_scores & classify & io
    s5 --> timeline
    sa --> adjudicate
    sk --> evaluate & io
    sl --> llmc & classify & io
    sb --> classify & io

    model_scores --> classify & timeline
    llmc --> llm & codebook & schema
    adjudicate --> labelsheet & io
    labelsheet --> codebook
    loaders & collect & segment & timeline & classify & io --> schema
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
├── .env.example                          # env var file template to copy
├── pyproject.toml                        # package dependencies and settings
├── config/
│   ├── codebook.yaml                     # definitions of stance and theme labels
│   ├── experiment.yaml                   # general settings 
│   ├── presidency_queries.yaml           # settings for data collection -- titles, scoring, etc.
│   └── prompts/
│       └── classify_stance_theme.txt     # Promprt for LLM classification of stance and theme
├── data/
│   ├── documents.jsonl                   # downloaded speeches
│   ├── passages.jsonl                    # chunked passages
│   ├── raw/presidency/candidates.csv     # list of all docs available, with inclusion flags
│   ├── labels/
│   │   ├── INSTRUCTIONS.md               # instructions for manual annotators
│   │   ├── adjudication.xlsx             # annotator disagreements and adjudication
│   │   ├── gold.csv                      # 60 'ground truth' labeled passages for model evaluation
│   │   └── recall_check_ids.txt          # Check for filtering of non-war passages
│   └── llm_labels/
│       ├── corpus_labels.csv             # Claude's labels for the full corpus
│       ├── dev_v1/
│       │   ├── batches/                  # passage IDs per batch, Claude's raw response, per batch of 25
│       │   ├── disagreements.csv         # passages where Claude's label differs from the hand label
│       │   ├── labels.csv                # Claude's stance/theme for the 300 hand-labeled dev passages
│       │   ├── manifest.json             # run settings: model, prompt hash, codebook version, batch size
│       │   └── scores.json               # Claude's accuracy and F1 against the hand labels
│       └── full_v1/
│           ├── batches/                  # passage IDs sent and Claude's raw response, per batch of 25
│           ├── labels.csv                # Claude's stance/theme for the other 1,116 passages
│           └── manifest.json             # run settings: model, prompt hash, codebook version, batch size
├── results/
│   └── figures/
│       ├── model_scores.{png,csv}        # Claude vs. TF-IDF baseline scores against gold labels (step 4)
│       ├── stance_all_passages.{png,csv} # stance share by conflict, all speech passages (step 5)
│       ├── stance_war_related.{png,csv}  # stance share by conflict, war only(step 5)
│       └── theme_war_related.{png,csv}   # theme share by conflict, war only (step 5)
├── scripts/
│   ├── 01_collect.py                     # run loaders; write data/documents.jsonl
│   ├── 02_segment.py                     # split documents into passages; assign dev/test split
│   ├── 03_sample_for_labeling.py         # filter and sample passages; write annotator sheets
│   ├── 04_model_scores.py                # score Claude and TF-IDF baseline against gold labels
│   ├── 05_timeline.py                    # stance and theme by conflict charts
│   ├── adjudicate.py                     # make adjudication sheet; build gold.csv from decisions
│   ├── check_agreement.py                # print Cohen's kappa between annotators
│   ├── check_labels.py                   # check one annotator sheet for missing or invalid rows
│   ├── llm_label.py                      # run the Claude labeler: prepare, send, collect, score, combine
│   └── train_baseline.py                 # train and cross-validate the TF-IDF baseline
├── src/warthemes/
│   ├── adjudicate.py                     # disagreement detection -> gold.csv 
│   ├── classify.py                       # TF-IDF + logistic regression baseline; grouped cross-validation
│   ├── codebook.py                       # load config/codebook.yaml and its examples
│   ├── collect.py                        # merge documents.jsonl (with idempotency! no loss)
│   ├── evaluate.py                       # kappa agreement between manual annotators
│   ├── filters.py                        # war-word filter (>= 2 war terms) used in step 3
│   ├── io.py                             # validated JSONL / CSV / label-sheet read and write
│   ├── labelsheet.py                     # write .xlsx labeling sheets 
│   ├── llm.py                            # prompt helpers and one Anthropic API call
│   ├── llm_classify.py                   # Claude labeler: batches, prompt, response parsing, scoring
│   ├── model_scores.py                   # score table and chart for step 4
│   ├── schema.py                         # record types and allowed values (genres, conflicts, stances, themes)
│   ├── segment.py                        # chunking and dev/test split
│   ├── timeline.py                       # bootstrap CIs and charts for step 5
│   └── loaders/
│       ├── base.py                       # Loader class/interface definition
│       └── presidency.py                 # Loader for American Presidency Project speeches
└── tests/
    ├── test_adjudicate.py                # adjudication sheet and gold.csv
    ├── test_classify.py                  # baseline training labels and grouped CV
    ├── test_codebook.py                  # codebook examples are valid and verbatim
    ├── test_collect.py                   # corpus merge safeguard
    ├── test_filters.py                   # war-word filter
    ├── test_labelsheet.py                # labeling sheet round trip
    ├── test_llm_classify.py              # Claude labeler batches, prompt, parsing (fake API)
    ├── test_presidency.py                # presidency HTML parsing
    ├── test_schema.py                    # record validation
    ├── test_segment_evaluate.py          # segmentation and dev/test split
    └── test_timeline.py                  # timeline tables, CIs and score table
```
