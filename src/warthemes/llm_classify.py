"""LLM stance and theme classifier.

A *run* is one labeling pass with a fixed prompt, codebook and model, stored in
data/llm_labels/<run>/:

    manifest.json              prompt/codebook hashes, model, method, settings, dates
    batches/batch_007.ids.json opaque id ("p01") -> passage_id for that batch
    batches/batch_007.prompt.txt   the exact text sent to the model (gitignored; regenerable)
    batches/batch_007.response.json   the model's raw JSON answer, never edited by hand
    labels.csv                 all validated labels, one row per passage

The same prompt files are used two ways, so the results are comparable:
- `api`: sent to the Anthropic Messages API with a JSON schema (needs an API key),
- `agent`: each prompt file is handed to a fresh Claude Code subagent, which reads only
  that file and writes only the response file.

Passages are shuffled across batches and shown with opaque ids, so a batch doesn't give
away the speech, speaker or date.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import CONFIG_DIR, DATA_DIR
from .codebook import CODEBOOK_PATH, load_codebook
from .llm import DEFAULT_MODEL, anthropic_text, fill, load_prompt, prompt_hash
from .schema import Stance, Theme

PROMPT_PATH = CONFIG_DIR / "prompts" / "classify_stance_theme.txt"
RUNS_DIR = DATA_DIR / "llm_labels"
LABEL_COLUMNS = ["passage_id", "stance", "theme", "secondary_theme", "confidence", "rationale", "batch"]

StanceValue = Literal[tuple(s.value for s in Stance)]
ThemeValue = Literal[tuple(t.value for t in Theme)]


class ItemOutput(BaseModel):
    """Claude's label for one passage, as the response JSON schema requires."""

    model_config = ConfigDict(extra="forbid")
    id: str
    rationale: str
    stance: StanceValue
    theme: ThemeValue
    secondary_theme: ThemeValue | Literal[""]
    confidence: int = Field(ge=1, le=3)


class BatchOutput(BaseModel):
    """Claude's response for one batch: one ItemOutput per passage."""

    model_config = ConfigDict(extra="forbid")
    labels: list[ItemOutput]


# JSON schema for the API's structured output; mirrors BatchOutput.
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "labels": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "rationale": {"type": "string"},
                    "stance": {"type": "string", "enum": [s.value for s in Stance]},
                    "theme": {"type": "string", "enum": [t.value for t in Theme]},
                    "secondary_theme": {"type": "string", "enum": [t.value for t in Theme] + [""]},
                    "confidence": {"type": "integer", "enum": [1, 2, 3]},
                },
                "required": ["id", "rationale", "stance", "theme", "secondary_theme", "confidence"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["labels"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------- building batches


def make_batches(passage_ids: list[str], batch_size: int, seed: int) -> list[list[str]]:
    """Shuffle, then cut into batches of at most batch_size (sizes differ by at most one)."""
    ids = sorted(passage_ids)
    random.Random(seed).shuffle(ids)
    n = max(1, -(-len(ids) // batch_size))
    return [ids[i::n] for i in range(n)]


def opaque_ids(n: int) -> list[str]:
    """Return `n` short ids (p01, p02, ...) that hide the real passage ids from the model."""
    width = max(2, len(str(n)))
    return [f"p{i:0{width}d}" for i in range(1, n + 1)]


def render_prompt(template: str, codebook_text: str, texts: list[str]) -> tuple[str, list[str]]:
    """Fill the template; returns (prompt, opaque ids in order)."""
    ids = opaque_ids(len(texts))
    blocks = "\n\n".join(f'<passage id="{i}">\n{t.strip()}\n</passage>' for i, t in zip(ids, texts))
    return fill(template, codebook=codebook_text.strip(), passages=blocks), ids


def parse_response(raw: str, id_map: dict[str, str]) -> list[dict]:
    """Validate a batch answer against the schema and the batch's ids. Raises ValueError
    with every problem listed. Returns one dict per passage, keyed by real passage_id."""
    text = raw.strip()
    if text.startswith("```"):  # tolerate a fenced answer from the agent path
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        out = BatchOutput.model_validate_json(text)
    except ValidationError as e:
        raise ValueError(f"response doesn't match the schema: {e}") from e
    got = [item.id for item in out.labels]
    problems = []
    if missing := [i for i in id_map if i not in got]:
        problems.append(f"missing ids {missing}")
    if unknown := [i for i in got if i not in id_map]:
        problems.append(f"unknown ids {unknown}")
    if dups := sorted({i for i in got if got.count(i) > 1}):
        problems.append(f"duplicate ids {dups}")
    if problems:
        raise ValueError("; ".join(problems))
    rows = []
    for item in out.labels:
        secondary = "" if item.secondary_theme == item.theme else item.secondary_theme
        rows.append(
            {
                "passage_id": id_map[item.id],
                "stance": item.stance,
                "theme": item.theme,
                "secondary_theme": secondary,
                "confidence": item.confidence,
                "rationale": item.rationale,
            }
        )
    return rows


# ---------------------------------------------------------------- runs on disk


class Run:
    """One labeling run: its folder, manifest and batch files under data/llm_labels/<name>/."""

    def __init__(self, name: str, root: Path = RUNS_DIR):
        """Point the run at `root`/`name`; this does not create any files."""
        self.name, self.dir = name, Path(root) / name
        self.batches_dir = self.dir / "batches"

    @property
    def manifest(self) -> dict:
        """The run's settings from manifest.json."""
        return json.loads((self.dir / "manifest.json").read_text())

    def write_manifest(self, manifest: dict) -> None:
        """Write the run's settings to manifest.json."""
        (self.dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    def batch_names(self) -> list[str]:
        """Return the names of all batches in the run, sorted."""
        return sorted(p.name.removesuffix(".ids.json") for p in self.batches_dir.glob("*.ids.json"))

    def ids_path(self, b: str) -> Path:
        """Path of the file that maps opaque ids to passage ids for batch `b`."""
        return self.batches_dir / f"{b}.ids.json"

    def prompt_path(self, b: str) -> Path:
        """Path of the prompt file for batch `b`."""
        return self.batches_dir / f"{b}.prompt.txt"

    def response_path(self, b: str) -> Path:
        """Path of Claude's response file for batch `b`."""
        return self.batches_dir / f"{b}.response.json"

    def pending(self) -> list[str]:
        """Return the batches that have no response yet."""
        return [b for b in self.batch_names() if not self.response_path(b).exists()]


def prepare_run(
    run: Run,
    passages: pd.DataFrame,
    *,
    model: str = DEFAULT_MODEL,
    method: str,
    batch_size: int = 25,
    seed: int = 42,
    effort: str = "medium",
    prompt_path: Path = PROMPT_PATH,
    codebook_path: Path = CODEBOOK_PATH,
    description: str = "",
) -> int:
    """Write a run's batches and manifest. `passages` needs passage_id and text."""
    if run.dir.exists():
        raise FileExistsError(f"{run.dir} already exists; pick a new run name")
    template = load_prompt(prompt_path)
    codebook_text = Path(codebook_path).read_text(encoding="utf-8")
    text_by_id = dict(zip(passages["passage_id"], passages["text"]))
    batches = make_batches(list(text_by_id), batch_size, seed)

    run.batches_dir.mkdir(parents=True)
    width = len(str(len(batches)))
    for i, ids in enumerate(batches):
        name = f"batch_{i:0{max(3, width)}d}"
        prompt, opaque = render_prompt(template, codebook_text, [text_by_id[p] for p in ids])
        run.prompt_path(name).write_text(prompt, encoding="utf-8")
        run.ids_path(name).write_text(json.dumps(dict(zip(opaque, ids)), indent=1) + "\n")

    run.write_manifest(
        {
            "run": run.name,
            "description": description,
            "method": method,
            "model": model,
            "effort": effort if method == "api" else None,
            "prompt_file": str(Path(prompt_path).relative_to(CONFIG_DIR.parent)),
            "prompt_template_hash": prompt_hash(template),
            "codebook_version": load_codebook(codebook_path)["version"],
            "codebook_hash": prompt_hash(codebook_text),
            "batch_size": batch_size,
            "seed": seed,
            "n_passages": len(text_by_id),
            "n_batches": len(batches),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    )
    return len(batches)


def run_api(run: Run, call: Callable[[str, str, dict], str] | None = None, log=print) -> int:
    """Send every pending batch to the API; writes each response as it arrives, so an
    interrupted run resumes where it stopped. Returns the number of batches sent."""
    m = run.manifest
    if m["method"] != "api":
        raise ValueError(f"run {run.name} was prepared for method {m['method']!r}, not 'api'")
    call = call or (lambda prompt, model, cfg: anthropic_text(prompt, model, output_config=cfg))
    cfg = {"effort": m["effort"], "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}}
    sent = 0
    for b in run.pending():
        raw = call(run.prompt_path(b).read_text(encoding="utf-8"), m["model"], cfg)
        parse_response(raw, json.loads(run.ids_path(b).read_text()))  # fail loudly before saving
        run.response_path(b).write_text(raw.strip() + "\n", encoding="utf-8")
        sent += 1
        log(f"[api] {b} done")
    return sent


def collect_labels(run: Run) -> tuple[pd.DataFrame, list[str]]:
    """Validate every response; returns (labels, problems). Missing or invalid batches are
    listed in problems and left out of labels, so they can be redone."""
    rows, problems = [], []
    for b in run.batch_names():
        path = run.response_path(b)
        if not path.exists():
            problems.append(f"{b}: no response yet")
            continue
        try:
            batch_rows = parse_response(
                path.read_text(encoding="utf-8"), json.loads(run.ids_path(b).read_text())
            )
        except ValueError as e:
            problems.append(f"{b}: {e}")
            continue
        rows += [{**r, "batch": b} for r in batch_rows]
    return pd.DataFrame(rows, columns=LABEL_COLUMNS), problems


AGENT_TASK = """\
You are labeling one batch of passages for a research project. Do exactly this and nothing else:

1. Read the file {prompt_path}. It contains the instructions, the codebook and the passages.
2. Follow those instructions and label every passage.
3. Write your answer, the single JSON object the instructions ask for and nothing else, to
   {response_path} using the Write tool.

Rules:
- Do not open, list or search any other file or directory, and do not run commands.
  The labels must come only from the instructions and passages in that one file.
- Do not look up the passages or try to identify the speeches.
- Reply with one line when done: the number of passages you labeled.
"""


def agent_task(run: Run, batch: str) -> str:
    """Return the task text to give a Claude Code subagent for one batch."""
    return AGENT_TASK.format(
        prompt_path=run.prompt_path(batch).resolve(), response_path=run.response_path(batch).resolve()
    )
