"""Label passages with the LLM classifier, and score the labels against the hand labels.

    # 1. write the batches for a run (the 300 hand-labeled dev passages here)
    python scripts/llm_label.py prepare --run dev_v1 --method agent --labeled-only
    python scripts/llm_label.py prepare --run full_v1 --method api --split all

    # 2a. API path: send every pending batch (needs ANTHROPIC_API_KEY or `ant auth login`)
    python scripts/llm_label.py api --run full_v1
    # 2b. agent path: print the task for one batch, to hand to a fresh Claude Code subagent
    python scripts/llm_label.py agent-task --run dev_v1 --batch batch_000

    # 3. validate all responses and write labels.csv
    python scripts/llm_label.py collect --run dev_v1
    # 4. compare with the hand labels (dev) the same way the baseline was scored
    python scripts/llm_label.py score --run dev_v1
    # 5. one label per passage for the whole corpus, from runs with the same prompt
    python scripts/llm_label.py combine --runs dev_v1 full_v1

    python scripts/llm_label.py status --run dev_v1

Runs live in data/llm_labels/<run>/. See src/warthemes/llm_classify.py for the layout.
"""

import argparse
import json
import logging

import numpy as np
import pandas as pd
import yaml

from warthemes import CONFIG_DIR, DOCUMENTS_PATH, LABELS_DIR, PASSAGES_PATH
from warthemes.classify import TARGETS, bootstrap_ci, score, training_labels
from warthemes.io import passages_df, read_documents
from warthemes.llm_classify import Run, agent_task, collect_labels, prepare_run, run_api
from warthemes.log import setup_logging

logger = logging.getLogger("llm_label")


def human_labels(passages: pd.DataFrame) -> pd.DataFrame:
    """Hand labels for training and scoring: gold.csv for shared passages, else the annotator's label."""
    sheets = [p for p in sorted(LABELS_DIR.glob("annotator_*.xlsx")) if p.stem.count("_") == 1]
    return training_labels(sheets, LABELS_DIR / "gold.csv", passages)


def cmd_prepare(args, cfg) -> None:
    """Write the batches and manifest for a new run."""
    passages = passages_df(PASSAGES_PATH)
    passages = passages[passages["genre"].isin(args.genres)]
    for name in args.exclude_run:  # e.g. reuse dev_v1's labels instead of relabeling
        done = pd.read_csv(Run(name).dir / "labels.csv", dtype=str)["passage_id"]
        before = len(passages)
        passages = passages[~passages["passage_id"].isin(done)]
        logger.info(f"[exclude] {before - len(passages)} passages already labeled in run {name}")
    if args.labeled_only:
        passages = passages[passages["passage_id"].isin(human_labels(passages)["passage_id"])]
    elif args.split != "all":
        passages = passages[passages["split"] == args.split]
    n = prepare_run(
        Run(args.run),
        passages,
        method=args.method,
        model=cfg["llm"]["model"],
        batch_size=args.batch_size or cfg["classify"]["batch_size"],
        seed=cfg["classify"]["seed"],
        effort=cfg["classify"]["effort"],
        prompt_path=CONFIG_DIR.parent / cfg["classify"]["prompt"],
        description=args.description,
    )
    logger.info(f"{args.run}: {len(passages)} passages in {n} batches -> {Run(args.run).dir}")


def cmd_status(args, _cfg) -> None:
    """Log a run's settings and how many batches are answered."""
    run = Run(args.run)
    m = run.manifest
    pending = run.pending()
    logger.info(
        f"{run.name}: method {m['method']}, model {m['model']}, codebook v{m['codebook_version']}, "
        f"prompt {m['prompt_template_hash']}"
    )
    logger.info(f"{m['n_batches'] - len(pending)} of {m['n_batches']} batches answered")
    if pending:
        logger.info(f"pending: {' '.join(pending)}")


def cmd_collect(args, _cfg) -> None:
    """Validate all responses of a run and write labels.csv."""
    run = Run(args.run)
    labels, problems = collect_labels(run)
    for p in problems:
        logger.warning(p)
    if problems and not args.partial:
        raise SystemExit(
            f"{len(problems)} batches missing or invalid; labels.csv not written "
            "(redo them, or pass --partial)"
        )
    labels.to_csv(run.dir / "labels.csv", index=False)
    m = run.manifest
    m["collected"] = {"n_labels": len(labels), "complete": not problems}
    run.write_manifest(m)
    logger.info(f"{len(labels)} labels -> {run.dir / 'labels.csv'}")
    logger.info(f"stance: {labels['stance'].value_counts().to_dict()}")


def cmd_score(args, _cfg) -> None:
    """Score a run's labels against the hand labels; write scores.json and disagreements.csv."""
    run = Run(args.run)
    llm = pd.read_csv(run.dir / "labels.csv", dtype=str, keep_default_na=False)
    human = human_labels(passages_df(PASSAGES_PATH))
    df = human.merge(llm, on="passage_id", suffixes=("", "_llm"))
    if df.empty:
        raise SystemExit("no overlap between this run and the hand-labeled passages")
    logger.info(
        f"{len(df)} passages with both a hand label and an LLM label "
        f"({(df.label_source == 'gold').sum()} gold, {(df.label_source != 'gold').sum()} single-annotator)"
    )
    gold = (df.label_source == "gold").to_numpy()
    out = {}
    for t in TARGETS:
        # macro-F1 averages over the classes humans actually used; a class only the LLM
        # predicted (e.g. one stray "mixed") still counts as errors but isn't a 0-F1 class
        human_classes = sorted(set(df[t]))
        allm = score(df[t], df[f"{t}_llm"], labels=human_classes)
        allm["ci95"] = {
            k: bootstrap_ci(df[t], df[f"{t}_llm"], df.doc_id, k, labels=human_classes)
            for k in ("accuracy", "macro_f1")
        }
        goldm = score(df[t][gold], df[f"{t}_llm"][gold], labels=sorted(set(df[t][gold])))
        out[t] = {"all_labeled": allm, "gold_only": goldm}
        lo, hi = allm["ci95"]["macro_f1"]
        logger.info(t.upper())
        logger.info(
            f"all {allm['n']:>3}: acc {allm['accuracy']:.3f}  macro-F1 {allm['macro_f1']:.3f}  "
            f"95% CI [{lo:.2f}, {hi:.2f}]   (always '{allm['majority_class']}': acc {allm['majority_accuracy']:.3f})"
        )
        logger.info(f"gold {goldm['n']:>2}: acc {goldm['accuracy']:.3f}  macro-F1 {goldm['macro_f1']:.3f}")
        for lab, c in allm["per_class"].items():
            logger.info(
                f"{lab:<22} {c['precision']:.2f} / {c['recall']:.2f} / {c['f1']:.2f}   {c['support']}"
            )
        cm = pd.DataFrame(allm["confusion"], index=allm["labels"], columns=allm["labels"])
        logger.info("confusion (rows = human, cols = LLM):\n    %s", cm.to_string().replace("\n", "\n    "))
    (run.dir / "scores.json").write_text(
        json.dumps(out, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    )
    errors = df[(df.stance != df.stance_llm) | (df.theme != df.theme_llm)]
    errors[["passage_id", "label_source", "stance", "stance_llm", "theme", "theme_llm", "rationale"]].to_csv(
        run.dir / "disagreements.csv", index=False
    )
    logger.info(f"wrote {run.dir / 'scores.json'} and disagreements.csv ({len(errors)} rows)")


def cmd_combine(args, _cfg) -> None:
    """Merge collected runs into one label per passage for the whole corpus."""
    passages = passages_df(PASSAGES_PATH)
    passages = passages[passages["genre"].isin(args.genres)]
    frames = []
    for name in args.runs:
        run = Run(name)
        m = run.manifest
        if not m.get("collected", {}).get("complete"):
            raise SystemExit(f"run {name} isn't fully collected; run `collect --run {name}` first")
        frames.append(
            pd.read_csv(run.dir / "labels.csv", dtype=str, keep_default_na=False).assign(
                run=name, prompt_template_hash=m["prompt_template_hash"], codebook_hash=m["codebook_hash"]
            )
        )
    labels = pd.concat(frames, ignore_index=True)
    if labels[["prompt_template_hash", "codebook_hash"]].drop_duplicates().shape[0] != 1:
        raise SystemExit("these runs used different prompts or codebooks; they can't be combined")
    dup = labels["passage_id"].duplicated(keep=False)
    if dup.any():
        raise SystemExit(f"passages labeled in more than one run: {sorted(set(labels[dup].passage_id))[:5]}")
    missing = sorted(set(passages["passage_id"]) - set(labels["passage_id"]))
    if missing:
        raise SystemExit(f"{len(missing)} passages have no label, e.g. {missing[:5]}")
    authors = pd.DataFrame(
        [{"doc_id": d.doc_id, "president": d.author} for d in read_documents(DOCUMENTS_PATH)]
    )
    passages = passages.merge(authors, on="doc_id", how="left")
    out = passages[["passage_id", "doc_id", "conflict", "year", "president", "party", "split"]].merge(
        labels.drop(columns=["prompt_template_hash", "codebook_hash"]), on="passage_id", validate="one_to_one"
    )
    path = Run(args.runs[0]).dir.parent / args.out
    out.to_csv(path, index=False)
    logger.info(f"{len(out)} passages -> {path}")
    logger.info("\n%s", pd.crosstab(out["conflict"], out["stance"], normalize="index").round(2).to_string())


def main() -> None:
    """Parse the subcommand and run it."""
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--run", required=True)
    p.add_argument("--method", choices=["agent", "api"], required=True)
    p.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    p.add_argument("--labeled-only", action="store_true", help="only the hand-labeled round-1 passages")
    p.add_argument("--genres", nargs="+", default=["speech"])
    p.add_argument("--batch-size", type=int)
    p.add_argument("--description", default="")
    p.add_argument("--exclude-run", nargs="*", default=[], help="skip passages labeled in these runs")
    c = sub.add_parser("combine")
    c.add_argument("--runs", nargs="+", required=True)
    c.add_argument("--genres", nargs="+", default=["speech"])
    c.add_argument("--out", default="corpus_labels.csv")
    for name in ("status", "api", "collect", "score", "agent-task"):
        s = sub.add_parser(name)
        s.add_argument("--run", required=True)
        if name == "collect":
            s.add_argument("--partial", action="store_true")
        if name == "agent-task":
            s.add_argument("--batch", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load((CONFIG_DIR / "experiment.yaml").read_text())

    if args.cmd == "api":
        logger.info(f"[api] sent {run_api(Run(args.run))} batches")
    elif args.cmd == "agent-task":
        print(agent_task(Run(args.run), args.batch))
    else:
        {
            "prepare": cmd_prepare,
            "status": cmd_status,
            "collect": cmd_collect,
            "score": cmd_score,
            "combine": cmd_combine,
        }[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
