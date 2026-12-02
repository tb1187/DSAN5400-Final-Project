# Labeling instructions

For: Tyler (tb), Andrew (am), Cole (ch). Codebook version: **0.3**.

## TL;DR: where the project is

- **Question:** how has U.S. presidents' war rhetoric changed from the Civil War to Iraq/Afghanistan? We measure it two ways:
  - **stance:** pro / anti / neutral / mixed
  - **theme:** justification, sacrifice, unity, peace, and so on
- **Corpus (done):** 152 presidential speeches across 8 conflicts, split into 1,416 passages of ~250 words. Selection is final and reviewed. Every pick and its reason is in `data/raw/presidency/candidates.csv`.
- **Codebook (done, v0.3):** definitions, real examples and hard cases in `config/codebook.yaml`. It is the authority. This page is a summary.
- **Now:** we hand-label a sample of passages. Those labels are the gold standard. Later they will be used to:
  1. measure how much we agree with each other,
  2. test an automatic classifier against them,
  3. trust the classifier on the full corpus for the over-time charts.
- **Work log:** `docs/worklog/2026-11-28.md`.

## Before you start: three calls to settle (≈15 minutes together)

The codebook gives a current ruling for each of these. Talk them over and either confirm or change the ruling. If you change one, update `config/codebook.yaml` and bump its version **before anyone labels**. If we can't meet first, label using the current ruling and add `disagree: <why>` in `notes`.

1. **Anti stance will be rare, and all our anti examples are from Biden.**
   - Presidents seldom argue against the wars they run. Expect few `anti` labels: mostly arguments to *end* a war because it isn't worth it (Biden on Afghanistan, possibly Ford on Vietnam).
   - **Ruling:** that's expected and fine. Don't stretch to find anti.
   - **Question for us:** does an argument to stop fighting count as `anti` even when the president is still defending why the war started?
   - The current rule: if the war should end because it was a mistake or isn't worth it → `anti`. If it should end honorably while defending the fight → `pro`.

2. **Obama's Nobel lecture is labeled `mixed` / `justification`.**
   - *"No matter how justified, war promises human tragedy… war itself is never glorious."*
   - **Ruling:** `mixed`, because it gives equal weight to "war can be justified" and "war is always tragic."
   - **Question for us:** is that a real `mixed`, or does the surrounding justification make it `pro`? This decides how strict we are with `mixed`. The codebook says use it sparingly.

3. **Biden's Memorial Day grief passage is `neutral` stance with theme `trauma_aftermath`.**
   - *"I know the black hole that it leaves in the middle of your chest…"*
   - **Ruling:** `neutral`, because the grief neither honors nor questions a war.
   - **Question for us:** are we comfortable with grief passages being `neutral` rather than leaning `anti`? This affects how memorial speeches are counted over time.

## Your task

- **File:** `data/labels/annotator_<your initials>.xlsx`, with 140 passages each.
  - **60 passages are in all three sheets.** That's how we measure agreement, so **label on your own and don't discuss passages until all three sheets are done.**
  - **80 passages are yours alone.**
- **Opening it:** Excel, LibreOffice, or Google Sheets (File → Import → Upload, then *Replace spreadsheet*; download as **.xlsx** when done). The dropdowns work in all three.

### The sheet

Each row is one passage. Read the `text`, then fill in the **yellow** cells left to right. **Grey** cells are read-only.

| Column | What to enter |
|---|---|
| `passage_id` | Grey. **Don't edit.** |
| `text` | Grey. The passage to read. **Don't edit.** |
| `stance` | Dropdown: `pro`, `anti`, `neutral` or `mixed` |
| `theme` | Dropdown: `justification`, `glory_patriotism`, `sacrifice_duty`, `unity_resolve`, `peace_reconciliation`, `anti_war_futility`, `trauma_aftermath`, `neutral_report` or `other` |
| `secondary_theme` | Dropdown, optional. A clearly present second theme, different from `theme`. |
| `confidence` | Dropdown: `3` = clear, `2` = probable, `1` = guess |
| `notes` | Optional free text. Use it for anything odd, `disagree: …`, or why you picked `other`. |
| `annotator` | Grey. Already filled in. |

- **Dropdowns reject anything that isn't on the list.** Selecting a cell shows a short reminder of what the column means.
- **The second tab, `codebook`,** has every definition and rule, so you don't have to switch windows.
- **Sorting or filtering is fine,** but don't add or delete rows.

### Check your sheet

If you have the project installed (`uv pip install -e .`), run:

```bash
python scripts/check_labels.py data/labels/annotator_<initials>.xlsx
```

It reports how many rows you've finished, lists every invalid row by line number, and shows your label counts. It never changes the file. The dropdowns already prevent invalid values; the checker mainly catches rows you started but didn't finish. If you don't have the code set up, send the file to Tyler and he'll run it.

## Quick reference (the codebook is the authority)

**Decide stance first, then theme. The two are independent.**

**Stance:** the passage's position on *the war it discusses*.

| Stance | Meaning |
|---|---|
| `pro` | Supports entering, continuing or escalating the war, or presents the war as right and worth its costs. |
| `anti` | Opposes the war or its continuation, or calls it wrong, a mistake, or not worth the cost. |
| `neutral` | No evident position: facts, logistics, procedure. |
| `mixed` | Clear support *and* clear reservation with neither dominating. **Rare.** |

**Theme:** the main idea the passage uses.

| Theme | Meaning |
|---|---|
| `justification` | Reasons the war is necessary or right: threats, principles, aims. |
| `glory_patriotism` | Heroism, valor, national pride. **Celebratory** tone. |
| `sacrifice_duty` | Service, honoring the fallen, what we owe them. **Solemn** tone. |
| `unity_resolve` | Stand together, persevere, don't waver. |
| `peace_reconciliation` | Ending the war, negotiating peace, healing, rebuilding. |
| `anti_war_futility` | War as pointless, wasteful, mistaken or deceptive. |
| `trauma_aftermath` | Suffering itself (wounded, grieving, veterans' care) as the focus. |
| `neutral_report` | Facts with no framing. |
| `other` | Not about war, e.g. tariffs or railroads. Say why in `notes`. |

**Rules people most often get wrong:**
- **Judge the passage, not the speech, the speaker or how the war ended.** A thank-you to troops inside a withdrawal speech is not `anti`.
- **Limiting a war while still fighting it is `pro`.** Example: Truman keeping the Korean War in Korea.
- **"Peace with honor," ending a war while defending it, is `pro`.** Ending it because it was a mistake is `anti`.
- **Quoting opponents doesn't make the passage theirs.** Nixon quoting "bring the boys home" in order to reject it is `pro`.
- **Mourning is not automatically `anti`.** If it honors the cause → `pro`. If it questions the cause → `anti`. If neither → `neutral`.
- **For passages about war in general,** such as the Nobel lecture, judge the position on using force.
- **If the passage isn't about a war at all,** use `neutral` + `other`. A few of these were added on purpose as a filter check.

**Don't** look up the speech, speaker or date (the passage IDs are deliberately opaque), and don't open `recall_check_ids.txt` until you're done.

## When you're done

1. Run the checker until it says **All done**.
2. Commit your sheet, or send it to Tyler: `git add data/labels/annotator_<initials>.xlsx && git commit -m "Labels: <initials>"`.
3. After all three are in, we'll:
   - compute agreement (Cohen's κ for stance and for theme) on the 60 shared passages: `python scripts/check_agreement.py`,
   - meet to settle disagreements into `data/labels/gold.csv` (below),
   - note any codebook changes that came up and bump its version.

## Settling disagreements (the adjudication meeting)

Disagreements are settled by the three of us talking them through. No model decides a gold label.

1. **Before the meeting** (one person): `python scripts/adjudicate.py make` writes `data/labels/adjudication.xlsx`. It has one row per shared passage where we disagreed on stance or theme. Unanimous passages aren't in it; they go straight into gold.
2. **In the meeting,** share the sheet on screen. For each row:
   - Read the `text`, then the votes (`stance_votes`, `theme_votes`, `secondary_votes`, `confidence_votes`) and everyone's `annotator_notes`. The `*_majority` columns show the vote split, e.g. `pro (2-1)`.
   - **Rule we used (round 1):** where a field has a 2–1 majority, accept it unless someone makes a codebook-based case against it. Where there's no majority (a three-way split), discuss it and decide by the codebook.
   - Fill in the yellow cells: `final_stance`, `final_theme`, optional `final_secondary_theme`, `confidence` (how sure the group is), and a one-line `rationale`. **The rationale is required**; it becomes the `notes` in gold.csv and our record for the write-up.
   - **Green cells** are fields everyone already agreed on (e.g. same stance, different theme). They're pre-filled; only change them on purpose.
   - If the decision should become a general rule, write it in `codebook_change` and update `codebook.yaml` after the meeting.
   - Rows with `recall_check = yes` are filter-rejected passages; settle them the same way.
3. **Check progress any time:** `python scripts/adjudicate.py status` lists rows still missing a decision.
4. **After the meeting:** `python scripts/adjudicate.py apply` writes `gold.csv`. It refuses until every row is decided. Commit both `adjudication.xlsx` and `gold.csv`.

`gold.csv` columns: the usual label fields, plus:
- `annotator` / `resolution`: `consensus` / `unanimous` (all three agreed); `majority` / `majority_vote` (every disputed field had a 2–1 majority and the decision followed it); `group` / `discussed` (a three-way split, or the group overruled the majority). This is worked out from the votes, not from the rationale text.
- `went_with_majority`: whether the decision matched the 2–1 vote.
- `recall_check`: `yes` for filter-rejected passages.

**Round 1 result:** 60 gold labels: 29 unanimous, 26 majority vote, 5 discussed. No majority was overruled.

`make` won't overwrite a sheet that already has decisions typed in (use `--force` only to start over).
