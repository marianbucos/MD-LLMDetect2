# `reports/` — what each table is and what its columns mean

Measurement output. Nothing here is training data: no file in this folder is part of
the corpus, and `data/` never reads from it. Every table is reproducible from
`data/` with the script named beside it.

Two words recur and are defined once here.

**origin** — where a text came from: `human`, or the generator that produced it.
Eleven values, one per folder under `data/`. Used instead of "model" because the
human column is audited by the same rules as the generated ones.

**stratum** — which sampling pool a judged record was drawn from, in
`judge_results.parquet` and `judge_opus_open.parquet`. Two values:

- `calibration` (150 records) — records whose correct answer is known before any
  judge sees them, because they were selected by a property that is objectively
  present: the text contains CJK characters, or an unfilled template slot, or an
  explicit refusal; plus clean controls that no check fired on. Their expected
  answer is in the `expect` column. These records measure the judge.
- `sample` (1,650 records) — a stratified random draw of the corpus itself, 120
  unflagged plus 30 flagged per origin, `expect` empty. These records measure the
  pattern audit.

A judge that fails on the `calibration` stratum is not trusted on the `sample`
stratum. `judge_calibration_scores.csv` is where that is decided, and `phi-4`
failed it for every category except refusals.

## Corpus audit

### `audit_full_flags.parquet` — one row per flagged text (`code/audit_full.py`)
Only texts carrying at least one flag appear; a clean text has no row.

| column | meaning |
|---|---|
| `pair_id`, `origin`, `source_dataset`, `label` | which text this is |
| `word_count`, `target_word_count` | produced length and the length the brief asked for |
| `max_5gram_repeat` | highest number of times any five-word sequence repeats in the text |
| `compress_ratio` | zlib compressed size over raw size; low means repetitive |
| `prompt_shingles` | count of 8-word sequences shared with the brief |
| `human_shingles` | count of 8-word sequences shared with the paired human document |
| `refusal` | the text declines the task instead of performing it |
| `placeholder` | an unfilled template slot remains, e.g. `[Your Name]`, `[Last Name]` |
| `think_tag`, `reasoning_preamble` | reasoning markers or deliberation leaked into the final text |
| `meta_opening`, `meta_closing` | the text addresses a reader about the task at its start or end |
| `word_count_claim` | the text states its own length |
| `code_fence`, `markdown` | formatting the brief explicitly forbids |
| `encoding_artifact` | HTML entities or mis-decoded bytes; a source-side defect, almost only in `human` |
| `empty`, `no_terminal_punct` | nothing produced, or the text does not end on sentence-final punctuation |
| `repetition_loop` | degenerate repetition, from `max_5gram_repeat` or `compress_ratio` |
| `non_latin_script` | characters from CJK, Cyrillic, Arabic or Hangul inside English text |
| `prompt_echo`, `human_echo` | at least one 8-word sequence shared with the brief or with the human document |
| `length_off` | under a quarter or over four times the requested length |

Three of these are read against the `human` row, not in isolation: `meta_closing`
fires far more on human text than on any generator, `markdown` is native to the
Reddit documents in CMV, and `encoding_artifact` is almost exclusively human.
A check that fires as often on human text is measuring the source material.

### `audit_full_summary.csv`
The same flags counted per origin. `n` is 18,864 everywhere, so a count divided by
`n` is the rate.

### `markdown_compliance.csv` — formatting against an explicit instruction
Every brief ends "Use plain text only. Do not use Markdown formatting...". One
column per Markdown construct plus `any_markdown`, counted per origin out of `n`.
`html_entity` and `mojibake` are the source-side defects measured alongside.

### `memorisation_scan.parquet` — generated text that is verbatim human text (`code/scan_memorisation.py`)

| column | meaning |
|---|---|
| `ai_shingles` | number of distinct 8-word sequences in the generated text |
| `containment` | share of them that also occur in the paired human document |
| `containment_unexplained` | the same share after removing sequences the brief itself contained |

`containment_unexplained` is the one that matters: the brief sometimes carries part
of the human document, and that is prompt leakage; what remains is the model
reciting text it was never shown.

### `human_echo_decomposition.parquet`
The same overlap as raw counts rather than shares: `overlap` total,
`explained_by_prompt`, `unexplained`.

## Refusals

### `refusal_scan_corpus.parquet`, `refusal_summary.csv` (`code/audit_refusals.py`)
Every text that matched a refusal pattern, with `hits` naming which patterns fired
(`hard`, `soft`) and `placeholders` counting template slots. The patterns are
imported from `audit_full.py` rather than defined here, so these counts and the
`refusal` and `placeholder` columns of `audit_full_flags.parquet` agree exactly:
1,043 refusals and 3,509 texts with a template slot, by both routes.

### `refusal_retry.parquet` (Claude), `refusal_retry_qwen.parquet` (Qwen)
The refused briefs resubmitted unchanged, at identical settings, to measure whether
a refusal is a property of the brief or an accident of sampling. `first_words` is
the first pass, `second_*` the second; `second_refusal` is the verdict on the second
pass. In the Claude table `kind` splits knowledge-grounded from policy-grounded
refusals and `refusal_final` is the verdict used in the reported figures.

**These texts are not in `data/` and are not meant to go there.** Keeping a second
attempt only where the first was refused would make the corpus a mix of first and
second attempts selected on their outcome.

## Judges

### `judge_results.parquet` — one row per judged record
`stratum` and `expect` as defined above. `gptoss_labels` and `phi4_labels` are
comma-separated letters from the rubric in `code/judge_run.py`: A refusal,
B meta-commentary, C visible reasoning, D placeholder, E incomplete, F repetition,
G foreign script, H none. Each judge saw the brief and the text, never the flags,
never the origin, and never whether the text was human — human records were shown
with the brief their generated counterparts received.

### `judge_calibration_scores.csv`
Per judge and stratum: `recall` on the records where the defect is known to be
present, `answered clean` and `false positive X` on the clean controls.

### `judge_vs_patterns.csv`
Per rubric category: what the judge found, what the patterns found, the overlap,
and recall and precision of the patterns against the judge. `checks` names the
columns of `audit_full_flags.parquet` compared against that category.

### `judge_opus_open.parquet`
A separate open-ended pass on 330 records: no rubric, one question about what is
wrong with the text as a response to the brief. `opus` holds the answer,
`opus_problem` whether it named a problem. **These numbers are in no reported
figure.** The pass exists to name defect classes the pattern list does not contain,
which are then measured deterministically over the whole corpus; it flagged 23 of
30 human control texts, which is why its rate means nothing on its own.

## Generation cost and provenance

| file | content |
|---|---|
| `dataset_profile.csv` | per family: documents, mean brief and output length in tokens and words |
| `cost_estimates.csv`, `cost_by_family.csv` | projections made before the run, kept for comparison |
| `measured_cost_by_model.csv`, `measured_cost_by_family.csv` | what the run actually cost |
| `test_run_ledger.csv` | the pilot batches with their batch ids |
| `qwen27b_probe_results.jsonl` | the local probe that documented the reasoning token-budget trap |
| `contamination_audit.csv`, `contamination_repairs.parquet` | reasoning leaked into final text, triaged; the repairs have not been applied to `data/` |

`contamination_audit.csv` carries a `verdict` per record: `repairable` (8, applied
to `data/` — see `CHANGES.md`), `review` (29, no rule can cut them safely),
`exclude` (1), `false_positive` (1). `contamination_repairs.parquet` holds the
repaired text of the 8, as applied.
