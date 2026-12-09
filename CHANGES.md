# CHANGES — what this build corrected, relative to the original release

Baseline: [DataLabUPT/MD-LLMDetect](https://github.com/DataLabUPT/MD-LLMDetect),
150,912 records, 18,864 human documents, 7 generators, 16 columns.

Everything below was verified by reading the written files back, not by trusting
the write. Every count comes from `reports/`, which is reproducible from `data/`.

## 1. Texts changed

Sixty-seven texts differ from what the original release contains or from what
this build first generated. Nothing else in any text was edited.

### Reasoning removed from the final text — 8 records, original generators
Eight generated texts carried the model's deliberation in the body of the answer,
closed by a `</think>` tag that the publishing pipeline never stripped. Only these
eight were repaired, because only they have a deterministic boundary: everything
up to and including the final `</think>` was removed, the text after it kept
byte-for-byte.

| generator | family | words before | words after | target |
|---|---|---|---|---|
| `deepseek-r1:14b` | CMV | 562 | 332 | 400 |
| `deepseek-r1:14b` | CMV | 875 | 603 | 600 |
| `deepseek-r1:14b` | CMV | 665 | 350 | 400 |
| `deepseek-r1:14b` | CMV | 929 | 361 | 400 |
| `deepseek-r1:14b` | GPABenchmark_written | 18,013 | 108 | 100 |
| `deepseek-r1:14b` | GPABenchmark_written | 5,117 | 626 | 200 |
| `deepseek-r1:14b` | GPABenchmark_written | 13,483 | 203 | 200 |
| `qwen3:14b` | PoemsDataset | 16,180 | 141 | 300 |

The 18,013-word record became a 108-word abstract against a 100-word target: the
deliberation was 99.4% of the published text. `id` is unchanged, because in the
original release it is not derived from the text; `text_sha256`, `word_count` and
`audit_flags` were recomputed, and `processing` records the repair.

**Twenty-nine further contaminated records were NOT repaired.** They carry the
deliberation as prose with no tag at all — "Sure, here's the thought process" —
so there is no boundary a rule can find. One more opened `<think>` and never
closed it. They stay in `data/`, flagged, and are listed in
`reports/contamination_audit.csv` with a verdict each.

### Truncated or looping output regenerated — 59 records, new generators
Fifty-seven `claude-haiku-5-5` / `claude-sonnet-5-5` records (56 truncated, 1 that
emitted a literal `<thinking>` block as visible text) and two `Qwen3.8-27B-Q8_0`
records were deleted and generated again. All were defects of the token ceiling or
the slot context used for the first pass, not model decisions. `GENERATION.md`
has the diagnosis.

## 2. Texts added

Three generators, one text for each of the 18,864 source documents:
`claude-haiku-5-5` and `claude-sonnet-5-5` through the Anthropic Batch API, and
`Qwen3.8-27B-Q8_0` on a local H200. The corpus is now 207,504 records: 12 source
families x 1,572 documents x 11 origins, no cell missing or oversized.

The briefs were taken from the corpus unchanged. No prompt was rewritten, which is
why a difference between two generators is a difference in model behaviour.

## 3. Columns added

Ten provenance columns (`text_raw`, `settings`, `thinking_summary`,
`n_thinking_blocks`, `usage_input_tokens`, `usage_output_tokens`, `stop_reason`,
`processing`, `audit_flags`, `batch_id`). They carry the exact request for the
three new generators and are empty for the seven original ones, whose generation
parameters were never published and could not be recovered — not from the README,
`validation.json`, `schema.json`, `sources.csv`, `statistics.csv`, the Parquet
metadata, the JSONL keys, or the git history.

`audit_flags` is new and is populated for every origin. 31,584 of the 188,640
generated texts carry at least one flag:

| flag | records | what it marks |
|---|---|---|
| `markdown` | 27,169 | formatting the brief explicitly forbids |
| `unfilled_placeholder` | 3,509 | a template slot left unfilled, e.g. `[Your Name]` |
| `non_latin_script` | 1,817 | CJK, Cyrillic, Arabic or Hangul inside English text |
| `task_refusal` | 1,043 | the text declines the task instead of performing it |
| `repetition_loop` | 803 | degenerate repetition |
| `reasoning_preamble` | 9 | deliberation written as prose |
| `encoding_artifact` | 3 | HTML entities or mis-decoded bytes |
| `think_tag` | 1 | a reasoning tag still present (the one unrepairable record) |

Flags are not deletions. Every flagged record is still in `data/`, so that the
1,572 x 12 x 11 balance holds; filtering is the consumer's decision and is what
`audit_flags` exists for.

## 4. Layout changed

One folder per origin (`data/human/`, `data/<generator>/`) instead of one file per
family. A new generator is now added as a folder without touching an existing
file. `code/export.py --layout per-family --schema public` reproduces the original
layout and the original 16 columns exactly; verified identical row by row against
the original `data/BBC.parquet` for the eight origins they share.

## 5. What was measured and deliberately left alone

- **1,043 task refusals.** Resubmitting the same briefs at identical settings
  changes little for the hosted models (10.7% and 13.2% comply on a second pass)
  and much for the local one (72.2%). Keeping a second attempt only where the
  first was refused would select on the outcome, so the second passes live in
  `reports/refusal_retry*.parquet` and never in `data/`.
- **Newsroom prompt leakage.** The `Summary context` field is a verbatim prefix of
  the human article in 18.2% of Newsroom briefs, and 4.5% of Newsroom generated
  texts reproduce five or more of its opening words. Inherited from the original
  prompt construction; fixing it would mean regenerating the family against a
  different brief, which would break comparability with the original release.
- **Markdown non-compliance**, up to 62.1% of one generator's texts. Flagged, not
  edited: stripping the formatting would hide a real property of the generator.
- **Verbatim recitation of the human text**, 7 records above 50% containment.
  Flagged in `reports/memorisation_scan.parquet`, left in place.
- **`provider` spelling.** Three spellings of the same Gemini service, inherited.

## 6. Not corrected and still open

The 29 untagged contaminated records await a human reading; no rule can cut them
safely. `ISSUES.md` lists everything measured that has no fix applied.
