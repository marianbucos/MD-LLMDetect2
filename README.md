# MD-LLMDetect2

An extended build of the multi-domain human-vs-machine text corpus released as
[DataLabUPT/MD-LLMDetect](https://github.com/DataLabUPT/MD-LLMDetect). It adds
three generators, a provenance record for every generated text, and a corpus-wide
audit of defects that the original release did not report.

| | upstream | this build |
|---|---|---|
| records | 150,912 | **207,504** |
| human documents | 18,864 | 18,864 |
| generators | 7 | **10** |
| columns | 16 | **26** |
| per-record generation settings | not recorded | recorded for the three new generators |
| audit flags | none | `task_refusal`, `unfilled_placeholder`, `think_tag`, `reasoning_preamble`, `meta_about_user` |

Every one of the 18,864 source documents has exactly one human text and one text
from each of the ten generators: 12 source families × 1,572 documents × 11
origins, with no cell missing and none oversized.

## Generators

| generator | provider | added here |
|---|---|---|
| `deepseek-r1:14b` | Ollama | |
| `gemini-3.7-flash` | Google Gemini | |
| `gemma4:12b` | Ollama | |
| `gpt-5.6-luna` | OpenAI | |
| `llama3.1:8b` | Ollama | |
| `ministral-3:14b` | Ollama | |
| `qwen3:14b` | Ollama | |
| `claude-haiku-5-5` | Anthropic Batch API | yes |
| `claude-sonnet-5-5` | Anthropic Batch API | yes |
| `Qwen3.8-27B-Q8_0` | llama.cpp b12177, local H200 | yes |

The three new generators ran against the prompts already in the corpus, unchanged.
Prompts are identical across generators (1.001 distinct prompt hashes per
`pair_id`), so a difference between two generators is a difference in model
behaviour, not in instruction.

## Layout

```
data/
  human/<family>.parquet              18,864 human documents
  <generator>/<family>.parquet        18,864 generated texts per generator
code/                                 generation, audit and export scripts
reports/                              audit tables and measured cost
statistics.csv  validation.json  schema.json  sources.csv  SHA256SUMS
```

One folder per origin, twelve Parquet files inside each. A new generator is added
as a new folder; no existing file is touched. Folder names replace `:` with `-`;
the `generator_model` column keeps the original form.

Code written against the upstream layout keeps working after one export:

```bash
python code/export.py --layout per-family --out dist --schema public
python code/export.py --layout jsonl      --out dist
```

## Schema

The 16 columns of the upstream release are unchanged. Ten columns were added:

| column | meaning |
|---|---|
| `text_raw` | the model's reply before whitespace trimming and code-fence unwrapping |
| `settings` | the request as sent: model id, sampling parameters, token ceiling |
| `thinking_summary`, `n_thinking_blocks` | reasoning content, if the model emitted any |
| `usage_input_tokens`, `usage_output_tokens` | tokens billed or counted by the server |
| `stop_reason` | why generation ended |
| `processing` | the post-processing steps applied, in order |
| `audit_flags` | comma-separated defect flags, null when clean |
| `batch_id` | the batch the request belonged to |

For the seven upstream generators these columns are present but empty, and
`settings` reads `unknown (not recorded by the published corpus)`. That is not an
oversight in this build: the upstream release records no generation parameters
anywhere — not in the README, `validation.json`, `schema.json`, `sources.csv`,
`statistics.csv`, the Parquet key-value metadata, the JSONL keys, or the git
history. No temperature, top-p/top-k, seed, server version, or model snapshot id
for the commercial models. Texts from those seven generators are therefore not
reproducible, and comparisons that treat all ten generators as equally documented
are unsound.

## Generation settings

Provider defaults, deliberately. The sampling parameters of two model families are
not comparable as numbers: copying `temperature=1.0` from one API to another
copies a label, not a behaviour, because the value is interpreted against a
different default distribution. Each model therefore ran as its own provider ships
it, and the exact request is stored per record in `settings`.

For the Anthropic models this means no `thinking` and no `output_config` field,
with `max_tokens = min(64000, max(24000, 6 × target_words + 4000))`. For the local
model it means `llama-server` defaults with `enable_thinking: false` and an
11,000-token ceiling. `GENERATION.md` explains why both ceilings are what they are.

## Known defects

**`ISSUES.md` is the full account**, with the human column as the control
throughout, and `CHANGES.md` records what this build corrected relative to the
original release. `audit_flags` in `data/` carries the per-record verdict and
`reports/` the evidence. The headline figures:

| flag | records of 188,640 | the worst case |
|---|---|---|
| `markdown` | 27,169 | `ministral-3:14b` 62.1%; in CNN_Dailymail five of the seven original generators exceed 75% against 0.6% of human text |
| `unfilled_placeholder` | 3,509 | `ministral-3:14b` 4.45%, human control 0.17% |
| `non_latin_script` | 1,817 | `deepseek-r1:14b` 8.1% — Chinese characters mid-sentence in English |
| `task_refusal` | 1,043 | `claude-haiku-5-5` in CMUBookSummary, 44.1% of the family |
| `repetition_loop` | 803 | `qwen3:14b` 1.5%, barely above the human 1.2% |
| `reasoning_preamble`, `think_tag` | 10 | deliberation in the body of the answer; 8 further cases were repaired |

31,584 texts carry at least one flag. **Filter on `audit_flags` before training.**
Every brief forbids Markdown explicitly, so a classifier trained on the unfiltered
corpus learns in part which generator ignores the instruction, not which text a
human wrote. Nothing is deleted: the 1,572 × 12 × 11 balance stays intact and the
filtering decision stays with whoever uses the corpus.

Two defects are inherited from the original release rather than introduced by any
generator. The `Summary context` field of the Newsroom brief is a verbatim prefix
of the human article in 18.2% of cases, and 4.5% of Newsroom generated texts
reproduce five or more of its opening words. And `provider` carries three
spellings for the same Gemini service (18,776 / 86 / 2 records).

How complete this list is, is measured rather than asserted: 1,650 records were
judged blind by a model from outside the pattern set, against 150 records whose
answer was known in advance. Refusals, placeholders and foreign script come out
sound; meta-commentary over-fires and repetition under-fires. `ISSUES.md` closes
with the per-category recall and precision.

## The clean variant

`data/` is the corpus as generated, defects included, because the defects are
one of the things this build measures. A clean variant is produced on demand,
not stored a second time:

```bash
python code/make_clean.py --data data --reports reports --out clean
```

Two operations, and the distinction is the whole design.

**Normalisation**, applied to every text of every origin, the human column
included: Markdown markers removed, HTML entities decoded, mis-decoded bytes
repaired, whitespace normalised. No record is lost. This is not tidiness. Every
brief in this corpus ends with an explicit *"use plain text only"*, so the
Markdown in the generated texts measures how well each model followed an
instruction that exists only here — a text generated in the wild was never given
it. A detector keying on `**` is reading the experimental setup, not the writing.
The same transformation runs over the human column because it carries its own
markers, 1,371 of them from Reddit, and its own encoding damage.

**Exclusion**, applied to whole pairs and never to single texts, because dropping
one generated text would leave its pair with ten origins instead of eleven. A
pair goes when any of its generated texts does not perform the task at all:

| reason | pairs |
|---|---|
| `task_refusal`, `think_tag` or `reasoning_preamble` | 890 |
| untagged reasoning, per `reports/contamination_audit.csv` | 30 |
| at least half verbatim human text the brief did not contain | 7 |
| **total** | **923** |

Everything else stays. A summary that used Markdown is still a summary; a review
containing Chinese characters is still a review. Those are real model behaviour,
kept and flagged, with the markers normalised away.

The result is **17,941 pairs × 11 origins = 197,351 texts**, every family still
balanced across all eleven origins, 13.9% of texts altered by normalisation.
Verified afterwards: Markdown is at **0.00% for all ten generators**, down from
62.1% at the worst. It is not quite zero everywhere — 0.51% of human texts and
36 encoding artefacts survive, a residue in the opposite direction, small enough
to report rather than chase.

The clean variant carries two extra columns: `normalisation`, listing the steps
that changed the text, and `text_sha256_source`, the hash of the record it was
derived from, so any row traces back to `data/`.

The raw corpus stays canonical. Publishing only the clean variant would hide the
defect measurements, which the original release did not report at all.

## Reproducing and verifying

```bash
python code/build_metadata.py      # recomputes statistics.csv, validation.json,
                                   # schema.json, SHA256SUMS and reruns every check
python code/audit_refusals.py --data data --out reports
python code/audit_contamination.py --data data --out reports
sha256sum -c SHA256SUMS
```

`build_metadata.py` publishes only checks it actually ran: family count, cell
balance, unique ids, one human plus ten generators per pair, source-group
consistency, text and prompt SHA-256, word counts, null fields on human rows, and
a uniform Parquet schema across all 132 files.

`code/generate_claude.py` and `code/run_local.py` reproduce the three new
generators; `GENERATION.md` reports what they cost and what went wrong; `CHANGES.md` lists
every text that differs from the original release, and `ISSUES.md` every defect
measured in it.

## Attribution

The human documents, the prompts, the seven original generators and the source
selection are the work of the MD-LLMDetect authors at Politehnica University of
Timișoara. See `sources.csv` for the twelve upstream datasets and their own terms.
This repository adds generators, provenance and audit on top of that release;
cite the original alongside it.
