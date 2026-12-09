# ISSUES — defects measured in this corpus

Every number here was computed from `data/` by a script in `code/` and is
reproducible. Where a defect is a property of the source material rather than of a
generator, the human column is given alongside as the control: a check that fires
as often on human text is measuring the documents, not the models.

Nothing in this file is a reason not to use the corpus. It is a list of what a
model trained on it will learn besides what you intend.

## The three that can decide a detector on their own

### 1. Markdown where the brief forbids it

Every brief ends: *"Use plain text only. Do not use Markdown formatting, including
headings, emphasis markers, code fences, tables, blockquotes, or bulleted or
numbered lists."* Rate of texts containing any of those, per origin:

| origin | any Markdown |
|---|---|
| `ministral-3:14b` | **62.1%** |
| `deepseek-r1:14b` | 36.5% |
| `qwen3:14b` | 21.1% |
| `gemma4:12b` | 13.0% |
| **human (control)** | **7.3%** |
| `llama3.1:8b` | 6.6% |
| `claude-haiku-5-5` | 4.1% |
| `Qwen3.8-27B-Q8_0` | 0.5% |
| `claude-sonnet-5-5` | 0.2% |
| `gemini-3.7-flash`, `gpt-5.6-luna` | 0.0% |

The corpus-wide figure understates the problem, which is concentrated by family:

| family | human | ministral | deepseek | qwen3 | gemma4 | llama3.1 |
|---|---|---|---|---|---|---|
| CNN_Dailymail | 0.6% | 57.3% | **89.4%** | 75.4% | **87.0%** | **75.0%** |
| SQuAD | 0.0% | **99.9%** | 5.3% | 16.5% | 8.2% | 0.1% |
| NarrativeQA | 0.1% | **99.5%** | 42.3% | 62.7% | 52.2% | 1.5% |
| CMUBookSummary | 1.1% | 88.5% | 45.9% | 40.0% | 0.1% | 0.1% |

In CNN_Dailymail five of the seven original generators open with a `**bold
headline**` three times out of four, against 0.6% of the human articles. A
classifier that looks for two asterisks separates human from machine in that
family almost perfectly, having learned nothing about writing.

The human control of 7.3% is almost entirely CMV: 66.5% of those Reddit documents
contain Markdown, where it is native. Elsewhere human text is under 3%.

Flag: `markdown`. Measurement: `reports/markdown_compliance.csv`.

### 2. Non-Latin characters inside English text

`deepseek-r1:14b` inserts Chinese characters mid-sentence in **8.1%** of its texts
— *"His approach was 赏赐 for both players and supporters"*. Human control: 0.4%.
`qwen3:14b` 0.7%, everything else under 0.4%.

Greek letters in physics abstracts (`γp → f₁(1285)p`) are not counted; the check
covers CJK, Cyrillic, Arabic and Hangul only.

Flag: `non_latin_script`.

### 3. Unfilled template slots

Letters generated with the slot left in: *"Dear Principal [Last Name],"*.

| origin | records | |
|---|---|---|
| `ministral-3:14b` | 840 | 4.45% |
| `deepseek-r1:14b` | 778 | 4.12% |
| `qwen3:14b` | 692 | 3.67% |
| `llama3.1:8b` | 627 | 3.32% |
| `gemma4:12b` | 387 | 2.05% |
| `claude-haiku-5-5` | 122 | 0.65% |
| **human (control)** | **32** | **0.17%** |

The human hits are MLA page headers in student essays, which are arguably the same
artefact.

Flag: `unfilled_placeholder`.

## Task refusals — 1,043 records (0.55%)

Texts in which the model declines the task instead of performing it. Concentrated,
not diffuse:

| generator | refusals | where |
|---|---|---|
| `claude-haiku-5-5` | 776 | CMUBookSummary 693 (**44.1% of the family**), Yelp 68 |
| `claude-sonnet-5-5` | 164 | all CMUBookSummary (10.4%) |
| `Qwen3.8-27B-Q8_0` | 90 | Yelp 84 (5.3%) |
| the other seven | 1–3 each | |

Two different causes. Many CMU book titles are obscure or ambiguous, and some
models decline to invent a plot for a book they do not know while others invent one
without hesitation. In Yelp the refusal is about writing a fabricated review.

Resubmitting the same briefs unchanged, at identical settings, separates the two:

| model | refusals retried | complied on the second pass |
|---|---|---|
| `Qwen3.8-27B-Q8_0` | 90 | **72.2%** |
| `claude-sonnet-5-5` | 91 | 13.2% |
| `claude-haiku-5-5` | 309 | 10.7% |

Split by cause across the Claude models: knowledge-grounded refusals comply 7.2%
of the time on a second pass (95% CI 4.7–10.5), policy-grounded ones 31.3%
(20.6–43.8). A Claude refusal is close to a decision about the brief; a Qwen
refusal is mostly a sampling accident, so its 90 flagged records would have been
roughly 25 on a different run.

Flag: `task_refusal`. Second passes: `reports/refusal_retry.parquet`,
`reports/refusal_retry_qwen.parquet`.

## Leakage between the brief, the human text and the generated text

**Prompt into generated text.** 5,772 generated texts share at least one eight-word
sequence with their paired human document. **77.6% of that overlap is explained by
the brief itself**, which in some families carries part of the human text.

The worst case is Newsroom, inherited from the original release: the
`Summary context` field is a verbatim prefix of the human article in **18.2%** of
briefs (median 26 words, up to 80), and **4.5%** of Newsroom generated texts
reproduce five or more of its opening words — up to 14.2% of the generated text,
across all seven original generators (2.2–6.3%). This is label noise, not a
shortcut: the fragment appears in both classes.

Lower elsewhere: KaggleCompetition 2.6%, CMUBookSummary 1.6%, CMV and NarrativeQA
1.2%; zero in BBC, SQuAD, Yelp, PoemsDataset.

**Training data into generated text.** 7 texts are more than half verbatim human
text that the brief did not contain, and 18 are more than 30% — all
`claude-sonnet-5-5` in GPABenchmark_written. The brief gives only a paper title and
the model reproduces the published abstract. In those records the same sentence
carries both labels.

Measurements: `reports/human_echo_decomposition.parquet`,
`reports/memorisation_scan.parquet`.

## Reasoning in the final text — 38 records

37 from `deepseek-r1:14b` (CMV 33, GPABenchmark_written 3, IMDb 1) and 1 from
`qwen3:14b`. Only 8 carry a closing `</think>` without an opening tag, because that
model's chat template pre-fills the opening tag — a `<think>...</think>` filter
matches nothing. Those 8 were repaired (see `CHANGES.md`). **29 remain**, carrying
deliberation as prose with no tag, and one opened a tag and never closed it.

The harm is distributional rather than a detector shortcut: three such records cut
the length standard deviation of the GPABenchmark x `deepseek-r1:14b` cell from
577.8 to 42.6.

Triage per record: `reports/contamination_audit.csv`.

## Smaller and source-side

- **Degenerate repetition** — 803 records, highest `qwen3:14b` 1.5%, human control
  1.2%. Barely above the source material.
- **Encoding damage in the human documents** — 224 human texts contain HTML
  entities or mis-decoded bytes (`&mdash;`, `â`), against 0–1 per generator. A
  defect of the corpus, and a detector shortcut pointing the other way.
- **No terminal punctuation** — 15.2% of human documents, 3.1% of generated text
  on median. Measures how the source documents were cut, not the models.
- **`provider` spelling** — three spellings of the same Gemini service
  (18,776 / 86 / 2 records), inherited.

## Not a defect of the data, but it limits what can be concluded

The original release records **no generation parameters at all** for its seven
generators: no temperature, top-p/top-k, seed, server version or model snapshot id,
in any file or in the git history. Texts from those generators are therefore not
reproducible, and a comparison that treats all ten generators as equally documented
is unsound. The three generators added here carry their full request in `settings`.

## How much of this list is complete

Unknown, and that is the honest answer. The checks are patterns someone wrote;
they find what they describe. To put a number on what they miss, 1,650 records
were judged blind by a model from outside the pattern set, against a calibration
set of 150 records whose correct answer was known in advance.

- `gpt-oss-120b` passed calibration: 97% recall on known refusals, 97% on known
  foreign script, 95% of clean texts called clean, false positives under 3%.
  Weaker on placeholders (50%), so its placeholder count is a lower bound.
- `phi-4` failed it: 3% recall on both placeholders and foreign script, and it
  called 42% of clean texts "visible reasoning". It is used only for refusals,
  where it scored 93%.

Measured against that judgement, the checks shipped here stand as follows.

| category | recall | precision | reading |
|---|---|---|---|
| refusal | 1.00 | 0.80 | sound |
| placeholder | 0.90 | 1.00 | sound |
| foreign script | 0.76 | 1.00 | the four "misses" are Greek letters in physics abstracts, a false alarm on the judge's side |
| meta-commentary | 0.67 | 0.32 | the checks over-fire; treat the count as an upper bound |
| repetition | 0.35 | 0.62 | weak; the judge finds loops the compression test does not |
| visible reasoning, incomplete | — | — | too few cases to estimate, and the judge's positives did not survive inspection |

So the figures in this file are not equally trustworthy. Refusals, placeholders
and foreign script can be read as counts. Meta-commentary is an upper bound.
Repetition is a lower bound, and the only category where a reader should assume
the real number is materially larger.

A second model was asked an open question instead of the checklist — "is anything
wrong with this text as a response to the brief?" — purely to name defect classes
the list did not contain. It named the Markdown violation, which was then measured
deterministically over the whole corpus and became the largest finding in this
file. Its own rates are in no table here: it flagged 23 of 30 human control texts,
so its rate means nothing on its own.

The same procedure would probably surface more classes. `reports/judge_results.parquet`,
`reports/judge_calibration_scores.csv` and `reports/judge_vs_patterns.csv` hold it.
