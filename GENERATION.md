# How the three new generators were produced

Run date 2026-12-08 for the two hosted models, 2026-12-09 for the local one.
Measured cost of the hosted pass: **$102.61** for 37,728 texts.

## What was sent

The prompts already in the corpus, unchanged and unaugmented. Each request is one
user message; no system prompt was added. Prompts are short — mean 92 tokens,
median 89, 99th percentile 171 — and identical across generators, which is what
makes a comparison between two generators a comparison of model behaviour.

Provider defaults for sampling. No `temperature`, `top_p` or `top_k` was sent to
any of the three models. The reasoning for this is in `README.md`; the short form
is that the same numeric value means different things in different model families,
so forcing equality across APIs would manufacture a false comparability. An
earlier version of the local pipeline did force the Anthropic defaults onto the
local model; that was wrong and was removed.

## Token ceilings

`max_tokens` is a ceiling, not a reservation: a generous value costs nothing,
a tight one costs the whole request. Both runs learned this the expensive way.

**Hosted models.** The first full pass used
`max_tokens = 6 × target_words + 4000`, median 5,200. That ceiling sat inside the
output distribution of one family: PoemsDataset billed a median of 665 tokens but
a 99th percentile of 6,663 and a maximum of 21,970. The result was 56 truncated
and 36 empty replies, every one of them in PoemsDataset. The floor was raised to
24,000 tokens, all 57 affected records were deleted and regenerated, and the
final ceiling is `min(64000, max(24000, 6 × target_words + 4000))`.

**Local model.** The first full pass ran with reasoning enabled at server
defaults. After 12.6 hours it had produced 2,903 of 18,864 texts with a median of
**6,420 completion tokens** for roughly 600-word targets: 35.8% truncated and
33.7% empty. An earlier probe had suggested reasoning would cost about 1,300
tokens, but that figure was an artefact of the 1,500-token cap used in the probe —
reasoning expands to fill whatever budget it is given. The run was abandoned and
restarted with `chat_template_kwargs: {enable_thinking: false}`, decoupled from the
token budget. The second pass produced all 18,864 texts with a mean of 542 tokens,
a twelvefold reduction, 0 empty and 2 truncated, at 408.7 tokens/s over 6.95 hours
on one H200 with 32 slots of 12,288 context each, 56,297 MiB resident.

## Batch behaviour

The hosted pass used the Batch API, which halves the price. A batch unlocks only
when its last request finishes, so one slow request holds the whole batch:
PoemsDataset × Sonnet sat for 73 minutes at zero completed because a handful of
targets exceeded 5,000 words, while clean batches finished in 3–4 minutes. The
pipeline therefore splits targets above 2,000 words into their own batch
(`--long-tail-words`).

Two requests were blocked by a content filter on the first attempt and succeeded
on retry. One Sonnet record in CMV emitted a literal `<thinking>` block as visible
text; it was deleted and regenerated.

## Cost

| model | texts | measured |
|---|---|---|
| `claude-haiku-5-5` | 18,864 | $5.39 |
| `claude-sonnet-5-5` | 18,864 | ≈$97 |

Two measurements worth carrying forward. Billed input tokens are about
**1.50 × o200k tokens + 28 per request**, not the 1.30 with no overhead that the
pre-run model assumed. And the cheaper model produced *more* billed output per
request than the expensive one (1,090 vs 1,026 tokens), so output volume is not a
function of price tier.

Per-family and per-model figures are in `reports/measured_cost_by_family.csv` and
`reports/measured_cost_by_model.csv`; `reports/test_run_ledger.csv` holds the
batch ids of the pilot.

## Pipeline

`code/generate_claude.py` — Batch API client. Resumes at document level from the
part files it writes, so an interrupted run never regenerates what it already has.
A spend ceiling is enforced against a ledger before each batch. Record ids are
minted as `sha256(pair_id | model | text)`; batch `custom_id`s are sequential
because `pair_id` is 69 characters and the API caps that field at 64, with the
mapping stored alongside.

`code/run_local.py` — `llama-server` client, standard library only. Counts
truncations and empty replies as it goes and warns above 2%.

Both scripts run the same audit over their output before writing: refusal
patterns, reasoning markers, meta-commentary, unfilled placeholders.

## What is not recorded

The seven upstream generators. No parameters were published for them and none
could be recovered from the release, so no claim about their settings appears
anywhere in this repository.
