"""Generate Claude counterparts for the MD-LLMDetect corpus, one family at a time.

Runs Claude Haiku 5.5 and Claude Sonnet 5.5 through the Message Batches API at
the provider's DEFAULT settings: no `thinking` field and no `output_config`,
so each model runs with thinking on and its own default effort. This matches
what the corpus already does for its other generators -- the model runs as it
normally would, and only the final text is kept as `text`.

Both versions of every output are stored:
  `text_raw`  exactly what the API returned, concatenated text blocks, untouched
  `text`      the processed string that belongs in the corpus
`processing` records which steps changed the raw string, and `audit_flags`
records reasoning-contamination checks, so the failure that left 38 DeepSeek
records with their reasoning intact cannot happen silently here.

Budget: each family is priced before it is submitted and the run stops rather
than crossing `--budget`. Spend is tracked from the batch's own reported usage,
not from the estimate.

Usage:
    python generate_claude.py --data <corpus>/data --out generated --dry-run
    python generate_claude.py --data <corpus>/data --out generated \
        --model claude-haiku-5-5 --budget 95
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import sys
import time

import pandas as pd

PROVIDER = "Anthropic"

# USD per million tokens, Batch API (half the standard rate).
# https://platform.claude.com/docs/en/about-claude/pricing  (2026-12-07)
BATCH_RATES = {
    "claude-haiku-5-5": (0.05, 0.25),
    "claude-sonnet-5-5": (1.00, 5.00),
    "claude-opus-5-5": (2.00, 10.00),
}

# Rough pre-submission estimate only; the spend that counts is measured.
# tokens per word under the Claude 4.7+ tokenizer, and thinking tokens as a
# fraction of visible output at each model's default effort.
TOK_PER_WORD = 1.6
EST_THINKING = {"claude-haiku-5-5": 0.5, "claude-sonnet-5-5": 0.8, "claude-opus-5-5": 0.6}

POLL_SECONDS = 30
MAX_WAIT_SECONDS = 26 * 3600  # batches expire at 24h; allow margin

# Reasoning contamination checks, run on every generated text.
AUDIT_PATTERNS = {
    "think_tag": r"<\s*/?\s*think(?:ing)?\s*>",
    "reasoning_tag": r"<\s*/?\s*reasoning\s*>",
    "reasoning_preamble": (r"^\s*(?:Sure|Certainly|Of course|Okay|Alright|Here'?s|Let me)\b"
                           r"[\s\S]{0,200}?(?:thought process|Step 1:|Understanding the Task)"),
    "meta_about_user": r"\b(?:The user (?:wants|asks|is asking)|I need to (?:write|produce))\b",
}


# --------------------------------------------------------------------------
# corpus side


def load_prompts(data_dir: str, family: str) -> pd.DataFrame:
    """One row per human document of `family`: the prompt and its context.

    Sorted by pair_id, so a partial run is always a prefix of the full run and
    a later run can extend it without regenerating anything.
    """
    path = os.path.join(data_dir, f"{family}.parquet")
    df = pd.read_parquet(path)
    ai = df[df.label == "ai"].drop_duplicates("pair_id")
    human = df[df.label == "human"].set_index("pair_id")
    cols = ["source_group_id", "source_dataset", "source_subset", "domain", "subdomain"]
    out = ai[["pair_id", "prompt", "prompt_sha256", "target_word_count"]].copy()
    for c in cols:
        out[c] = out.pair_id.map(human[c])
    return out.sort_values("pair_id").reset_index(drop=True)


def part_paths(out_dir: str, family: str, model: str) -> list[str]:
    return sorted(glob.glob(os.path.join(out_dir, f"{family}__{model}.part*.parquet")))


def done_pairs(out_dir: str, family: str, model: str) -> set[str]:
    """pair_ids already generated for this family and model, across all parts."""
    done: set[str] = set()
    for p in part_paths(out_dir, family, model):
        done |= set(pd.read_parquet(p, columns=["pair_id"]).pair_id)
    return done


def pending(prompts: pd.DataFrame, done: set[str], quota: int | None) -> pd.DataFrame:
    """Rows still to generate, honouring a per-family quota that counts work done."""
    todo = prompts[~prompts.pair_id.isin(done)]
    if quota is not None:
        remaining = max(0, quota - len(done))
        todo = todo.head(remaining)
    return todo


def families(data_dir: str) -> list[str]:
    return sorted(os.path.splitext(os.path.basename(p))[0]
                  for p in glob.glob(os.path.join(data_dir, "*.parquet")))


def max_tokens_for(target_words: float) -> int:
    """Hard cap on thinking AND response text together, so leave real headroom.

    max_tokens is a ceiling, not a reservation: you are billed for the tokens
    actually generated, so a generous floor costs nothing and a tight one costs
    the whole request. Sizing this from the requested word count alone was not
    enough. Measured over 37,726 generations, PoemsDataset produced a median of
    665 billed output tokens but a 99th percentile of 6,663 and a maximum of
    21,970 -- poetry provokes far more thinking than its word target suggests.
    A cap of target*6+4000 put the median at 5,200, inside that tail, and 56
    requests hit it; 36 of them spent the entire budget thinking and returned
    empty text. The floor below clears the observed maximum.
    """
    return int(min(64000, max(24000, target_words * 6 + 4000)))


def estimate_family_usd(prompts: pd.DataFrame, model: str) -> float:
    in_tok = prompts.prompt.str.split().str.len().sum() * TOK_PER_WORD * 1.3
    out_tok = prompts.target_word_count.sum() * TOK_PER_WORD
    out_tok *= 1 + EST_THINKING.get(model, 0.5)
    r_in, r_out = BATCH_RATES[model]
    return (in_tok * r_in + out_tok * r_out) / 1e6


# --------------------------------------------------------------------------
# generation side


def build_requests(prompts: pd.DataFrame, model: str,
                   capture_thinking: bool) -> tuple[list[dict], dict[str, str]]:
    """Batch requests plus the custom_id -> pair_id map.

    custom_id is capped at 64 characters by the API and a pair_id is 69, so
    requests are keyed by position and mapped back when results arrive.
    """
    reqs, id_map = [], {}
    for i, rec in enumerate(prompts.itertuples()):
        cid = f"r{i:06d}"
        id_map[cid] = rec.pair_id
        params = {
            "model": model,
            "max_tokens": max_tokens_for(rec.target_word_count),
            "messages": [{"role": "user", "content": rec.prompt}],
        }
        # Default settings: `thinking` and `output_config` are left unset.
        # `display` only controls whether the reasoning summary comes back;
        # it does not change effort, behaviour, or what is billed.
        if capture_thinking:
            params["thinking"] = {"type": "adaptive", "display": "summarized"}
        reqs.append({"custom_id": cid, "params": params})
    return reqs, id_map


def submit_and_wait(client, requests: list[dict], label: str, poll: int = POLL_SECONDS):
    batch = client.messages.batches.create(requests=requests)
    print(f"  [{label}] batch {batch.id} submitted, {len(requests)} requests", flush=True)
    waited = 0
    while True:
        batch = client.messages.batches.retrieve(batch.id)
        if batch.processing_status == "ended":
            print(f"  [{label}] ended after {waited}s: {batch.request_counts}", flush=True)
            return batch
        if waited >= MAX_WAIT_SECONDS:
            raise TimeoutError(f"batch {batch.id} still running after {waited}s")
        time.sleep(poll)
        waited += poll


def extract(message) -> tuple[str, str | None, int]:
    """Return (raw text, reasoning summary or None, number of thinking blocks)."""
    text, thinking, n_think = [], [], 0
    for block in message.content:
        kind = getattr(block, "type", "")
        if kind == "text":
            text.append(block.text)
        elif kind == "thinking":
            n_think += 1
            summary = getattr(block, "thinking", "") or ""
            if summary:
                thinking.append(summary)
    return "".join(text), ("\n".join(thinking) or None), n_think


def process(raw: str) -> tuple[str, list[str]]:
    """Clean the raw string into the corpus `text`, naming every step applied."""
    steps, text = [], raw
    stripped = text.strip()
    if stripped != text:
        steps.append("strip_whitespace")
        text = stripped
    fence = re.match(r"\A```[a-zA-Z]*\n([\s\S]*?)\n?```\Z", text)
    if fence:
        text = fence.group(1).strip()
        steps.append("unwrap_code_fence")
    return text, steps


def audit(text: str) -> list[str]:
    return [name for name, pat in AUDIT_PATTERNS.items()
            if re.search(pat, text, re.I | re.M)]


def mint_id(pair_id: str, model: str, text: str) -> str:
    digest = hashlib.sha256(f"{pair_id}|{model}|{text}".encode()).hexdigest()
    return f"text_{digest}"


def collect_rows(client, batch, prompts: pd.DataFrame, model: str,
                 id_map: dict[str, str]) -> tuple[list[dict], dict]:
    ctx = prompts.set_index("pair_id")
    rows, failures = [], []
    usage = {"input_tokens": 0, "output_tokens": 0}
    for result in client.messages.batches.results(batch.id):
        pair_id = id_map[result.custom_id]
        if result.result.type != "succeeded":
            failures.append({"pair_id": pair_id, "type": result.result.type,
                             "detail": str(getattr(result.result, "error", ""))[:300]})
            continue
        msg = result.result.message
        usage["input_tokens"] += msg.usage.input_tokens
        usage["output_tokens"] += msg.usage.output_tokens
        raw, thinking, n_think = extract(msg)
        text, steps = process(raw)
        c = ctx.loc[pair_id]
        rows.append({
            "id": mint_id(pair_id, model, text),
            "pair_id": pair_id,
            "source_group_id": c.source_group_id,
            "source_dataset": c.source_dataset,
            "source_subset": c.source_subset,
            "domain": c.domain,
            "subdomain": c.subdomain,
            "text": text,
            "text_raw": raw,
            "label": "ai",
            "generator_model": model,
            "provider": PROVIDER,
            "prompt": c.prompt,
            "word_count": len(text.split()),
            "target_word_count": c.target_word_count,
            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "prompt_sha256": c.prompt_sha256,
            # provenance and quality control
            "settings": "default",
            "thinking_summary": thinking,
            "n_thinking_blocks": n_think,
            "usage_input_tokens": msg.usage.input_tokens,
            "usage_output_tokens": msg.usage.output_tokens,
            "stop_reason": msg.stop_reason,
            "processing": ",".join(steps) or None,
            "audit_flags": ",".join(audit(text)) or None,
            "batch_id": batch.id,
        })
    return rows, {"usage": usage, "failures": failures}


def family_report(rows: list[dict], meta: dict, model: str) -> dict:
    df = pd.DataFrame(rows)
    r_in, r_out = BATCH_RATES[model]
    spend = (meta["usage"]["input_tokens"] * r_in
             + meta["usage"]["output_tokens"] * r_out) / 1e6
    ratio = (df.word_count / df.target_word_count) if len(df) else pd.Series(dtype=float)
    return {
        "records": len(df),
        "failures": len(meta["failures"]),
        "truncated": int((df.stop_reason == "max_tokens").sum()) if len(df) else 0,
        "flagged": int(df.audit_flags.notna().sum()) if len(df) else 0,
        "empty_text": int((df.word_count == 0).sum()) if len(df) else 0,
        "median_length_ratio": round(float(ratio.median()), 3) if len(ratio) else None,
        "input_tokens": meta["usage"]["input_tokens"],
        "output_tokens": meta["usage"]["output_tokens"],
        "spend_usd": round(spend, 4),
    }


# --------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="corpus parquet directory")
    ap.add_argument("--out", default="generated", help="output directory")
    ap.add_argument("--model", action="append", dest="models",
                    help="repeatable; default: haiku 5.5 then sonnet 5.5")
    ap.add_argument("--families", default=None,
                    help="comma-separated subset; default: all, cheapest first")
    ap.add_argument("--budget", type=float, default=95.0,
                    help="stop before a family would push spend past this (USD)")
    ap.add_argument("--sample-per-family", type=int, default=None, metavar="N",
                    help="generate only the first N documents of each family "
                         "(by pair_id). Records are kept and a later full run "
                         "picks up from there, so nothing is generated twice.")
    ap.add_argument("--capture-thinking", action="store_true",
                    help="also store the reasoning summary; does not change billing")
    ap.add_argument("--long-tail-words", type=int, default=2000, metavar="N",
                    help="documents asking for more than N words go in their own "
                         "batch, so a few very long generations do not hold back "
                         "the rest of the family")
    ap.add_argument("--poll", type=int, default=POLL_SECONDS,
                    help="seconds between batch status checks")
    ap.add_argument("--dry-run", action="store_true", help="plan and price, send nothing")
    args = ap.parse_args()

    models = args.models or ["claude-haiku-5-5", "claude-sonnet-5-5"]
    os.makedirs(args.out, exist_ok=True)
    fams = (args.families.split(",") if args.families else families(args.data))

    # cheapest family first, so a budget stop leaves the fewest families undone
    loaded = {f: load_prompts(args.data, f) for f in fams}
    fams.sort(key=lambda f: loaded[f].target_word_count.sum())

    plan = []
    for model in models:
        for family in fams:
            todo = pending(loaded[family], done_pairs(args.out, family, model),
                           args.sample_per_family)
            if len(todo):
                plan.append((model, family, todo, estimate_family_usd(todo, model)))

    if not plan:
        print("nothing pending: every requested record already exists")
        return
    print(f"{len(plan)} runs pending, estimated ${sum(p[3] for p in plan):,.2f} total, "
          f"budget ${args.budget:,.2f}")
    for m, f, todo, usd in plan:
        print(f"  {m:20s} {f:22s} ~${usd:7.2f}  ({len(todo):,} requests)")
    if args.dry_run:
        print("\ndry run: nothing submitted")
        return

    import anthropic
    client = anthropic.Anthropic()

    ledger_path = os.path.join(args.out, "ledger.json")
    ledger = json.load(open(ledger_path)) if os.path.exists(ledger_path) else {}
    spent = sum(e["spend_usd"] for e in ledger.values())
    print(f"\nalready spent in this output directory: ${spent:,.2f}")

    for model, family, todo, est in plan:
        key = f"{model}/{family}"
        if spent + est > args.budget:
            print(f"STOP at {key}: ${spent:,.2f} spent + ${est:,.2f} estimated "
                  f"would pass the ${args.budget:,.2f} budget")
            break

        print(f"\n=== {key}: {len(todo):,} requests ===", flush=True)
        # A batch's results unlock only when EVERY request in it has finished,
        # so a handful of very long generations hold back everything else.
        # Measured: a 1,547-request batch whose longest target was 11,200 words
        # sat at 0 completed for 50+ minutes, while sibling batches with no
        # long tail finished in about 3 minutes each. Splitting the tail off
        # lets the bulk land immediately and costs nothing extra.
        short = todo[todo.target_word_count <= args.long_tail_words]
        long_tail = todo[todo.target_word_count > args.long_tail_words]
        chunks = [(short, "")] if long_tail.empty else [(short, ""), (long_tail, " [long tail]")]
        rows, meta = [], {"usage": {"input_tokens": 0, "output_tokens": 0}, "failures": []}
        batch = None
        for chunk, tag in chunks:
            if chunk.empty:
                continue
            reqs, id_map = build_requests(chunk, model, args.capture_thinking)
            batch = submit_and_wait(client, reqs, key + tag, poll=args.poll)
            part_rows, part_meta = collect_rows(client, batch, chunk, model, id_map)
            rows.extend(part_rows)
            meta["failures"].extend(part_meta["failures"])
            for k2 in ("input_tokens", "output_tokens"):
                meta["usage"][k2] += part_meta["usage"][k2]

        part = len(part_paths(args.out, family, model))
        out_path = os.path.join(args.out, f"{family}__{model}.part{part:03d}.parquet")
        pd.DataFrame(rows).to_parquet(out_path, compression="zstd", index=False)
        if meta["failures"]:
            with open(out_path.replace(".parquet", ".failures.json"), "w") as fh:
                json.dump(meta["failures"], fh, indent=2)

        report = family_report(rows, meta, model)
        report["batch_id"] = batch.id if batch is not None else None
        report["part"] = os.path.basename(out_path)
        prev = ledger.get(key)
        if prev:
            report["records"] += prev["records"]
            report["spend_usd"] = round(report["spend_usd"] + prev["spend_usd"], 4)
            report["parts"] = prev.get("parts", []) + [report.pop("part")]
        else:
            report["parts"] = [report.pop("part")]
        spent += report["spend_usd"] - (prev["spend_usd"] if prev else 0.0)
        ledger[key] = report
        json.dump(ledger, open(ledger_path, "w"), indent=2)

        print(f"  {len(rows):,} new records -> {out_path}")
        print(f"  measured ${report['spend_usd']:.4f} for {key} so far "
              f"(estimated ${est:.2f} for this part); running total ${spent:,.2f}")
        for field in ("failures", "truncated", "flagged", "empty_text"):
            if report[field]:
                print(f"  WARNING {field}: {report[field]}", file=sys.stderr)

    print(f"\ntotal measured spend ${spent:,.2f}; ledger at {ledger_path}")


if __name__ == "__main__":
    main()
