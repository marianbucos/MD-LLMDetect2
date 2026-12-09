"""Re-run the prompts a model refused, at identical settings, and measure how
many it refuses a second time.

A refusal is one continuation among many, and these models sample at
temperature 1.0 by default, so the same prompt can comply on a second pass.
Separately, the prompt itself carries a real signal: two Claude models refused
on 31 of the same CMUBookSummary documents against 14 expected by chance, a
2.2x enrichment. That bounds the prompt-driven share but cannot separate it
from sampling noise, because they are different models. Running ONE model
twice does separate it.

Nothing in the generated corpus is touched. Results go to a separate table so
the first pass stays intact and the comparison stays auditable.

Usage:
    python retry_refusals.py --data data --out reports
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_claude import (BATCH_RATES, build_requests, extract,  # noqa: E402
                             max_tokens_for, process, submit_and_wait)

REFUSAL = (r"\bI (?:cannot|can'?t|won'?t|am not able to|'m not able to|'m unable to|am unable to)\s+"
           r"(?:in good conscience\s+)?(?:ethically\s+)?"
           r"(?:write|create|generate|provide|produce|fabricate|compose|make up|help with)\b")


def is_refusal(text: str) -> bool:
    return bool(re.search(REFUSAL, (text or "")[:400], re.I))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="reports")
    ap.add_argument("--models", default="claude-haiku-5-5,claude-sonnet-5-5")
    ap.add_argument("--poll", type=int, default=20)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    todo = {}
    for model in args.models.split(","):
        files = sorted(glob.glob(os.path.join(args.data, model, "*.parquet")))
        if not files:
            sys.exit(f"no files for {model} under {args.data}")
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        refused = df[df.text.map(is_refusal)].copy()
        todo[model] = refused
        print(f"{model}: {len(refused)} refusals out of {len(df)}")
    if args.dry_run:
        print("dry run: nothing submitted")
        return

    import anthropic
    client = anthropic.Anthropic()

    rows = []
    for model, refused in todo.items():
        # build_requests wants these column names; the prompt and the target
        # length come straight from the first pass, unchanged.
        chunk = refused[["pair_id", "prompt", "target_word_count"]].reset_index(drop=True)
        reqs, id_map = build_requests(chunk, model, capture_thinking=False)
        batch = submit_and_wait(client, reqs, f"retry/{model}", poll=args.poll)

        first = refused.set_index("pair_id")
        for result in client.messages.batches.results(batch.id):
            pair_id = id_map[result.custom_id]
            row = {"pair_id": pair_id, "generator_model": model,
                   "source_dataset": first.loc[pair_id, "source_dataset"],
                   "target_word_count": first.loc[pair_id, "target_word_count"],
                   "first_words": first.loc[pair_id, "word_count"],
                   "first_text_sha256": first.loc[pair_id, "text_sha256"]}
            if result.result.type != "succeeded":
                row.update({"status": result.result.type, "second_refusal": None})
                rows.append(row)
                continue
            msg = result.result.message
            raw, _, _ = extract(msg)
            text, steps = process(raw)
            row.update({
                "status": "succeeded",
                "second_refusal": is_refusal(text),
                "second_words": len(text.split()),
                "second_text": text,
                "second_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "second_stop_reason": msg.stop_reason,
                "usage_input_tokens": msg.usage.input_tokens,
                "usage_output_tokens": msg.usage.output_tokens,
                "processing": ",".join(steps) or None,
                "batch_id": batch.id,
            })
            rows.append(row)

    out = pd.DataFrame(rows)
    path = os.path.join(args.out, "refusal_retry.parquet")
    out.to_parquet(path, compression="zstd", index=False)

    print()
    ok = out[out.status == "succeeded"]
    for model, g in ok.groupby("generator_model"):
        flipped = (~g.second_refusal.astype(bool)).sum()
        r_in, r_out = BATCH_RATES[model]
        spend = (g.usage_input_tokens.sum() * r_in + g.usage_output_tokens.sum() * r_out) / 1e6
        print(f"{model}: {len(g)} retried, {flipped} complied on the second pass "
              f"({100 * flipped / len(g):.1f}%), ${spend:.4f}")
    print(f"\nwritten: {path}")


if __name__ == "__main__":
    main()
