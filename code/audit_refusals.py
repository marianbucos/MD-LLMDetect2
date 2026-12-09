#!/usr/bin/env python3
"""Refusal-focused view of the corpus audit.

A refusal is a text in which the model declines the generation task instead of
performing it: either an explicit statement that it will not write the text (a
"hard" pattern, counted regardless of length), or a request for source material
or an admission of missing knowledge (a "soft" pattern) in a text that came out
far under its target length. Soft patterns alone are not conclusive, because a
first-person generated text can legitimately contain them at full length.

The patterns are NOT defined here. They are imported from `audit_full.py`, which
runs the whole check set, so the counts in this report and the `refusal` and
`placeholder` columns of `reports/audit_full_flags.parquet` cannot drift apart.
Two copies of a pattern are two things to keep in step, and they do not stay in
step.

Reads data/<origin>/<family>.parquet, writes the scan and a summary.
Modifies no input file.
"""
import argparse, glob, os, sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit_full import HEAD, PLACEHOLDER, REFUSAL_HARD, REFUSAL_SOFT


def classify(text, words, target):
    """-> (is_refusal, [which patterns fired], n_placeholder_slots)"""
    head = (text or "")[:HEAD]
    hard, soft = bool(REFUSAL_HARD.search(head)), bool(REFUSAL_SOFT.search(head))
    short = (words < 0.5 * (target or float("inf"))) or words < 120
    hits = (["hard"] if hard else []) + (["soft"] if soft else [])
    return hard or (soft and short), hits, len(PLACEHOLDER.findall(text or ""))


def scan(data_dir):
    frames = []
    cols = ["pair_id", "generator_model", "source_dataset", "text", "word_count", "target_word_count"]
    for f in sorted(glob.glob(os.path.join(data_dir, "*", "*.parquet"))):
        if os.path.basename(os.path.dirname(f)) == "human":
            continue
        d = pd.read_parquet(f, columns=cols)
        res = [classify(t, w, g) for t, w, g in zip(d.text, d.word_count, d.target_word_count)]
        d["refusal"] = [x[0] for x in res]
        d["hits"] = [",".join(x[1]) for x in res]
        d["placeholders"] = [x[2] for x in res]
        frames.append(d[d.refusal | (d.placeholders > 0)])
    return pd.concat(frames, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="reports")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    flagged = scan(a.data)
    flagged.to_parquet(os.path.join(a.out, "refusal_scan_corpus.parquet"), index=False)
    summary = (flagged.groupby(["generator_model", "source_dataset"])
               .agg(flagged=("refusal", "size"), refusals=("refusal", "sum"),
                    placeholders=("placeholders", lambda s: int((s > 0).sum())))
               .reset_index())
    summary.to_csv(os.path.join(a.out, "refusal_summary.csv"), index=False)
    print(f"{len(flagged)} flagged, {int(flagged.refusal.sum())} refusals, "
          f"{int((flagged.placeholders > 0).sum())} with placeholder slots")


if __name__ == "__main__":
    main()
