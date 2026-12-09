"""Find and triage reasoning contamination in MD-LLMDetect generator records.

A reasoning model writes its deliberation before the answer. The corpus
pipeline was meant to drop the deliberation and keep only the answer; in some
records it did not, so `text` holds the model talking to itself about how it
would write the piece, not the piece.

Two shapes occur:

  closing tag only   The model emitted `</think>` but never `<think>`, because
                     the chat template supplies the opening tag inside the
                     prompt. A filter matching `<think>...</think>` finds
                     nothing to cut. The answer is everything after the last
                     closing tag, so these repair deterministically.

  no tag at all      The deliberation came out as ordinary prose ("Sure, here's
                     the thought process: ..."). There is no common boundary:
                     some records separate the answer with `---`, some with a
                     Markdown heading, and at least one appears to be
                     deliberation end to end with no answer. These are flagged
                     for review, not repaired.

The script writes an audit table and, for the repairable records, the repaired
text with recomputed `word_count` and `text_sha256`. It changes no input file.

Usage:
    python audit_contamination.py --data data --out reports
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import os
import re

import pandas as pd

# A record flagged ONLY by `meta_about_user` is not evidence: the phrase "the
# user wants" occurs in ordinary prose. Measured on this corpus, that pattern
# alone produced one false positive (a news article about a recommendation
# algorithm) and never fired alone on a genuinely contaminated record.
PATTERNS = {
    "think_tag": r"<\s*/?\s*think(?:ing)?\s*>",
    "reasoning_tag": r"<\s*/?\s*reasoning\s*>",
    "reasoning_preamble": (r"^\s*(?:Sure|Certainly|Of course|Okay|Alright|Here'?s|Let me)\b"
                           r"[\s\S]{0,200}?(?:thought process|Step 1:|Understanding the Task)"),
    "meta_about_user": r"\b(?:The user (?:wants|asks|is asking)|I need to (?:write|produce))\b",
}
WEAK = {"meta_about_user"}
CLOSING = re.compile(r"</\s*think(?:ing)?\s*>", re.I)
OPENING = re.compile(r"<\s*think(?:ing)?\s*>", re.I)


def flags_for(text: str) -> list[str]:
    return [n for n, p in PATTERNS.items() if re.search(p, text, re.I | re.M)]


def triage(text: str, flags: list[str]) -> tuple[str, str | None]:
    """Return (verdict, repaired text or None)."""
    if not set(flags) - WEAK:
        return "false_positive", None

    closings = list(CLOSING.finditer(text))
    if closings:
        answer = text[closings[-1].end():].strip()
        if len(answer.split()) >= 20:
            return "repairable", answer
        return "review", None        # nothing substantial after the tag
    if OPENING.search(text):
        return "exclude", None       # deliberation opened and never closed
    return "review", None            # untagged deliberation, no safe boundary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True,
                    help="directory of <generator>/<family>.parquet files")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows, repairs = [], []
    for path in sorted(glob.glob(os.path.join(args.data, "*", "*.parquet"))):
        df = pd.read_parquet(path)
        for rec in df.itertuples():
            flags = flags_for(rec.text)
            if not flags:
                continue
            verdict, repaired = triage(rec.text, flags)
            rows.append({
                "id": rec.id,
                "pair_id": rec.pair_id,
                "generator_model": rec.generator_model,
                "source_dataset": rec.source_dataset,
                "flags": ",".join(flags),
                "verdict": verdict,
                "words": rec.word_count,
                "target_words": rec.target_word_count,
                "words_after_repair": len(repaired.split()) if repaired else None,
                "file": os.path.relpath(path, args.data),
            })
            if repaired is not None:
                repairs.append({
                    "id": rec.id,
                    "text": repaired,
                    "word_count": len(repaired.split()),
                    "text_sha256": hashlib.sha256(repaired.encode()).hexdigest(),
                })

    audit = pd.DataFrame(rows)
    audit.to_csv(os.path.join(args.out, "contamination_audit.csv"), index=False)
    if repairs:
        pd.DataFrame(repairs).to_parquet(
            os.path.join(args.out, "contamination_repairs.parquet"),
            compression="zstd", index=False)

    print(f"{len(audit)} flagged records")
    print(audit.verdict.value_counts().to_string())
    print()
    print(audit[audit.verdict != "false_positive"]
          .groupby(["generator_model", "source_dataset"]).size().to_string())
    print(f"\nwritten: {args.out}/contamination_audit.csv"
          + (f", {args.out}/contamination_repairs.parquet" if repairs else ""))


if __name__ == "__main__":
    main()
