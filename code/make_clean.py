#!/usr/bin/env python3
"""Build the clean variant of the corpus, deterministically, from `data/`.

Two operations, and the difference between them matters.

NORMALISATION is applied to every text of every origin, human included. It
removes Markdown markers, decodes HTML entities and repairs mis-decoded bytes.
No record is lost. The point is not tidiness: every brief in this corpus ends
with an explicit "use plain text only", so the Markdown in the generated texts
measures how well each model followed an instruction that exists only here. A
text generated in the wild was never given that instruction, so a detector that
keys on `**` is reading the experimental setup, not the writing. Applying the
same transformation to the human column keeps the operation from creating a new
asymmetry of its own — the human documents carry their own markers, 1,371 of
them from Reddit, and their own encoding damage.

EXCLUSION removes whole pairs, never single texts. A pair is one source document
with its human text and one text from each generator; dropping a single
generated text would leave that pair with ten origins instead of eleven and
break the balance the corpus is built on. A pair is excluded when any of its
generated texts does not perform the task at all:

  * `task_refusal`, `think_tag` or `reasoning_preamble` in `audit_flags`
  * a verdict of `review` or `exclude` in reports/contamination_audit.csv —
    deliberation written as prose, with no tag a rule could cut on
  * at least half the text verbatim human text the brief did not contain,
    per reports/memorisation_scan.parquet

Everything else stays. A summary that uses Markdown is still a summary; a
review containing Chinese characters is still a review. Those texts are real
model behaviour and are kept, flagged, with the markers normalised away.

    python code/make_clean.py --data data --reports reports --out clean

Writes clean/<origin>/<family>.parquet with the same columns as `data/`, plus
`normalisation` (the steps applied) and `text_sha256_source` (the hash of the
text this record was derived from, so any row can be traced back).
"""
from __future__ import annotations

import argparse, glob, hashlib, html, os, re
import pandas as pd

# --- normalisation -----------------------------------------------------------
FENCE      = re.compile(r"^\s*```[^\n]*\n?|```", re.M)
HEADING    = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
BOLD       = re.compile(r"\*\*([^*\n]{1,200})\*\*")
BOLD_ALT   = re.compile(r"__([^_\n]{1,200})__")
ITALIC     = re.compile(r"(?<![\*\w])\*([^*\n]{1,200})\*(?![\*\w])")
BULLET     = re.compile(r"(?m)^\s{0,3}[-*+]\s+")
NUMBERED   = re.compile(r"(?m)^\s{0,3}(\d+)\.\s+")
BLOCKQUOTE = re.compile(r"(?m)^\s{0,3}>\s+")
TABLE_SEP  = re.compile(r"(?m)^\s{0,3}\|[\s\-:|]+\|\s*$\n?")
TABLE_ROW  = re.compile(r"(?m)^\s{0,3}\|(.*)\|\s*$")
LINK       = re.compile(r"\[([^\]\n]{1,200})\]\((?:[^)\n]{1,300})\)")
MOJIBAKE   = {"â€™": "\u2019", "â€˜": "\u2018", "â€œ": "\u201c", "â€\x9d": "\u201d",
              "â€”": "\u2014", "â€“": "\u2013", "â€¦": "\u2026", "Â ": " ", "Â": ""}
WS_RUN     = re.compile(r"[ \t]{2,}")
NL_RUN     = re.compile(r"\n{3,}")
TRAILING   = re.compile(r"(?m)[ \t]+$")


def normalise(text: str, max_passes: int = 4) -> tuple[str, list[str]]:
    """-> (normalised text, the steps that actually changed something)

    The pipeline is run to a fixed point. One pass is not idempotent: once
    `**bold**` is unwrapped, the single asterisks left behind pair differently,
    so a text carrying both bold and italic needs a second pass to come out
    clean.
    """
    t, steps = text or "", []
    for _ in range(max_passes):
        t, s = _one_pass(t)
        if not s:
            break
        steps += [x for x in s if x not in steps]
    return t, steps


def _one_pass(text: str) -> tuple[str, list[str]]:
    t = text or ""
    steps = []

    def apply(name, fn):
        nonlocal t
        new = fn(t)
        if new != t:
            t = new
            steps.append(name)

    apply("code_fence",   lambda s: FENCE.sub("", s))
    apply("table",        lambda s: TABLE_ROW.sub(lambda m: " ".join(
                              c.strip() for c in m.group(1).split("|") if c.strip()),
                              TABLE_SEP.sub("", s)))
    apply("heading",      lambda s: HEADING.sub("", s))
    apply("link",         lambda s: LINK.sub(r"\1", s))
    apply("emphasis",     lambda s: ITALIC.sub(r"\1", BOLD_ALT.sub(r"\1", BOLD.sub(r"\1", s))))
    apply("list_marker",  lambda s: NUMBERED.sub("", BULLET.sub("", s)))
    apply("blockquote",   lambda s: BLOCKQUOTE.sub("", s))
    apply("mojibake",     _demojibake)
    apply("html_entity",  lambda s: html.unescape(s) if "&" in s else s)
    apply("whitespace",   lambda s: NL_RUN.sub("\n\n", WS_RUN.sub(" ", TRAILING.sub("", s))).strip())
    return t, steps


def _demojibake(s: str) -> str:
    for bad, good in MOJIBAKE.items():
        s = s.replace(bad, good)
    return s


# --- exclusion ---------------------------------------------------------------
NOT_PERFORMED = ("task_refusal", "think_tag", "reasoning_preamble")


def excluded_pairs(data_dir: str, reports_dir: str) -> tuple[set, dict]:
    pairs, why = set(), {}

    def mark(pid, reason):
        pairs.add(pid)
        why.setdefault(reason, set()).add(pid)

    for f in sorted(glob.glob(os.path.join(data_dir, "*", "*.parquet"))):
        if os.path.basename(os.path.dirname(f)) == "human":
            continue
        d = pd.read_parquet(f, columns=["pair_id", "audit_flags"])
        for pid, fl in zip(d.pair_id, d.audit_flags.fillna("")):
            if any(k in fl for k in NOT_PERFORMED):
                mark(pid, "does not perform the task")

    ca = os.path.join(reports_dir, "contamination_audit.csv")
    if os.path.exists(ca):
        c = pd.read_csv(ca)
        for pid in c[c.verdict.isin(["review", "exclude"])].pair_id:
            mark(pid, "untagged reasoning in the text")

    ms = os.path.join(reports_dir, "memorisation_scan.parquet")
    if os.path.exists(ms):
        m = pd.read_parquet(ms)
        for pid in m[m.containment_unexplained >= 0.5].pair_id:
            mark(pid, "verbatim recitation of the human text")

    return pairs, {k: len(v) for k, v in why.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--out", default="clean")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    drop, why = excluded_pairs(a.data, a.reports)
    files = sorted(glob.glob(os.path.join(a.data, "*", "*.parquet")))
    origins = sorted({os.path.basename(os.path.dirname(f)) for f in files})
    print(f"excluding {len(drop)} pairs:")
    for k, n in sorted(why.items(), key=lambda kv: -kv[1]):
        print(f"  {n:5d}  {k}")
    if a.dry_run:
        return

    kept = changed = 0
    for f in files:
        org, fam = os.path.basename(os.path.dirname(f)), os.path.basename(f)
        d = pd.read_parquet(f)
        d = d[~d.pair_id.isin(drop)].copy()
        res = [normalise(t) for t in d.text]
        d["text_sha256_source"] = d.text_sha256
        d["text"] = [r[0] for r in res]
        d["normalisation"] = [",".join(r[1]) if r[1] else None for r in res]
        d["word_count"] = [len(r[0].split()) for r in res]
        d["text_sha256"] = [hashlib.sha256(r[0].encode()).hexdigest() for r in res]
        changed += sum(1 for r in res if r[1])
        kept += len(d)
        os.makedirs(os.path.join(a.out, org), exist_ok=True)
        d.to_parquet(os.path.join(a.out, org, fam), index=False)

    per_origin = kept // len(origins)
    print(f"\n{kept} texts kept, {len(origins)} origins, {per_origin} each")
    print(f"{changed} texts changed by normalisation ({changed/kept:.1%})")


if __name__ == "__main__":
    main()
