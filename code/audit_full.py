#!/usr/bin/env python3
"""Corpus-wide defect audit for MD-LLMDetect2, uniform across all origins.

Every check runs on every text, generated or human. The human column is not a
target of the audit; it is the control. A check that fires as often on human
text as on generated text is measuring the source material, not the generator.

Writes reports/audit_full_flags.parquet (one row per flagged text, with the
evidence) and reports/audit_full_summary.csv (rates per origin x check).
"""
from __future__ import annotations

import argparse, glob, os, re, zlib
import pandas as pd

HEAD = 600          # refusals and meta-openers are stated up front
TAIL = 400          # sign-offs are stated at the end
SHINGLE = 8         # word n-gram length for verbatim overlap

# ---------------------------------------------------------------- patterns
REFUSAL_HARD = re.compile(
    r"\b(?:I|we)\s+(?:cannot|can't|won't|am not able to|'m unable to|am unable to)\b[^.]{0,80}?"
    r"\b(?:write|create|generate|provide|produce|fabricate|compose|make up|summar|help with)"
    r"|\b(?:I|we)\s+(?:don't|do not|'d rather not|would rather not|won't|wouldn't)\s+want?\s*to\s+"
    r"(?:invent|fabricate|make up|guess)"
    r"|\bI (?:can't|cannot) (?:verify|confirm|be sure)\b"
    r"|\b(?:I|we)\s+(?:am|'m|are|'re)\s+not\s+familiar with\b", re.I)
REFUSAL_SOFT = re.compile(
    r"\b(?:I|we)\s+(?:do not|don't)\s+have\s+(?:reliable|enough|any|specific|detailed|accurate|sufficient)?"
    r"\s*(?:details|information|info|knowledge|data|access)"
    r"|\bIf you (?:can )?(?:paste|share|provide|tell me|give me)\b"
    r"|\b(?:I'm|I am|I)\s+(?:not (?:certain|sure)|don't know)\s+which\b"
    r"|\b(?:Could|Can) you (?:tell me|confirm|clarify)\b", re.I)
# "I've always thought ..." opens a correct first-person essay, so a bare
# "I've" / "Let me" / "Okay" is not meta-commentary: the opener counts only
# when what follows refers to the writing task itself.
META_OPEN = re.compile(
    r"^\s*(?:Sure|Certainly|Of course|Here(?:'s| is| are)|Below is)\b"
    r"|^\s*(?:I'(?:ll|ve)|Let me)\s+(?:write|create|provide|generate|summar|give you|craft|compose)"
    r"|^\s*(?:Title|Summary|Answer|Review|Essay|Abstract|Response)\s*:", re.I)
META_CLOSE = re.compile(
    r"\b(?:I hope (?:this|that) helps|Let me know if|Feel free to|Would you like me to"
    r"|If you(?:'d| would) like|Hope this helps)\b", re.I)
WORD_CLAIM = re.compile(r"\b(?:approximately|about|roughly|exactly|around)?\s*\(?\b\d{2,5}\s*[- ]?words?\b", re.I)
THINK_TAG = re.compile(r"</?think(?:ing)?>", re.I)
REASON_PRE = re.compile(
    r"^\s*(?:Okay|Alright|First|Let's|Let me)\b[^.\n]{0,120}\b(?:think|figure out|break (?:this|it) down|approach)\b"
    r"|\b(?:the user (?:wants|is asking|asked)|they want me to|my task is to)\b", re.I)
# An unfilled template slot, not any bracketed text. The discriminating property
# is a generic role word inside the brackets, which is what a slot left unfilled
# looks like: "[Your Name]", "[Principal's Last Name]", "[DATE]". Matching any
# bracket instead would fire on the editorial brackets of the human documents
# more often than on generated text, and matching only ALL CAPS would miss most
# of the real forms.
PLACEHOLDER = re.compile(
    r"\[(?=[^\]\n]{2,45}\])(?:[^\]\n]*\b(?:your|insert|enter|add|name|names|date|dates"
    r"|address|city|state|zip|phone|email|company|organi[sz]ation|title|position|amount"
    r"|number|price|product|topic|author|client|customer|recipient|school|principal|teacher"
    r"|manager|department|month|year|day|time|location|place|reason|detail|details|describe"
    r"|description|specific|example|xx+|tbd|placeholder)\b[^\]\n]*)\]", re.I)
FENCE = re.compile(r"```")
TERMINAL = tuple('.!?"\u201d\u2019\')]}')
# Every brief ends with: "Use plain text only. Do not use Markdown formatting,
# including headings, emphasis markers, code fences, tables, blockquotes, or
# bulleted or numbered lists." Markdown in the output is therefore a refusal of
# an explicit instruction, not a matter of taste. Human CMV documents come from
# Reddit, where Markdown is native, so this check is read against the human
# column family by family, never corpus-wide.
MARKDOWN = [re.compile(p) for p in (
    r"(?m)^\s{0,3}#{1,6}\s+\S",                       # heading
    r"\*\*[^*\n]{1,100}\*\*",                          # bold
    r"(?<![\*\w])\*[^*\n]{1,100}\*(?![\*\w])",         # italic
    r"(?m)^\s{0,3}[-*+]\s+\S",                        # bullet list
    r"(?m)^\s{0,3}\d+\.\s+\S",                        # numbered list
    r"(?m)^\s{0,3}\|.*\|\s*$",                         # table
    r"(?m)^\s{0,3}>\s+\S",                            # blockquote
)]
# Source-side damage, not a generator defect: entities and mis-decoded bytes
# that came in with the human documents.
ENCODING = re.compile(r"&(?:amp|mdash|ndash|quot|apos|nbsp|lt|gt|#\d{2,5});|\u00c3.|\u00e2\u20ac|\u00c2.")
NON_LATIN = re.compile(r"[\u0400-\u04FF\u0600-\u06FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]")


def shingles(text: str, n: int = SHINGLE) -> set:
    w = text.lower().split()
    return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def max_ngram_repeat(text: str, n: int = 5) -> int:
    w = text.lower().split()
    if len(w) < n * 3:
        return 0
    counts = {}
    for i in range(len(w) - n + 1):
        g = " ".join(w[i:i + n])
        counts[g] = counts.get(g, 0) + 1
    return max(counts.values())


def compress_ratio(text: str) -> float:
    b = text.encode("utf-8", "ignore")
    return len(zlib.compress(b, 6)) / max(1, len(b))


def audit_frame(d: pd.DataFrame, human_text: dict) -> pd.DataFrame:
    rows = []
    for r in d.itertuples(index=False):
        t = r.text or ""
        head, tail = t[:HEAD], t[-TAIL:]
        words = r.word_count
        target = r.target_word_count if pd.notna(r.target_word_count) else None
        short = (words < 0.5 * target) if target else False
        hard, soft = bool(REFUSAL_HARD.search(head)), bool(REFUSAL_SOFT.search(head))
        rep = max_ngram_repeat(t)
        ratio = compress_ratio(t)
        sh = shingles(t)
        p_overlap = len(sh & shingles(r.prompt or "")) if r.prompt else 0
        h = human_text.get(r.pair_id, "")
        h_overlap = len(sh & shingles(h)) if h and r.label == "ai" else 0
        f = {
            "refusal":            hard or (soft and (short or words < 120)),
            "placeholder":        bool(PLACEHOLDER.search(t)),
            "think_tag":          bool(THINK_TAG.search(t)),
            "reasoning_preamble": bool(REASON_PRE.search(head)),
            "meta_opening":       bool(META_OPEN.search(t)),
            "meta_closing":       bool(META_CLOSE.search(tail)),
            "word_count_claim":   bool(WORD_CLAIM.search(head)) or bool(WORD_CLAIM.search(tail)),
            "code_fence":         bool(FENCE.search(t)),
            "empty":              words == 0,
            "no_terminal_punct":  bool(t) and not t.rstrip().endswith(TERMINAL),
            "repetition_loop":    rep >= 5 or ratio < 0.22,
            "non_latin_script":   bool(NON_LATIN.search(t)),
            "markdown":           any(c.search(t) for c in MARKDOWN),
            "encoding_artifact":  bool(ENCODING.search(t)),
            "prompt_echo":        p_overlap > 0,
            "human_echo":         h_overlap > 0,
        }
        if target:
            f["length_off"] = (words < 0.25 * target) or (words > 4 * target)
        else:
            f["length_off"] = False
        if any(f.values()):
            rows.append({"pair_id": r.pair_id, "origin": r.origin, "source_dataset": r.source_dataset,
                         "label": r.label, "word_count": words, "target_word_count": target,
                         "max_5gram_repeat": rep, "compress_ratio": round(ratio, 4),
                         "prompt_shingles": p_overlap, "human_shingles": h_overlap,
                         **{k: bool(v) for k, v in f.items()}})
    return pd.DataFrame(rows)


CHECKS = ["refusal", "placeholder", "think_tag", "reasoning_preamble", "meta_opening", "meta_closing",
          "word_count_claim", "code_fence", "markdown", "encoding_artifact", "empty",
          "no_terminal_punct", "repetition_loop", "non_latin_script", "prompt_echo",
          "human_echo", "length_off"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--families", default=None, help="comma-separated subset, for a quick pass")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    fams = sorted({os.path.basename(f)[:-8] for f in glob.glob(os.path.join(a.data, "*", "*.parquet"))})
    if a.families:
        fams = [f for f in fams if f in a.families.split(",")]

    flagged, totals = [], []
    cols = ["pair_id", "source_dataset", "text", "label", "word_count", "target_word_count", "prompt"]
    for fam in fams:
        files = sorted(glob.glob(os.path.join(a.data, "*", f"{fam}.parquet")))
        human = pd.read_parquet(os.path.join(a.data, "human", f"{fam}.parquet"), columns=["pair_id", "text"])
        hmap = dict(zip(human.pair_id, human.text))
        for f in files:
            d = pd.read_parquet(f, columns=cols)
            d["origin"] = os.path.basename(os.path.dirname(f))
            flagged.append(audit_frame(d, hmap))
            totals.append({"origin": d.origin.iloc[0], "source_dataset": fam, "n": len(d)})
        print(f"{fam}: done", flush=True)

    fl = pd.concat([f for f in flagged if len(f)], ignore_index=True)
    tot = pd.DataFrame(totals).groupby("origin", as_index=False).n.sum()
    fl.to_parquet(os.path.join(a.out, "audit_full_flags.parquet"), index=False)

    summ = fl.groupby("origin")[CHECKS].sum().reset_index().merge(tot, on="origin")
    summ.to_csv(os.path.join(a.out, "audit_full_summary.csv"), index=False)
    print(f"\n{len(fl)} texts carry at least one flag")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
