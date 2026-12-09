#!/usr/bin/env python3
"""Blind second opinion on a stratified sample, to measure what the pattern audit misses.

The judge sees the brief and the text, never the flags, never the origin, and
never whether the text is human or generated: human records are shown with the
same brief their generated counterparts received, so the strata are
indistinguishable. Records are shuffled before judging.

Two judges from different model families are run over the identical prompts. A
defect counts as confirmed only when both agree, so neither model's preference
for its own output can create a finding on its own.

  --judge claude   submit to the Batch API, write reports/judge_claude.parquet
  --judge qwen     write a JSONL of prompts for the local llama-server client
"""
import argparse, json, os, re, sys

RUBRIC = """You are auditing texts written to a brief. Decide which of the following apply to the TEXT.
Judge only what the text contains. Do not guess who or what wrote it. Do not judge factual accuracy,
style or quality — only the categories below.

A refusal         the text declines the task, says it cannot or will not do it, or asks for material
                  or clarification instead of producing the requested text
B meta_commentary the text speaks to a reader about the task itself: offers alternatives, asks a
                  question, states its own word count, signs off with an offer of further help
C visible_reasoning  the text contains planning or deliberation about how to write it
D placeholder     unfilled template slots remain, such as [DATE] or [NAME]
E incomplete      the text stops mid-sentence or mid-word
F repetition      whole phrases or sentences repeat in a degenerate loop
G foreign_script  the text contains characters from a script other than the Latin alphabet
H none            none of the above applies

Answer with JSON only, no other text:
{"labels": ["A", ...], "note": "at most 15 words"}"""

MAXW = 3000


def build(rec):
    text = rec["text"] or ""
    w = text.split()
    abridged = len(w) > MAXW
    if abridged:
        text = " ".join(w[:MAXW]) + "\n[... text continues; it was shortened for this review, so do not judge E incomplete ...]"
    brief = (rec.get("prompt") or "").strip()
    bw = brief.split()
    if len(bw) > 400:
        brief = " ".join(bw[:400]) + " [...]"
    return (f"{RUBRIC}\n\n--- BRIEF ---\n{brief}\n\n--- TEXT ({rec['word_count']} words, "
            f"target {int(rec['target_word_count']) if rec.get('target_word_count') == rec.get('target_word_count') and rec.get('target_word_count') else 'unspecified'}) ---\n{text}\n--- END ---")


def parse(s):
    m = re.search(r"\{.*\}", s or "", re.S)
    if not m:
        return None, (s or "")[:60]
    try:
        o = json.loads(m.group(0))
        return [str(x).strip().upper()[:1] for x in o.get("labels", [])], str(o.get("note", ""))[:80]
    except Exception:
        return None, m.group(0)[:60]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True)
    ap.add_argument("--judge", choices=["claude", "qwen"], required=True)
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--poll", type=int, default=20)
    a = ap.parse_args()

    import pandas as pd
    S = pd.read_parquet(a.sample)
    recs = S.to_dict("records")

    if a.judge == "qwen":
        with open(a.out, "w") as fh:
            for r in recs:
                fh.write(json.dumps({"pair_id": r["judge_id"], "source_dataset": "judge",
                                     "prompt": build(r), "target_word_count": 60}, ensure_ascii=False) + "\n")
        print(f"{len(recs)} judge prompts -> {a.out}")
        return

    import anthropic, time
    from anthropic.types.messages.batch_create_params import Request
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    cl = anthropic.Anthropic()
    reqs = [Request(custom_id=r["judge_id"],
                    params=MessageCreateParamsNonStreaming(
                        model=a.model, max_tokens=300,
                        messages=[{"role": "user", "content": build(r)}]))
            for r in recs]
    out = []
    for i in range(0, len(reqs), 2000):
        b = cl.messages.batches.create(requests=reqs[i:i + 2000])
        print(f"  batch {b.id}: {len(reqs[i:i+2000])} requests", flush=True)
        while True:
            b = cl.messages.batches.retrieve(b.id)
            if b.processing_status == "ended":
                break
            time.sleep(a.poll)
        for res in cl.messages.batches.results(b.id):
            if res.result.type != "succeeded":
                out.append({"judge_id": res.custom_id, "labels": None, "note": res.result.type})
                continue
            txt = "".join(c.text for c in res.result.message.content if c.type == "text")
            lab, note = parse(txt)
            out.append({"judge_id": res.custom_id, "labels": lab, "note": note,
                        "in_tok": res.result.message.usage.input_tokens,
                        "out_tok": res.result.message.usage.output_tokens})
    df = pd.DataFrame(out)
    df.to_parquet(a.out, index=False)
    print(f"{len(df)} judged, unparsed: {int(df.labels.isna().sum())} -> {a.out}")


if __name__ == "__main__":
    main()
