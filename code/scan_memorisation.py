#!/usr/bin/env python3
"""Measure, for every generated text, how much of it is verbatim human text.

containment = |8-grams(ai) & 8-grams(human)| / |8-grams(ai)|

A generated text with high containment is not a generated counterpart of the
human document; it is the human document, reproduced. Where the prompt itself
carries part of the human text, the overlap is prompt leakage; where it does
not, the model is reciting training data. The two are separated here because
they have different fixes and different consequences for a detector.
"""
import glob, json, os, sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit_full import shingles

D = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "reports"
fams = sorted({os.path.basename(f)[:-8] for f in glob.glob(os.path.join(D, "*", "*.parquet"))})
rows = []
for fam in fams:
    hum = dict(pd.read_parquet(f"{D}/human/{fam}.parquet", columns=["pair_id", "text"]).values)
    hsh = {k: shingles(v) for k, v in hum.items()}
    for f in sorted(glob.glob(f"{D}/*/{fam}.parquet")):
        org = os.path.basename(os.path.dirname(f))
        if org == "human":
            continue
        d = pd.read_parquet(f, columns=["pair_id", "text", "prompt"])
        for pid, txt, pr in d.itertuples(index=False):
            sa = shingles(txt)
            if not sa:
                continue
            sh = hsh.get(pid, set())
            inter = sa & sh
            if not inter:
                continue
            sp = shingles(pr or "")
            rows.append({"source_dataset": fam, "origin": org, "pair_id": pid,
                         "ai_shingles": len(sa),
                         "containment": len(inter) / len(sa),
                         "containment_unexplained": len(inter - sp) / len(sa)})
    print(fam, "done", flush=True)
df = pd.DataFrame(rows)
df.to_parquet(os.path.join(OUT, "memorisation_scan.parquet"), index=False)
print(len(df), "generated texts share at least one 8-gram with their human counterpart")
