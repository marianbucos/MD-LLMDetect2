#!/usr/bin/env python3
"""Export the corpus in the two layouts used by the upstream release.

    python code/export.py --layout per-family --out dist
    python code/export.py --layout jsonl      --out dist

`per-family` writes one Parquet per source family holding every origin, which is
the layout of DataLabUPT/MD-LLMDetect, so code written against that release keeps
working.  `jsonl` writes a single gzipped JSON Lines file of the whole corpus.
Both read `data/<origin>/<family>.parquet`, which stays canonical.
"""
import argparse, glob, gzip, json, os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
PUBLIC = ["id", "pair_id", "source_group_id", "source_dataset", "source_subset", "domain",
          "subdomain", "text", "label", "generator_model", "provider", "prompt",
          "word_count", "target_word_count", "text_sha256", "prompt_sha256"]


def families():
    out = {}
    for f in sorted(glob.glob(os.path.join(DATA, "*", "*.parquet"))):
        out.setdefault(os.path.basename(f)[:-8], []).append(f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", choices=["per-family", "jsonl"], required=True)
    ap.add_argument("--out", default="dist")
    ap.add_argument("--schema", choices=["extended", "public"], default="extended",
                    help="'public' keeps only the 16 columns of the upstream release")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.layout == "per-family":
        for fam, files in families().items():
            d = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
            d = d.sort_values(["pair_id", "label", "generator_model"]).reset_index(drop=True)
            if a.schema == "public":
                d = d[PUBLIC]
            d.to_parquet(os.path.join(a.out, f"{fam}.parquet"), index=False)
            print(f"{fam}: {len(d)} records")
    else:
        path = os.path.join(a.out, "multi-domain-text-dataset.jsonl.gz")
        n = 0
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            for fam, files in families().items():
                d = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
                d = d.sort_values(["pair_id", "label", "generator_model"])
                if a.schema == "public":
                    d = d[PUBLIC]
                for rec in d.to_dict("records"):
                    fh.write(json.dumps({k: (None if pd.isna(v) else v) for k, v in rec.items()},
                                        ensure_ascii=False) + "\n")
                    n += 1
        print(f"{n} records -> {path}")


if __name__ == "__main__":
    main()
