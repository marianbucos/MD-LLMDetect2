#!/usr/bin/env python3
"""Regenerate statistics.csv, validation.json, schema.json and SHA256SUMS from data/.

Every number published in this repository is produced by this script from the
Parquet files themselves, and every check it lists is one it actually ran.
"""
import glob, hashlib, json, os, sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def load():
    frames = []
    for f in sorted(glob.glob(os.path.join(DATA, "*", "*.parquet"))):
        d = pd.read_parquet(f)
        d["_origin"] = os.path.basename(os.path.dirname(f))
        d["_file"] = os.path.relpath(f, ROOT)
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def checks(df):
    out, ok = [], True

    def ck(name, cond):
        nonlocal ok
        out.append(name if cond else f"FAILED: {name}")
        ok = ok and bool(cond)

    fams = sorted(df.source_dataset.unique())
    origins = sorted(df._origin.unique())
    cells = df.groupby(["source_dataset", "_origin"]).size()
    ck(f"{len(fams)} source families", len(fams) == 12)
    ck(f"{len(cells)} balanced family/origin cells", cells.nunique() == 1)
    ck("unique record IDs", df.id.is_unique)
    per_pair = df.groupby("pair_id")._origin.nunique()
    ck(f"one human plus {len(origins)-1} distinct generators per pair",
       int(per_pair.min()) == len(origins) and int(per_pair.max()) == len(origins))
    ck("source group consistency", df.groupby("source_group_id").pair_id.nunique().max() == 1)
    s = df.sample(min(4000, len(df)), random_state=0)
    ck("text SHA-256", all(hashlib.sha256(t.encode()).hexdigest() == h for t, h in zip(s.text, s.text_sha256)))
    pm = s[s.prompt.notna()]
    ck("prompt SHA-256", all(hashlib.sha256(p.encode()).hexdigest() == h for p, h in zip(pm.prompt, pm.prompt_sha256)))
    ck("word counts", (s.text.str.split().str.len() == s.word_count).all())
    hum = df[df.label == "human"]
    ck("human null fields", hum.generator_model.isna().all() and hum.prompt.isna().all())
    schemas = {tuple(pd.read_parquet(f).columns) for f in glob.glob(os.path.join(DATA, "*", "*.parquet"))}
    ck("uniform Parquet schema across all files", len(schemas) == 1)
    ck("audit flags present", "audit_flags" in df.columns)
    return out, ok


def main():
    df = load()
    stats = (df.groupby(["source_dataset", "label", "generator_model"], dropna=False)
             .size().reset_index(name="records").sort_values(["source_dataset", "label", "generator_model"]))
    stats.to_csv(os.path.join(ROOT, "statistics.csv"), index=False)

    cols = pd.read_parquet(sorted(glob.glob(os.path.join(DATA, "*", "*.parquet")))[0])
    json.dump({c: str(cols[c].dtype).replace("object", "string") for c in sorted(cols.columns)},
              open(os.path.join(ROOT, "schema.json"), "w"), indent=2, sort_keys=True)

    names, ok = checks(df)
    gens = sorted(df[df.label == "ai"].generator_model.unique())
    flags = df.audit_flags.dropna()
    flag_counts = {}
    for v in flags:
        for f in str(v).split(","):
            flag_counts[f] = flag_counts.get(f, 0) + 1
    val = {
        "schema_version": "3.0",
        "status": "passed" if ok else "failed",
        "total_records": int(len(df)),
        "human_records": int((df.label == "human").sum()),
        "ai_records": int((df.label == "ai").sum()),
        "source_families": sorted(df.source_dataset.unique().tolist()),
        "source_pairs": int(df.pair_id.nunique()),
        "source_groups": int(df.source_group_id.nunique()),
        "generators": gens,
        "audit_flags": dict(sorted(flag_counts.items())),
        "checks": names,
    }
    json.dump(val, open(os.path.join(ROOT, "validation.json"), "w"), indent=2, sort_keys=True)

    lines = []
    for f in sorted(glob.glob(os.path.join(ROOT, "**", "*"), recursive=True)):
        rel = os.path.relpath(f, ROOT)
        if os.path.isdir(f) or rel.startswith((".git", "SHA256SUMS")):
            continue
        lines.append(f"{hashlib.sha256(open(f,'rb').read()).hexdigest()}  {rel}")
    open(os.path.join(ROOT, "SHA256SUMS"), "w").write("\n".join(lines) + "\n")

    print(f"{val['total_records']} records, {len(gens)} generators, status={val['status']}")
    for n in names:
        print("  ", n)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
