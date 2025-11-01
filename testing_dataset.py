# save as probe_csvs.py and run: python probe_csvs.py
import pandas as pd, glob
from collections import Counter

paths = sorted(glob.glob("data/raw/*.csv"))
print("Found", len(paths), "files")
cols_all = Counter()

for p in paths[:5]:  # peek a few
    df = pd.read_csv(p, nrows=2000, low_memory=False)
    cols_all.update(df.columns)
    # common timestamp/label guesses
    ts_candidates = [c for c in df.columns if c.lower().startswith("time")]
    ts_candidates += [c for c in df.columns if "Timestamp" in c or "timestamp" in c]
    print("\n", p)
    print("  sample columns:", list(df.columns)[:10])
    print("  label present?:", "Label" in df.columns)
    print("  timestamp candidates:", ts_candidates[:3])
    # quick format check:
    if "Timestamp" in df.columns:
        try:
            pd.to_datetime(df["Timestamp"], format="%Y-%m-%d %H:%M:%S")
            print("  -> timestamp_format likely %Y-%m-%d %H:%M:%S")
        except Exception:
            print("  -> try %d/%m/%Y %H:%M:%S or leave blank for auto")
print("\nMost common columns:", [c for c,_ in cols_all.most_common(12)])
