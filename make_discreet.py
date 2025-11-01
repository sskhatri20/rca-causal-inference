import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import KBinsDiscretizer

def main():
    cfg = yaml.safe_load(open("config.yaml"))
    cont_path = Path(cfg["out_dir"]) / cfg["outputs"]["continuous_parquet"]
    out_path  = Path(cfg["out_dir"]) / cfg["outputs"]["discrete_parquet"]
    df = pd.read_parquet(cont_path)

    protect = {"label", "label_text", "ts_unix"}
    features = [c for c in df.columns if c not in protect]

    # Decide which to bin
    min_unique = cfg["discretize"]["min_unique"]
    to_bin = [c for c in features if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique(dropna=True) >= min_unique]
    keep_as_is = [c for c in features if c not in to_bin]

    if cfg["discretize"]["method"] == "quantile":
        # per-feature quantile binning
        for c in to_bin:
            q = pd.qcut(df[c].rank(method="first"), q=cfg["discretize"]["n_bins"], labels=False, duplicates="drop")
            df[c] = q.astype("Int64")
    else:
        # KBins (uniform by width)
        kb = KBinsDiscretizer(n_bins=cfg["discretize"]["n_bins"], encode="ordinal", strategy="uniform")
        X = kb.fit_transform(df[to_bin].fillna(df[to_bin].median()))
        for i, c in enumerate(to_bin):
            df[c] = X[:, i].astype("int")

    # Any non-binned discrete-like columns that are not numeric -> category codes
    for c in keep_as_is:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype("category").cat.codes.astype("Int64")

    df = df[["ts_unix"] + sorted([c for c in df.columns if c not in {"ts_unix"}])]

    df.to_parquet(out_path, index=False)
    print(f"Saved discrete matrix: {out_path}")

if __name__ == "__main__":
    main()
