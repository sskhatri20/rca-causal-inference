#!/usr/bin/env python3
"""
Exports train/val/test splits that were already created in curate_continuous.py.

We do NOT slice by time anymore.
Instead, we:
  1. load the continuous parquet
  2. re-run the SAME stratified split (same ratios, same random seeds)
     so we get the same rows in train/val/test
  3. save each split as parquet + npz (X, y)
"""

import yaml
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedShuffleSplit


def _export(df, out_dir: Path, stem: str):
    protect = {"label", "ts_unix"}
    y = df["label"].to_numpy()
    cols_for_X = [c for c in df.columns if c not in protect and c != "label_text"]
    X = df[cols_for_X].to_numpy()
    np.savez_compressed(out_dir / f"{stem}.npz", X=X, y=y, columns=np.array(cols_for_X, dtype=object))
    df.to_parquet(out_dir / f"{stem}.parquet", index=False)


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    out_dir = Path(cfg["out_dir"])
    cont_path = out_dir / cfg["outputs"]["continuous_parquet"]

    df = pd.read_parquet(cont_path)

    # same ratios we used in curate_continuous.py
    ratios = cfg.get("split_ratios", {"train": 0.7, "val": 0.15, "test": 0.15})
    y = df["label"].to_numpy()

    # 1) train vs temp
    sss1 = StratifiedShuffleSplit(
        n_splits=1,
        test_size=ratios["val"] + ratios["test"],
        random_state=42,
    )
    train_idx, temp_idx = next(sss1.split(df, y))
    df_train = df.iloc[train_idx].copy()
    df_temp = df.iloc[temp_idx].copy()

    # 2) val vs test
    test_frac_of_temp = ratios["test"] / (ratios["val"] + ratios["test"])
    sss2 = StratifiedShuffleSplit(
        n_splits=1,
        test_size=test_frac_of_temp,
        random_state=43,
    )
    val_rel_idx, test_rel_idx = next(sss2.split(df_temp, df_temp["label"].to_numpy()))
    df_val = df_temp.iloc[val_rel_idx].copy()
    df_test = df_temp.iloc[test_rel_idx].copy()

    # export
    _export(df_train, out_dir, "continuous_train")
    _export(df_val, out_dir, "continuous_val")
    _export(df_test, out_dir, "continuous_test")

    print("Exported stratified splits to", out_dir)


if __name__ == "__main__":
    main()
