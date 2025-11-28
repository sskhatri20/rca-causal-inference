#!/usr/bin/env python3
import os
import re
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
from dateutil import parser
import yaml
from sklearn.model_selection import StratifiedShuffleSplit

from utils_io import ensure_dirs, save_json


# ------------------------------------------------------------
# helpers
# ------------------------------------------------------------
def _standardize_colnames(cols):
    out = []
    for c in cols:
        c2 = re.sub(r"[^\w]+", "_", c.strip().lower())
        c2 = re.sub(r"__+", "_", c2).strip("_")
        out.append(c2)
    return out


def _safe_floatify(df):
    for c in df.columns:
        if c in ("label", "label_text", "ts_unix", "__file"):
            continue
        if df[c].dtype == "object":
            df[c] = pd.to_numeric(df[c], errors="ignore")
    return df


def _parse_timestamp(series, fmt=None):
    """
    Try to parse a real timestamp column.
    If fmt is given, use it; else try auto/dateutil.
    """
    if fmt:
        return pd.to_datetime(series, format=fmt, errors="coerce")
    # auto
    try:
        return pd.to_datetime(series, errors="coerce")
    except Exception:
        return pd.to_datetime(
            [parser.parse(x) if isinstance(x, str) else pd.NaT for x in series],
            errors="coerce",
        )


def _build_surrogate_ts(chunk, cfg, running_index_start):
    """
    Make a fake time axis when the CSV has no timestamp.
    Two modes:
      - file_order: strictly increasing integers
      - duration_cumsum: use Flow Duration to make a smoother axis
    """
    ts_cfg = cfg.get("timestamp", {}) or {}
    mode = ts_cfg.get("fallback", "file_order")
    dur_col = ts_cfg.get("duration_col", "Flow Duration").lower()

    if mode == "duration_cumsum" and dur_col in chunk.columns:
        dur = pd.to_numeric(chunk[dur_col], errors="coerce").fillna(0.0).astype("float64")
        cs = dur.cumsum()
        surrogate = (cs + float(running_index_start)).astype("float64")
        next_start = running_index_start + cs.iloc[-1] + 1.0
        # scale to int
        return (surrogate * 1e3).astype("int64"), next_start
    else:
        n = len(chunk)
        idx = np.arange(running_index_start, running_index_start + n, dtype="int64")
        return idx, running_index_start + n


# ------------------------------------------------------------
# main
# ------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Curate CICIDS2017 CSVs into a cleaned parquet")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    raw_dir = Path(cfg["raw_csv_dir"])
    work_dir = Path(cfg["work_dir"])
    out_dir = Path(cfg["out_dir"])
    ensure_dirs(work_dir, out_dir)

    # Optional: restrict to specific CSVs (filenames or full paths)
    include_files = set(cfg.get("files_include", []) or [])

    drop_cols = set([c.lower() for c in cfg.get("drop_cols", [])])
    label_col = cfg.get("label_col", "Label")
    ts_cfg = cfg.get("timestamp", {}) or {}
    real_ts_col = ts_cfg.get("column", None)
    real_ts_fmt = ts_cfg.get("format", ts_cfg.get("fmt", None))

    subset_cfg = cfg.get("subset", {"enabled": False})
    subset_enabled = subset_cfg.get("enabled", False)
    subset_mode = subset_cfg.get("mode", "class_cap")
    class_caps = subset_cfg.get("class_caps", {}) or {}

    csvs = sorted(raw_dir.glob("*.csv"))
    if include_files:
        csvs = [
            p for p in csvs
            if p.name in include_files or str(p) in include_files
        ]
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in {raw_dir} (include filter={include_files or 'None'})")

    frames = []
    taken_counts = {}  # for per-class caps

    # --------------------------------------------------------
    # read all CSVs (chunked) and normalize
    # --------------------------------------------------------
    for p in tqdm(csvs, desc="Reading CSVs"):
        # we want each file to start its surrogate timeline from 0 (then concat will sort)
        running_index = 0

        for chunk in pd.read_csv(p, low_memory=False, chunksize=200_000):
            # normalize column names
            chunk.columns = _standardize_colnames(chunk.columns)

            # make sure label column exists
            lbl_name = label_col.lower()
            if lbl_name not in chunk.columns:
                # try plain "label"
                if "label" in chunk.columns:
                    lbl_name = "label"
                else:
                    # skip chunks with no label
                    continue

            # standardize label
            chunk["label_text"] = chunk[lbl_name].astype(str)
            chunk["label"] = (~chunk[lbl_name].astype(str).str.contains("benign", case=False)).astype(int)

            # try to get real timestamp
            ts_series = None
            if real_ts_col and real_ts_col.lower() in chunk.columns:
                ts_series = _parse_timestamp(chunk[real_ts_col.lower()], real_ts_fmt)
            else:
                # try to guess common names
                guess = None
                for cand in ["timestamp", "timestamp_", "time", "flow_start", "date", "date_time"]:
                    if cand in chunk.columns:
                        guess = cand
                        break
                if guess is not None:
                    ts_series = _parse_timestamp(chunk[guess], real_ts_fmt)

            if ts_series is not None and ts_series.notna().any():
                # real timestamp available
                chunk["ts_unix"] = (ts_series.astype("int64") // 10**9)
            else:
                # fabricate
                surrogate_ts, running_index = _build_surrogate_ts(chunk, cfg, running_index)
                chunk["ts_unix"] = surrogate_ts

            # drop configured columns AFTER we made ts_unix
            # but keep label, label_text, ts_unix
            keep_cols = [c for c in chunk.columns if c not in drop_cols]
            needed = ["label", "label_text", "ts_unix"]
            for n in needed:
                if n not in keep_cols:
                    keep_cols.append(n)
            chunk = chunk[keep_cols]

            # optional: subset with class caps
            if subset_enabled and subset_mode in ("class_cap", "hybrid"):
                keep_idx = []
                for i, row in chunk.iterrows():
                    cls = row["label_text"]
                    cap = class_caps.get(cls, None)
                    if cap is None:
                        keep_idx.append(i)
                        continue
                    cnt = taken_counts.get(cls, 0)
                    if cnt < cap:
                        taken_counts[cls] = cnt + 1
                        keep_idx.append(i)
                chunk = chunk.loc[keep_idx]

            if len(chunk):
                chunk["__file"] = p.name  # keep origin for debugging
                frames.append(chunk)

    if not frames:
        raise ValueError("No data left after loading/subsetting; relax your config.")

    # --------------------------------------------------------
    # concat and basic cleaning
    # --------------------------------------------------------
    df = pd.concat(frames, ignore_index=True)

    # convert remaining numeric-like fields
    df = _safe_floatify(df)

    # drop columns with too many NAs
    max_na = cfg.get("feature_select", {}).get("max_na_frac", 0.2)
    na_frac = df.isna().mean()
    drop_na_cols = na_frac[na_frac > max_na].index.tolist()

    # drop zero-variance cols
    drop_zero = []
    if cfg.get("feature_select", {}).get("drop_zero_var", True):
        for c in df.columns:
            if c in {"label", "label_text", "ts_unix", "__file"}:
                continue
            vals = df[c].dropna().unique()
            if len(vals) <= 1:
                drop_zero.append(c)

    manual_blacklist = set([c.lower() for c in cfg.get("feature_select", {}).get("blacklist", [])])
    drop_manual = [c for c in df.columns if c.lower() in manual_blacklist]

    drop_all = set(drop_na_cols) | set(drop_zero) | set(drop_manual)
    df = df.drop(columns=[c for c in drop_all if c in df.columns], errors="ignore")

    # sort for neatness
    df = df.sort_values(["__file", "ts_unix"]).reset_index(drop=True)

    # --------------------------------------------------------
    # stratified split across the WHOLE dataset
    # --------------------------------------------------------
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

    # --------------------------------------------------------
    # save continuous matrix (without helper)
    # --------------------------------------------------------
    out_path = Path(cfg["out_dir"]) / cfg["outputs"]["continuous_parquet"]
    df_out = pd.concat([df_train, df_val, df_test], ignore_index=True)
    df_out = df_out.drop(columns=["__file"], errors="ignore")
    df_out.to_parquet(out_path, index=False)

    # --------------------------------------------------------
    # save metadata + split info
    # --------------------------------------------------------
    meta = {
        "columns": df_out.columns.tolist(),
        "dropped_columns": sorted(list(drop_all)),
        "label_positive_is_attack": True,
        "class_balance_overall": df_out["label"].value_counts(normalize=True).to_dict(),
    }
    save_json(meta, Path(cfg["out_dir"]) / cfg["outputs"]["meta_json"])

    split_info = {
        "n_total": int(len(df_out)),
        "train": int(len(df_train)),
        "val": int(len(df_val)),
        "test": int(len(df_test)),
        "class_dist": {
            "train": df_train["label"].value_counts().to_dict(),
            "val": df_val["label"].value_counts().to_dict(),
            "test": df_test["label"].value_counts().to_dict(),
        },
        "note": "Stratified split across all days because CICIDS2017 has day-specific attacks.",
    }
    save_json(split_info, Path(cfg["out_dir"]) / cfg["outputs"]["splits_json"])

    print(f"[OK] saved continuous matrix to {out_path}")
    print("[OK] split info:", json.dumps(split_info, indent=2))


if __name__ == "__main__":
    main()
