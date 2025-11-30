#!/usr/bin/env python3
"""
Run DirectLiNGAM on curated CICIDS2017 continuous data.

Notes:
- Requires the `lingam` package (pip/poetry install lingam).
- Loads the continuous parquet pointed to by config.yaml.
- Outputs adjacency and edge list CSVs under --outdir.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def parse_args():
    ap = argparse.ArgumentParser(description="Run DirectLiNGAM on curated data")
    ap.add_argument("--config", default="config.yaml", help="Config file pointing to curated parquet")
    ap.add_argument("--outdir", default="results/lingam", help="Where to write outputs")
    ap.add_argument("--max-vars", type=int, default=50, help="Cap features by variance (-1 for all)")
    ap.add_argument(
        "--weight-threshold",
        type=float,
        default=0.0,
        help="Zero out edges with |weight| below this value before saving (e.g., 0.2, 0.3, 0.5)",
    )
    return ap.parse_args()


def main():
    args = parse_args()

    try:
        from lingam import DirectLiNGAM
    except Exception as e:
        print(f"✗ Could not import lingam.DirectLiNGAM: {e}")
        print("→ Install with: poetry add lingam")
        return

    cfg = yaml.safe_load(open(args.config))
    data_path = Path(cfg["out_dir"]) / cfg["outputs"]["continuous_parquet"]
    outdir = Path(args.outdir)
    os.makedirs(outdir, exist_ok=True)

    print(f"Loading data: {data_path}")
    df = pd.read_parquet(data_path)
    df = df.drop(columns=["label_text"], errors="ignore")

    protect = {"label", "ts_unix"}
    feature_cols = [c for c in df.columns if c not in protect]

    # Optionally cap by variance for tractability
    if args.max_vars != -1 and len(feature_cols) > args.max_vars:
        variances = df[feature_cols].var()
        feature_cols = variances.nlargest(args.max_vars).index.tolist()
        print(f"Downselected to top {len(feature_cols)} features by variance.")

    df = df[feature_cols]

    # Clean/standardize
    df = df.fillna(df.mean(numeric_only=True))
    df = (df - df.mean()) / (df.std(ddof=0) + 1e-8)
    df = df.replace([np.inf, -np.inf], 0).fillna(0)

    X = df.to_numpy(dtype=np.float64)

    print("Running DirectLiNGAM ...")
    start = time.time()
    model = DirectLiNGAM()
    model.fit(X)
    elapsed = time.time() - start

    W = model.adjacency_matrix_
    cols = df.columns.tolist()

    # Build edge list with weights (apply threshold if requested)
    edges = []
    for i, src in enumerate(cols):
        for j, tgt in enumerate(cols):
            if i == j:
                continue
            w = float(W[i, j])
            if abs(w) >= args.weight_threshold:
                edges.append((src, tgt, w))

    edges_sorted = sorted(edges, key=lambda x: abs(x[2]), reverse=True)
    adj = (np.abs(W) >= args.weight_threshold).astype(int)

    adj_path = outdir / "lingam_adj.csv"
    edge_path = outdir / "lingam_edges.csv"
    timing_path = outdir / "lingam_timing.json"

    pd.DataFrame(adj, index=cols, columns=cols).to_csv(adj_path)
    pd.DataFrame(edges_sorted, columns=["source", "target", "weight"]).to_csv(edge_path, index=False)
    json.dump(
        {
            "n_variables": len(cols),
            "n_samples": len(df),
            "n_edges": len(edges_sorted),
            "max_vars": args.max_vars,
            "weight_threshold": args.weight_threshold,
            "elapsed_seconds": elapsed,
        },
        open(timing_path, "w"),
        indent=2,
    )

    print(f"✓ DirectLiNGAM finished in {elapsed:.1f}s")
    print(f"✓ Saved adjacency: {adj_path}")
    print(f"✓ Saved edges:     {edge_path}")
    print(f"✓ Saved timing:    {timing_path}")
    if edges_sorted:
        print("\nTop edges (by |weight|):")
        for i, (s, t, w) in enumerate(edges_sorted[:10], 1):
            print(f"  {i:2d}. {s} -> {t} (w={w:.4f})")


if __name__ == "__main__":
    main()
