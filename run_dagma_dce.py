#!/usr/bin/env python3
"""
Run DAGMA-DCE (linear) on curated CICIDS2017 data.

Notes:
- Expects the `dagma` package (pip install dagma).
- Uses the curated continuous parquet specified in the provided config.
- Mirrors the other runner scripts in this repo.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def _to_numpy(arr):
    if hasattr(arr, "detach"):
        arr = arr.detach()
    if hasattr(arr, "cpu"):
        arr = arr.cpu()
    return np.asarray(arr)


def parse_args():
    ap = argparse.ArgumentParser(description="Run DAGMA-DCE on curated data")
    ap.add_argument("--config", default="config.yaml", help="Config file pointing to curated parquet")
    ap.add_argument("--outdir", default="results/dagma_dce", help="Where to write outputs")
    ap.add_argument("--max-vars", type=int, default=68, help="Cap features by variance")
    ap.add_argument("--w-threshold", type=float, default=0.3, help="Edge weight threshold")
    ap.add_argument("--lambda1", type=float, default=0.02, help="L1 sparsity penalty")
    ap.add_argument("--lambda2", type=float, default=0.0, help="L2 penalty")
    ap.add_argument("--max-iter", type=int, default=500, help="Max iterations for DAGMA")
    ap.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    ap.add_argument("--h-tol", type=float, default=1e-8, help="Acyclicity tolerance")
    return ap.parse_args()


def main():
    args = parse_args()

    try:
        from dagma.linear import DagmaLinear
    except Exception as e:
        print(f"✗ Could not import dagma.linear.DagmaLinear: {e}")
        print("→ Install with: python3 -m pip install dagma")
        return

    if args.lambda2 != 0.0:
        print("⚠️ dagma.linear.DagmaLinear does not support lambda2; ignoring provided value.")
    if args.h_tol != 1e-8:
        print("⚠️ dagma.linear.DagmaLinear does not expose h_tol; ignoring provided value.")

    cfg = yaml.safe_load(open(args.config))
    data_path = Path(cfg["out_dir"]) / cfg["outputs"]["continuous_parquet"]
    outdir = Path(args.outdir)
    os.makedirs(outdir, exist_ok=True)

    print(f"Loading data: {data_path}")
    df = pd.read_parquet(data_path)
    df = df.drop(columns=["label_text"], errors="ignore")

    protect = {"label", "ts_unix"}
    feature_cols = [c for c in df.columns if c not in protect]
    if len(feature_cols) > args.max_vars:
        variances = df[feature_cols].var()
        feature_cols = variances.nlargest(args.max_vars).index.tolist()
        print(f"Downselected to top {len(feature_cols)} features by variance.")

    X = df[feature_cols].to_numpy(dtype=np.float64)
    X = np.nan_to_num((X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8))

    print("Running DAGMA-DCE ...")
    start = time.time()
    model = DagmaLinear(loss_type="l2")
    W = model.fit(
        X,
        lambda1=args.lambda1,
        w_threshold=args.w_threshold,
        max_iter=args.max_iter,
        lr=args.lr,
    )
    elapsed = time.time() - start
    W = _to_numpy(W)

    edges = []
    for i, src in enumerate(feature_cols):
        for j, tgt in enumerate(feature_cols):
            if i == j:
                continue
            w = float(W[i, j])
            if abs(w) >= args.w_threshold:
                edges.append((src, tgt, w))

    edges_sorted = sorted(edges, key=lambda x: abs(x[2]), reverse=True)
    adj = (np.abs(W) >= args.w_threshold).astype(int)

    adj_path = outdir / "dagma_adj.csv"
    edge_path = outdir / "dagma_edges.csv"
    timing_path = outdir / "dagma_timing.json"

    pd.DataFrame(adj, index=feature_cols, columns=feature_cols).to_csv(adj_path)
    pd.DataFrame(edges_sorted, columns=["source", "target", "weight"]).to_csv(edge_path, index=False)
    json.dump(
        {
            "n_variables": len(feature_cols),
            "n_samples": len(df),
            "n_edges": len(edges_sorted),
            "w_threshold": args.w_threshold,
            "lambda1": args.lambda1,
            "lambda2": args.lambda2,
            "max_iter": args.max_iter,
            "lr": args.lr,
            "h_tol": args.h_tol,
            "elapsed_seconds": elapsed,
        },
        open(timing_path, "w"),
        indent=2,
    )

    print(f"✓ DAGMA-DCE finished in {elapsed:.1f}s")
    print(f"✓ Saved adjacency: {adj_path}")
    print(f"✓ Saved edges:     {edge_path}")
    print(f"✓ Saved timing:    {timing_path}")
    if edges_sorted:
        print("\nTop edges (by |weight|):")
        for i, (s, t, w) in enumerate(edges_sorted[:10], 1):
            print(f"  {i:2d}. {s} -> {t} (w={w:.4f})")


if __name__ == "__main__":
    main()
