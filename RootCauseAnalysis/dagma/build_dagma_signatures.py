#!/usr/bin/env python3
import json
from pathlib import Path

import numpy as np
import pandas as pd

# paths are relative to this file's folder
BASE_DIR = Path(__file__).resolve().parent
ATTACK_CSV = BASE_DIR / "dagma_adj_attack_weighted.csv"
NORMAL_CSV = BASE_DIR / "dagma_adj_normal_weighted.csv"
OUT_EDGES = BASE_DIR / "signature_edges.csv"
OUT_SUMMARY = BASE_DIR / "signature_summary.json"

# thresholds for selecting signature edges
MIN_ATTACK_ABS = 0.02      # minimum |weight| in attack graph
MIN_ABS_DIFF   = 0.01      # minimum (|w_attack| - |w_normal|)
MIN_RATIO      = 1.5       # minimum |w_attack| / (|w_normal|+eps)

EPS = 1e-8


def main():
    atk = pd.read_csv(ATTACK_CSV, index_col=0)
    norm = pd.read_csv(NORMAL_CSV, index_col=0)

    # align nodes
    nodes = sorted(set(atk.index) | set(norm.index))
    atk = atk.reindex(index=nodes, columns=nodes, fill_value=0.0)
    norm = norm.reindex(index=nodes, columns=nodes, fill_value=0.0)

    rows = []
    total_pairs = 0

    for src in nodes:
        for dst in nodes:
            if src == dst:
                continue
            total_pairs += 1

            w_a = float(atk.loc[src, dst])
            w_n = float(norm.loc[src, dst])
            abs_a = abs(w_a)
            abs_n = abs(w_n)

            abs_diff = abs_a - abs_n
            ratio = abs_a / (abs_n + EPS)

            # selection rule
            if abs_a < MIN_ATTACK_ABS:
                continue
            if abs_diff < MIN_ABS_DIFF:
                continue
            if ratio < MIN_RATIO:
                continue

            rows.append(
                {
                    "src": src,
                    "dst": dst,
                    "weight_attack": w_a,
                    "weight_normal": w_n,
                    "abs_attack": abs_a,
                    "abs_normal": abs_n,
                    "abs_diff": abs_diff,
                    "ratio": ratio,
                }
            )

    if rows:
        edges = pd.DataFrame(rows).sort_values(
            ["ratio", "abs_diff"], ascending=[False, False]
        )
    else:
        edges = pd.DataFrame(
            columns=[
                "src",
                "dst",
                "weight_attack",
                "weight_normal",
                "abs_attack",
                "abs_normal",
                "abs_diff",
                "ratio",
            ]
        )

    edges.to_csv(OUT_EDGES, index=False)

    summary = {
        "method": "dagma",
        "attack_file": str(ATTACK_CSV),
        "normal_file": str(NORMAL_CSV),
        "thresholds": {
            "min_attack_abs": MIN_ATTACK_ABS,
            "min_abs_diff": MIN_ABS_DIFF,
            "min_ratio": MIN_RATIO,
        },
        "n_total_pairs": int(total_pairs),
        "n_selected": int(len(edges)),
        "top_edges_preview": edges.head(10).to_dict(orient="records"),
    }

    with open(OUT_SUMMARY, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved DAGMA signature edges to {OUT_EDGES}")
    print(f"Saved DAGMA signature summary to {OUT_SUMMARY}")
    print(f"Selected {len(edges)} edges out of {total_pairs}")


if __name__ == "__main__":
    main()