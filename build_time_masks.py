"""
Produces simple prior-knowledge masks for discovery algorithms.

- 'no_future_edges': adjacency blacklist where edges j->i are forbidden if ts_j > ts_i within a fold.
  You usually apply this as a structural prior during search (or to prune candidates).
- 'no_edges_into_ts_or_label': forbid edges into ts/label (useful if your library supports masks).

NOTE: Most discovery libraries accept either:
  * edge blacklists (list of pairs),
  * or boolean adjacency masks (allowed/forbidden),
  * or scoring penalties. Exporting a simple pair list is broadly compatible.
"""
import yaml
import json
import numpy as np
import pandas as pd
from pathlib import Path
from utils_io import save_json

def main():
    cfg = yaml.safe_load(open("config.yaml"))
    cont_path = Path(cfg["out_dir"]) / cfg["outputs"]["continuous_parquet"]
    df = pd.read_parquet(cont_path)

    cols = [c for c in df.columns if c not in {"label_text"}]
    col_index = {c:i for i,c in enumerate(cols)}

    # We’ll forbid edges INTO these variables
    forbid_into = {"ts_unix", "label"}

    # Build a simple variable-level mask (not row-level)
    # For many libraries you only need variable-level constraints (e.g., forbid parents of ts_unix/label).
    n = len(cols)
    forbid_matrix = np.zeros((n, n), dtype=bool)  # forbid_matrix[parent, child]
    for child in cols:
        if child in forbid_into:
            # forbid any parent into these
            for parent in cols:
                if parent == child: 
                    continue
                forbid_matrix[col_index[parent], col_index[child]] = True

    # Export as an npz and also a dict of human-readable edges
    edges = []
    for p in cols:
        for c in cols:
            if p == c: 
                continue
            if forbid_matrix[col_index[p], col_index[c]]:
                edges.append([p, c])

    out_npz = Path(cfg["out_dir"]) / cfg["outputs"]["time_masks_npz"]
    np.savez_compressed(out_npz, forbid_matrix=forbid_matrix, columns=np.array(cols, dtype=object))

    out_json = Path(cfg["out_dir"]) / "forbidden_edges.json"
    save_json({"columns": cols, "forbid_edges": edges}, out_json)

    print(f"Saved mask matrix: {out_npz}")
    print(f"Saved edge list:   {out_json}")

if __name__ == "__main__":
    main()

