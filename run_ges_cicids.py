# run_ges_cicids.py - GES with Progress Tracking
# Discovers causal relationships in CICIDS2017 (continuous features) using GES.

import os, time, json
from datetime import datetime
import numpy as np
import pandas as pd
import argparse
print("Importing plotting/libs...")
import matplotlib.pyplot as plt
import networkx as nx

# ========== UTILS ==========
def now():
    return datetime.now().strftime("%H:%M:%S")

def estimate_minutes(n_vars, n_samples):
    # rough order-only estimate: GES is typically faster than NOTEARS on small p
    return max(0.1, (n_vars**2) * (n_samples / 20000) / 10)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-vars", type=int, default=20, help="Vars to keep by variance; use -1 for all.")
    parser.add_argument("--sample-n", type=int, default=0, help="Row subsample for faster trials (0=all).")
    parser.add_argument("--parent-cap", type=int, default=3, help="Max parents per node (causal-learn backend).")
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "pgmpy", "causal-learn"],
                        help="GES backend preference.")
    args = parser.parse_args()


    os.makedirs("results", exist_ok=True)
    FORCE_BACKEND = "causallearn"


    # ========== START TOTAL TIMER ==========
    script_start = time.time()

    # ========== STEP 1: LOAD DATA ==========
    print("\n" + "="*70)
    print("STEP 1: LOADING DATA")
    print("="*70)
    t0 = time.time()
    try:
        df = pd.read_parquet("data/curated/CICIDS2017_continuous.parquet")
        print(f"✓ Loaded {df.shape[0]:,} rows, {df.shape[1]} columns")
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        raise
    print(f"⏱️  Time taken: {time.time() - t0:.2f} s")

    # ========== STEP 2: FEATURE SELECTION ==========
    print("\n" + "="*70)
    print("STEP 2: FEATURE SELECTION")
    print("="*70)
    t0 = time.time()

    # Keep only numeric, drop common non-feature columns if present
    df = df.drop(columns=["label_text"], errors="ignore")
    df = df.select_dtypes(include=["number"])
    protect_cols = {"label", "ts_unix"}
    feature_cols = [c for c in df.columns if c not in protect_cols]

    MAX_VARS = None if args.max_vars == -1 else args.max_vars
    print(f"Selecting top {MAX_VARS} features by variance...")
    if len(feature_cols) > MAX_VARS:
        variances = df[feature_cols].var()
        feature_cols = variances.nlargest(MAX_VARS).index.tolist()

    df = df[feature_cols]
    print(f"✓ Selected features: {list(df.columns)}")
    print(f"⏱️  Time taken: {time.time() - t0:.2f} s")

    # ========== STEP 3: PREPROCESSING ==========
    print("\n" + "="*70)
    print("STEP 3: DATA PREPROCESSING")
    print("="*70)
    t0 = time.time()

    df = df.fillna(df.mean(numeric_only=True))
    df = (df - df.mean()) / (df.std(ddof=0) + 1e-10)
    df = df.replace([np.inf, -np.inf], 0).fillna(0)

    print(f"✓ Data shape: {df.shape}")
    print(f"✓ Data range: [{df.min().min():.2f}, {df.max().max():.2f}]")
    print(f"⏱️  Time taken: {time.time() - t0:.2f} s")

    # ========== STEP 4: RUN GES ==========
    print("\n" + "="*70)
    print("STEP 4: RUNNING GES")
    print("="*70)

    n_vars, n_samples = df.shape[1], df.shape[0]
    est_min = estimate_minutes(n_vars, n_samples)
    print("Parameters:")
    print(f"  - Variables: {n_vars}")
    print(f"  - Samples: {n_samples:,}")
    print(f"\n⏱️  Estimated time: {est_min:.1f}-{2*est_min:.1f} minutes")
    print(f"⏱️  Started at: {now()}")

    ges_backend = None
    ges_start = time.time()

    # Preferred: pgmpy >= 1.0 (has native GES with scoring strings like 'bic-g')
    try:
        from pgmpy.estimators import GES as PGMPY_GES  # pgmpy >= 1.0
        ges_backend = "pgmpy"
        print("✓ Using pgmpy.estimators.GES with scoring_method='bic-g'")
        est = PGMPY_GES(df)
        # For standardized continuous data, BIC-Gaussian is appropriate
        dag = est.estimate(scoring_method="bic-g")  # returns a pgmpy.base.DAG
        ges_time = time.time() - ges_start
        print(f"\n✓ GES completed (pgmpy) in {ges_time/60:.2f} min ({ges_time:.1f} s)")
        edges = list(dag.edges())
        nodes = list(dag.nodes())
    except Exception as e_pgmpy:
        # Fallback: causal-learn (works with numpy arrays)
        try:
            from causallearn.search.ScoreBased.GES import ges
            try:
                # prefer documented import path for BIC
                from causallearn.score.LocalScoreFunction import local_score_BIC
            except Exception:
                # older aliases (rare)
                from causallearn.score.LocalScore import local_score_BIC  # type: ignore
            ges_backend = "causal-learn"
            print("↪ Falling back to causal-learn GES with local_score_BIC")
            X = df.values
            cg = ges(X, score_func=local_score_BIC, maxP=3)  # returns a Record dict-like
            G = cg["G"].graph  # adjacency with direction encoding
            p = G.shape[0]
            idx2name = list(df.columns)
            edges = []
            # Per docs: G[j,i]=1 and G[i,j]=-1 indicates i -> j
            for i in range(p):
                for j in range(p):
                    if G[j, i] == 1 and G[i, j] == -1:
                        edges.append((idx2name[i], idx2name[j]))
            nodes = idx2name
            ges_time = time.time() - ges_start
            print(f"\n✓ GES completed (causal-learn) in {ges_time/60:.2f} min ({ges_time:.1f} s)")
        except Exception as e_cl:
            print(f"\n✗ GES failed.\n  pgmpy error: {e_pgmpy}\n  causal-learn error: {e_cl}")
            raise

    print(f"✓ Number of nodes: {len(nodes)}")
    print(f"✓ Number of edges: {len(edges)}")

    # ========== STEP 5: EXTRACT EDGES ==========
    print("\n" + "="*70)
    print("STEP 5: EXTRACTING EDGES")
    print("="*70)
    t0 = time.time()

    # No native weights from GES; set weight=1.0 for consistency with your NOTEARS output format
    edge_rows = [(u, v, 1.0) for (u, v) in edges]
    print(f"✓ Extracted {len(edge_rows)} directed edges")
    print(f"⏱️  Time taken: {time.time() - t0:.2f} s")

    # ========== STEP 6: DISPLAY EDGES (Top 20 alphabetical) ==========
    if edge_rows:
        print("\n" + "="*70)
        print("DISCOVERED CAUSAL EDGES (first 20 alphabetical)")
        print("="*70)
        for i, (src, tgt, w) in enumerate(sorted(edge_rows)[:20], 1):
            print(f"  {i:2d}. {src:30s} -> {tgt:30s} (weight: {w:.1f})")
        if len(edge_rows) > 20:
            print(f"  ... and {len(edge_rows) - 20} more edges")

    # ========== STEP 7: SAVE RESULTS ==========
    print("\n" + "="*70)
    print("STEP 6: SAVING RESULTS")
    print("="*70)
    t0 = time.time()

    all_nodes = list(nodes)
    name2idx = {n: i for i, n in enumerate(all_nodes)}
    adj = np.zeros((len(all_nodes), len(all_nodes)), dtype=int)
    for u, v in edges:
        adj[name2idx[u], name2idx[v]] = 1

    pd.DataFrame(adj, index=all_nodes, columns=all_nodes).to_csv("results/ges_adj.csv")
    pd.DataFrame(edge_rows, columns=["source", "target", "weight"]).to_csv(
        "results/ges_edges.csv", index=False
    )
    print("✓ Saved: results/ges_adj.csv")
    print("✓ Saved: results/ges_edges.csv")
    print(f"⏱️  Time taken: {time.time() - t0:.2f} s")

    # ========== STEP 8: VISUALIZE ==========
    print("\n" + "="*70)
    print("STEP 7: GENERATING VISUALIZATION")
    print("="*70)
    t0 = time.time()
    try:
        Gnx = nx.DiGraph()
        Gnx.add_nodes_from(all_nodes)
        Gnx.add_edges_from(edges)
        plt.figure(figsize=(12, 10))
        pos = nx.spring_layout(Gnx, k=1.5, iterations=50, seed=42) if len(all_nodes) > 10 else nx.circular_layout(Gnx)
        plt.title(f"GES Causal Graph - CICIDS2017\n({len(edges)} edges discovered; backend={ges_backend})",
                  fontsize=14, fontweight="bold")
        nx.draw(
            Gnx, pos,
            with_labels=True, labels={n: n for n in all_nodes},
            node_color="lightblue", node_size=1500,
            font_size=8, font_weight="bold",
            arrows=True, arrowsize=12, edge_color="blue", width=1.5,
            connectionstyle="arc3,rad=0.1",
        )
        plt.tight_layout()
        plt.savefig("results/ges_graph.png", dpi=300, bbox_inches="tight")
        plt.close()
        print("✓ Saved: results/ges_graph.png")
        print(f"⏱️  Time taken: {time.time() - t0:.2f} s")
    except Exception as e:
        print(f"✗ Visualization failed: {e}")

    # ========== FINAL SUMMARY ==========
    total_time = time.time() - script_start
    density = len(edges) / max(1, (len(all_nodes) * (len(all_nodes) - 1)))
    print("\n" + "="*70)
    print("✅ GES COMPLETED")
    print("="*70)
    print(f"Variables analyzed: {len(all_nodes)}")
    print(f"Edges discovered: {len(edges)}")
    print(f"Graph density: {density:.3f}")
    print(f"\n⏱️  TOTAL TIME: {total_time/60:.2f} minutes ({total_time:.1f} seconds)")
    print(f"⏱️  Finished at: {now()}")

    timing = {
        "total_time_seconds": total_time,
        "total_time_minutes": total_time / 60,
        "ges_time_seconds": ges_time,
        "ges_time_minutes": ges_time / 60,
        "n_variables": len(all_nodes),
        "n_samples": len(df),
        "n_edges": len(edges),
        "backend": ges_backend,
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open("results/ges_timing.json", "w") as f:
        json.dump(timing, f, indent=2)
    print("\n✓ Saved timing info to: results/ges_timing.json")

    # ========== NOTES ==========
    """
    Backends:
    - pgmpy >= 1.0: uses pgmpy.estimators.GES with scoring_method='bic-g' for standardized continuous data.
    - causal-learn: uses GES with local_score_BIC (linear-Gaussian) on numpy arrays.
    
    Outputs:
    - results/ges_adj.csv   : binary adjacency (u,v) = 1 if u -> v
    - results/ges_edges.csv : edge list (weight=1.0 placeholder; GES doesn't provide weights)
    - results/ges_graph.png : networkx visualization
    - results/ges_timing.json : timing & meta
    
    Tip:
    - If the pgmpy import fails, either upgrade pgmpy (>=1.0) or install causal-learn:
      poetry add causal-learn
    """