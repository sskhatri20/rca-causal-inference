"""
Run DAGMA with Domain Constraints on CICIDS2017 Thursday (Web Attack) Data
===========================================================================

This script:
1. Loads Thursday web attack data (Brute Force, XSS, SQL Injection)
2. Selects top variables by variance or mutual information
3. Applies domain knowledge constraints
4. Runs DAGMA algorithm
5. Validates results
6. Saves output for falsification testing

Author: Prantik Paul
Date: 2024
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-blocking backend
import matplotlib.pyplot as plt
import networkx as nx
from pathlib import Path
import time
from datetime import datetime

# DAGMA
try:
    from dagma.linear import DagmaLinear
    from dagma.utils import is_dag
except ImportError:
    print("ERROR: dagma not installed. Run: pip install dagma")
    exit(1)

# Our domain constraints
from domain_constraints import create_constraints

# ===== CONFIGURATION =====
DATA_PATH = "../data/curated/CICIDS2017_continuous.parquet"  # Update to your path

# ========== CONSTRAINT TOGGLE ==========
USE_CONSTRAINTS = False  # ← Change to False/True
OUTPUT_DIR = "../results/dagma_no_constraints" if not USE_CONSTRAINTS else "../results/dagma_thursday"

MAX_VARS = 68  # Number of variables to use (15, 20, 40, or 68)

# DAGMA hyperparameters
LAMBDA1 = 0.02      # L1 regularization (sparsity) - higher = sparser
# LAMBDA2 = 0.01       # L2 regularization (stability) - can try 0.01 for 68 vars
T = 5               # Number of optimization iterations (increase if not DAG)
MU_INIT = 1.0       # Initial mu for augmented Lagrangian
W_THRESHOLD = 0.3   # Post-threshold for edge weights

# Variable selection method
SELECTION_METHOD = "variance"  # "variance" or "mutual_info"

# ===== UTILITY FUNCTIONS =====

def load_data(data_path):
    """Load and validate CICIDS2017 data"""
    print(f"\n{'='*80}")
    print(f"LOADING DATA")
    print(f"{'='*80}")
    
    df = pd.read_parquet(data_path)
    print(f"✓ Loaded {len(df)} samples with {len(df.columns)} features")
    
    # Remove label column if present
    label_cols = [c for c in df.columns if 'label' in c.lower()]
    if label_cols:
        print(f"✓ Removing label column(s): {label_cols}")
        df = df.drop(columns=label_cols)
    
    # Check for NaN/Inf
    nan_count = df.isnull().sum().sum()
    inf_count = np.isinf(df.select_dtypes(include=[np.number])).sum().sum()
    
    if nan_count > 0:
        print(f"⚠️  Found {nan_count} NaN values - filling with 0")
        df = df.fillna(0)
    
    if inf_count > 0:
        print(f"⚠️  Found {inf_count} Inf values - replacing with max finite value")
        df = df.replace([np.inf, -np.inf], np.nan)
        for col in df.columns:
            if df[col].isnull().any():
                max_val = df[col][~df[col].isnull()].max()
                df[col] = df[col].fillna(max_val)
    
    print(f"✓ Clean data: {df.shape}")
    return df


def select_variables(df, max_vars, method="variance"):
    """
    Select top variables for causal discovery
    
    Parameters
    ----------
    df : DataFrame
        Input data
    max_vars : int
        Number of variables to select
    method : str
        "variance" or "mutual_info"
    
    Returns
    -------
    list
        Selected column names
    """
    print(f"\n{'='*80}")
    print(f"VARIABLE SELECTION: {method.upper()}")
    print(f"{'='*80}")
    
    if max_vars >= len(df.columns):
        print(f"Using all {len(df.columns)} variables")
        return df.columns.tolist()
    
    if method == "variance":
        # Simple variance-based selection
        variances = df.var().sort_values(ascending=False)
        selected = variances.head(max_vars).index.tolist()
        
        print(f"✓ Selected top {max_vars} variables by variance")
        print(f"\nTop 10:")
        for i, (col, var) in enumerate(variances.head(10).items(), 1):
            selected_mark = "✓" if col in selected else " "
            print(f"  {selected_mark} {i:2d}. {col:40s} | Var: {var:,.2f}")
    
    elif method == "mutual_info":
        # TODO: Implement mutual information selection
        # Requires a target variable (e.g., attack vs normal)
        print("⚠️  Mutual info not implemented yet, falling back to variance")
        return select_variables(df, max_vars, method="variance")
    
    else:
        raise ValueError(f"Unknown selection method: {method}")
    
    return selected


def preprocess_data(X):
    """
    Preprocess data for DAGMA
    
    DAGMA works best with standardized data
    """
    print(f"\n{'='*80}")
    print(f"DATA PREPROCESSING")
    print(f"{'='*80}")
    
    from sklearn.preprocessing import StandardScaler
    
    # Check for constant columns
    constant_cols = []
    for i, col in enumerate(X.columns):
        if X[col].std() < 1e-10:
            constant_cols.append(col)
    
    if constant_cols:
        print(f"⚠️  Removing {len(constant_cols)} constant columns:")
        for col in constant_cols:
            print(f"    - {col}")
        X = X.drop(columns=constant_cols)
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X.values)
    
    print(f"✓ Standardized data shape: {X_scaled.shape}")
    print(f"✓ Mean: {X_scaled.mean():.6f}, Std: {X_scaled.std():.6f}")
    
    return X_scaled, X.columns.tolist(), scaler


def remove_cycles_iteratively(W_est, feature_names, max_threshold=0.8):
    """
    Iteratively remove weakest edges until DAG is achieved
    (Same logic as your NOTEARS pipeline)
    """
    from dagma.utils import is_dag
    import numpy as np
    
    W_clean = W_est.copy()
    threshold = 0.3  # Start with standard threshold
    
    print(f"\n{'='*80}")
    print("CYCLE REMOVAL")
    print(f"{'='*80}")
    
    iteration = 0
    while not is_dag(W_clean) and threshold <= max_threshold:
        iteration += 1
        W_clean = W_est.copy()
        W_clean[np.abs(W_clean) < threshold] = 0
        
        num_edges = np.sum(np.abs(W_clean) > 1e-6)
        print(f"Iteration {iteration}: threshold={threshold:.2f}, edges={num_edges}, DAG={is_dag(W_clean)}")
        
        threshold += 0.05
    
    if not is_dag(W_clean):
        print(f"\n⚠️  WARNING: Could not achieve DAG with thresholding up to {max_threshold}")
        print("   Trying edge-by-edge removal...")
        
        # Remove weakest edges one by one until DAG
        W_clean = W_est.copy()
        edges = []
        for i in range(len(feature_names)):
            for j in range(len(feature_names)):
                if abs(W_clean[i, j]) > 1e-6:
                    edges.append((i, j, abs(W_clean[i, j])))
        
        edges.sort(key=lambda x: x[2])  # Sort by weight (weakest first)
        
        for i, j, weight in edges:
            if is_dag(W_clean):
                break
            W_clean[i, j] = 0
            print(f"   Removed: {feature_names[i]} → {feature_names[j]} (weight: {weight:.4f})")
    
    if is_dag(W_clean):
        print(f"\n✓ Achieved DAG with {np.sum(np.abs(W_clean) > 1e-6)} edges")
    else:
        print(f"\n❌ FAILED to achieve DAG")
    
    return W_clean



def run_dagma_with_constraints(X, feature_names, exclude_edges, include_edges):
    """
    Run DAGMA algorithm with domain constraints
    
    Parameters
    ----------
    X : np.ndarray
        Standardized data matrix
    feature_names : list
        Feature names
    exclude_edges : tuple
        Forbidden edges
    include_edges : tuple  
        Required edges
    
    Returns
    -------
    W_est : np.ndarray
        Estimated adjacency matrix
    """
    print(f"\n{'='*80}")
    print(f"RUNNING DAGMA WITH CONSTRAINTS")
    print(f"{'='*80}")
    
    print(f"\nData shape: {X.shape}")

    # Print constraints info
    num_exclude = len(exclude_edges) if exclude_edges is not None else 0
    num_include = len(include_edges) if include_edges is not None else 0
    print(f"Constraints: {num_exclude} forbidden, {num_include} required")
    # print(f"Constraints: {len(exclude_edges)} forbidden, {len(include_edges)} required")
    
    print(f"\nHyperparameters:")
    print(f"  lambda1 (L1 reg): {LAMBDA1}")
    # print(f"  lambda2 (L2 reg): {LAMBDA2}")
    print(f"  T (iterations): {T}")
    print(f"  mu_init: {MU_INIT}")
    print(f"  w_threshold: {W_THRESHOLD}")
    
    # Initialize model
    model = DagmaLinear(loss_type='l2', verbose=True)
    
    # Fit with constraints
    print(f"\n{'='*80}")
    print("Starting DAGMA optimization...")
    start_time = time.time()
    
    try:
        W_est = model.fit(
            X,
            lambda1=LAMBDA1,
            # lambda2=LAMBDA2,,
            T=T,
            mu_init=MU_INIT,
            mu_factor=0.1,
            s=[1.0, 0.9, 0.8, 0.7, 0.6],  # Decreasing s schedule
            warm_iter=3e4,
            max_iter=8e4,
            lr=0.0003,
            w_threshold=W_THRESHOLD,
            exclude_edges=exclude_edges,
            include_edges=include_edges,
            checkpoint=1000
        )
    except Exception as e:
        print(f"\n❌ DAGMA optimization failed: {e}")
        raise
    
    elapsed = time.time() - start_time
    print(f"\n✓ DAGMA completed in {elapsed:.2f} seconds ({elapsed/60:.2f} minutes)")
    
    # Check if result is a DAG
    if is_dag(W_est):
        print("✓ Result is a valid DAG")
    else:
        print("❌ Result is NOT a DAG - applying cycle removal")
        W_est = remove_cycles_iteratively(W_est, feature_names)
        
        if not is_dag(W_est):
            raise ValueError("Failed to achieve DAG even after cycle removal. Try increasing T parameter.")
    
    # Statistics
    num_edges = np.sum(np.abs(W_est) > 1e-6)
    max_weight = np.max(np.abs(W_est))
    mean_weight = np.mean(np.abs(W_est[W_est != 0]))
    
    print(f"\n{'='*80}")
    print("ADJACENCY MATRIX STATISTICS")
    print(f"{'='*80}")
    print(f"Number of edges: {num_edges}")
    print(f"Max weight: {max_weight:.4f}")
    print(f"Mean non-zero weight: {mean_weight:.4f}")
    print(f"Sparsity: {1 - num_edges / (len(feature_names)**2):.2%}")
    
    # Check for numerical issues
    nan_count = np.sum(np.isnan(W_est))
    inf_count = np.sum(np.isinf(W_est))
    
    if nan_count > 0 or inf_count > 0:
        print(f"\n⚠️  WARNING: Numerical issues detected!")
        print(f"   NaN values: {nan_count}")
        print(f"   Inf values: {inf_count}")
    
    return W_est


def visualize_graph(W_est, feature_names, output_dir):
    """
    Visualize learned causal graph
    """
    print(f"\n{'='*80}")
    print("VISUALIZING GRAPH")
    print(f"{'='*80}")

    # Ensure output directory exists
    from pathlib import Path
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create directed graph
    G = nx.DiGraph()
    
    # Add nodes
    G.add_nodes_from(range(len(feature_names)))
    
    # Add edges with weights
    for i in range(len(feature_names)):
        for j in range(len(feature_names)):
            if abs(W_est[i, j]) > 1e-6:
                G.add_edge(i, j, weight=W_est[i, j])
    
    print(f"✓ Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    # Plot
    plt.figure(figsize=(20, 20))
    
    # Use hierarchical layout if possible
    try:
        pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
    except:
        pos = nx.circular_layout(G)
    
    # Draw
    nx.draw_networkx_nodes(G, pos, node_size=500, node_color='lightblue', alpha=0.7)
    
    # Draw edges with varying thickness
    edges = G.edges()
    if len(edges) == 0:
        print("⚠️  No edges to visualize (empty graph)")
        # Still save the plot with just nodes
        plt.title(f"DAGMA Causal Graph ({len(feature_names)} variables, 0 edges - EMPTY)")
        plt.axis('off')
        plt.tight_layout()
        output_path = Path(output_dir) / f"dagma_graph_{len(feature_names)}vars.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved empty graph visualization to {output_path}")
        plt.close()
        return
    weights = [abs(G[u][v]['weight']) for u, v in edges]
    max_weight = max(weights) if weights else 1.0
    widths = [3 * w / max_weight for w in weights]
    
    nx.draw_networkx_edges(G, pos, width=widths, alpha=0.5, arrows=True,
                          arrowsize=20, arrowstyle='->')
    
    # Labels
    labels = {i: name[:20] for i, name in enumerate(feature_names)}
    nx.draw_networkx_labels(G, pos, labels, font_size=8)
    
    plt.title(f"DAGMA Causal Graph ({len(feature_names)} variables, {G.number_of_edges()} edges)")
    plt.axis('off')
    plt.tight_layout()
    
    # Save
    output_path = Path(output_dir) / f"dagma_graph_{len(feature_names)}vars.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved graph visualization to {output_path}")
    plt.close()


def prepare_for_falsification(W_est, feature_names):
    """
    Prepare adjacency matrix for DoWhy falsification
    Same checks as your NOTEARS pipeline
    """
    import numpy as np
    
    print(f"\n{'='*80}")
    print("PREPARING FOR FALSIFICATION")
    print(f"{'='*80}")
    
    W_clean = W_est.copy()
    
    # 1. Check for NaN/Inf
    nan_count = np.sum(np.isnan(W_clean))
    inf_count = np.sum(np.isinf(W_clean))
    
    print(f"\n1. Checking for numerical issues:")
    print(f"   NaN values: {nan_count}")
    print(f"   Inf values: {inf_count}")
    
    if nan_count > 0 or inf_count > 0:
        print(f"   ⚠️  Replacing NaN/Inf with 0")
        W_clean = np.nan_to_num(W_clean, nan=0.0, posinf=0.0, neginf=0.0)
    
    # 2. Check for extreme values
    max_weight = np.max(np.abs(W_clean))
    print(f"\n2. Weight statistics:")
    print(f"   Max absolute weight: {max_weight:.4f}")
    
    if max_weight > 100:
        print(f"   ⚠️  Extremely large weights detected - clipping to [-100, 100]")
        W_clean = np.clip(W_clean, -100, 100)
    
    # 3. Remove very small weights (numerical noise)
    small_threshold = 1e-8
    small_count = np.sum((np.abs(W_clean) > 0) & (np.abs(W_clean) < small_threshold))
    if small_count > 0:
        print(f"\n3. Removing {small_count} very small weights (< {small_threshold})")
        W_clean[np.abs(W_clean) < small_threshold] = 0
    
    # 4. Verify DAG property
    from dagma.utils import is_dag
    if not is_dag(W_clean):
        print(f"\n❌ ERROR: Graph is not a DAG after cleaning!")
        raise ValueError("Graph must be a DAG for falsification")
    
    # 5. Final statistics
    num_edges = np.sum(np.abs(W_clean) > 1e-6)
    sparsity = 1 - num_edges / (len(feature_names)**2)
    
    print(f"\n4. Final graph statistics:")
    print(f"   Number of edges: {num_edges}")
    print(f"   Sparsity: {sparsity:.2%}")
    print(f"   Is DAG: ✓")
    
    print(f"\n✓ Ready for falsification")
    
    return W_clean

def save_results(W_est, feature_names, scaler, output_dir):
    """
    Save all results for later use (falsification, analysis)
    """
    print(f"\n{'='*80}")
    print("SAVING RESULTS")
    print(f"{'='*80}")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Prepare and save falsification-ready version
    W_falsify = prepare_for_falsification(W_est, feature_names)
    np.save(output_dir / f"W_est_{len(feature_names)}vars_falsify.npy", W_falsify)
    print(f"✓ Saved falsification-ready matrix")
    
    # Save original adjacency matrix
    np.save(output_dir / f"W_est_{len(feature_names)}vars.npy", W_est)
    print(f"✓ Saved adjacency matrix")
    
    # Save feature names
    with open(output_dir / f"feature_names_{len(feature_names)}vars.txt", 'w', encoding='utf-8') as f:
        for name in feature_names:
            f.write(f"{name}\n")
    print(f"✓ Saved feature names")
    
    # Save edge list (for easy inspection) - USE UTF-8 ENCODING
    with open(output_dir / f"edge_list_{len(feature_names)}vars.txt", 'w', encoding='utf-8') as f:
        f.write("Parent -> Child | Weight\n")
        f.write("="*60 + "\n")
        for i in range(len(feature_names)):
            for j in range(len(feature_names)):
                if abs(W_est[i, j]) > 1e-6:
                    f.write(f"{feature_names[i]:40s} -> {feature_names[j]:40s} | {W_est[i,j]:8.4f}\n")
    print(f"✓ Saved edge list")
    
    # Save metadata
    metadata = {
        'timestamp': datetime.now().isoformat(),
        'num_variables': len(feature_names),
        'num_edges': int(np.sum(np.abs(W_est) > 1e-6)),
        'max_weight': float(np.max(np.abs(W_est))),
        'hyperparameters': {
            'lambda1': LAMBDA1,
            'T': T,
            'mu_init': MU_INIT,
            'w_threshold': W_THRESHOLD
        },
        'is_dag': bool(is_dag(W_est))
    }
    
    import json
    with open(output_dir / f"metadata_{len(feature_names)}vars.json", 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)
    print(f"✓ Saved metadata")
    
    print(f"\n✓ All results saved to: {output_dir}")



def main():
    """Main execution"""
    print("\n" + "="*80)
    print("DAGMA WITH DOMAIN CONSTRAINTS - CICIDS2017 THURSDAY")
    print("="*80)
    print(f"Configuration:")
    print(f"  Data: {DATA_PATH}")
    print(f"  Max variables: {MAX_VARS}")
    print(f"  Selection method: {SELECTION_METHOD}")
    print(f"  Output: {OUTPUT_DIR}")
    
    # 1. Load data
    df = load_data(DATA_PATH)
    
    # 2. Select variables
    selected_vars = select_variables(df, MAX_VARS, method=SELECTION_METHOD)
    df_selected = df[selected_vars]

    print(f"\n{'='*80}")
    print(f"SELECTED FEATURES ({len(selected_vars)}):")
    print(f"{'='*80}")
    for i, var in enumerate(selected_vars, 1):
        print(f"{i:3d}. {var}")
    
    # 3. Preprocess
    X_scaled, feature_names, scaler = preprocess_data(df_selected)
    
    # 4. Create constraints (or skip if disabled)
    if USE_CONSTRAINTS:
        print(f"\n{'='*80}")
        print("CREATING DOMAIN CONSTRAINTS")
        print(f"{'='*80}")
        
        constraints = create_constraints(feature_names, verbose=True)
        exclude_edges, include_edges = constraints.get_dagma_constraints()
    else:
        print(f"\n{'='*80}")
        print("⚠️  RUNNING WITHOUT CONSTRAINTS")
        print(f"{'='*80}")
        exclude_edges = None
        include_edges = None

    # 5. Run DAGMA
    W_est = run_dagma_with_constraints(X_scaled, feature_names, 
                                       exclude_edges, include_edges)
    
    # 6. Verify constraints (only if constraints were used)
    if USE_CONSTRAINTS:
        violations = constraints.verify_constraints(W_est)
        constraints.print_verification(violations)
    else:
        print(f"\n{'='*80}")
        print("SKIPPING CONSTRAINT VERIFICATION (no constraints applied)")
        print(f"{'='*80}")

    # 7. Visualize
    visualize_graph(W_est, feature_names, OUTPUT_DIR)

    # 8. Save results
    save_results(W_est, feature_names, scaler, OUTPUT_DIR)
    
    print("\n" + "="*80)
    print("✅ DAGMA PIPELINE COMPLETE")
    print("="*80)
    print(f"\nNext steps:")
    print(f"1. Review graph visualization: {OUTPUT_DIR}/dagma_graph_{len(feature_names)}vars.png")
    print(f"2. Inspect edge list: {OUTPUT_DIR}/edge_list_{len(feature_names)}vars.txt")
    print(f"3. Run falsification: Use W_est_{len(feature_names)}vars.npy with DoWhy")
    print(f"4. Compare with NOTEARS/PC/GES results")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()