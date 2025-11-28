"""
Convert DAGMA output to NOTEARS/CausalNex format for falsification
====================================================================

This script bridges DAGMA output with your existing falsification pipeline.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import networkx as nx

# Try to import CausalNex (for compatibility with your existing code)
try:
    from causalnex.structure import StructureModel
    HAS_CAUSALNEX = True
except ImportError:
    HAS_CAUSALNEX = False
    print("Warning: CausalNex not installed. Some conversions unavailable.")


def dagma_to_structuremodel(W_est, feature_names):
    """
    Convert DAGMA adjacency matrix to CausalNex StructureModel
    
    Parameters
    ----------
    W_est : np.ndarray
        DAGMA adjacency matrix
    feature_names : list
        Feature names
    
    Returns
    -------
    StructureModel
        CausalNex StructureModel object (compatible with your falsification code)
    """
    if not HAS_CAUSALNEX:
        raise ImportError("CausalNex required. Install with: pip install causalnex")
    
    sm = StructureModel()
    
    # Add edges from adjacency matrix
    for i, parent in enumerate(feature_names):
        for j, child in enumerate(feature_names):
            if abs(W_est[i, j]) > 1e-6:
                sm.add_edge(parent, child, weight=W_est[i, j])
    
    print(f"✓ Created StructureModel with {sm.number_of_nodes()} nodes, {sm.number_of_edges()} edges")
    
    # Verify it's a DAG
    if not nx.is_directed_acyclic_graph(sm):
        print("⚠️  WARNING: Graph contains cycles!")
    
    return sm


def dagma_to_edgelist_df(W_est, feature_names):
    """
    Convert DAGMA output to pandas DataFrame edge list
    
    Returns
    -------
    DataFrame with columns: ['source', 'target', 'weight']
    """
    edges = []
    
    for i, parent in enumerate(feature_names):
        for j, child in enumerate(feature_names):
            if abs(W_est[i, j]) > 1e-6:
                edges.append({
                    'source': parent,
                    'target': child,
                    'weight': W_est[i, j]
                })
    
    return pd.DataFrame(edges)


def load_dagma_results(output_dir, num_vars):
    """
    Load DAGMA results from output directory
    
    Parameters
    ----------
    output_dir : str
        Directory containing DAGMA results
    num_vars : int
        Number of variables (15, 20, 40, 68)
    
    Returns
    -------
    W_est : np.ndarray
        Adjacency matrix
    feature_names : list
        Feature names
    """
    output_dir = Path(output_dir)
    
    # Load adjacency matrix
    W_path = output_dir / f"W_est_{num_vars}vars.npy"
    W_est = np.load(W_path)
    print(f"✓ Loaded adjacency matrix: {W_est.shape}")
    
    # Load feature names
    names_path = output_dir / f"feature_names_{num_vars}vars.txt"
    with open(names_path) as f:
        feature_names = [line.strip() for line in f]
    print(f"✓ Loaded {len(feature_names)} feature names")
    
    return W_est, feature_names


def convert_for_falsification(dagma_output_dir, num_vars, output_path):
    """
    Convert DAGMA output to format compatible with 520project_falsify.py
    
    Parameters
    ----------
    dagma_output_dir : str
        Directory with DAGMA results
    num_vars : int
        Number of variables
    output_path : str
        Where to save converted StructureModel
    """
    print("="*80)
    print("CONVERTING DAGMA OUTPUT FOR FALSIFICATION")
    print("="*80)
    
    # Load DAGMA results
    W_est, feature_names = load_dagma_results(dagma_output_dir, num_vars)
    
    # Convert to StructureModel
    sm = dagma_to_structuremodel(W_est, feature_names)
    
    # Save in pickle format (compatible with CausalNex)
    import pickle
    with open(output_path, 'wb') as f:
        pickle.dump(sm, f)
    
    print(f"✓ Saved StructureModel to: {output_path}")
    print(f"\nYou can now use this in your falsification script:")
    print(f"```python")
    print(f"import pickle")
    print(f"with open('{output_path}', 'rb') as f:")
    print(f"    sm = pickle.load(f)")
    print(f"# Then use sm with DoWhy as usual")
    print(f"```")
    
    return sm


def compare_with_notears(dagma_W, notears_W, feature_names):
    """
    Compare DAGMA and NOTEARS results
    
    Parameters
    ----------
    dagma_W : np.ndarray
        DAGMA adjacency matrix
    notears_W : np.ndarray
        NOTEARS adjacency matrix
    feature_names : list
        Feature names
    
    Returns
    -------
    dict
        Comparison metrics
    """
    print("\n" + "="*80)
    print("COMPARING DAGMA vs NOTEARS")
    print("="*80)
    
    # Edge agreement
    dagma_edges = set()
    notears_edges = set()
    
    for i in range(len(feature_names)):
        for j in range(len(feature_names)):
            if abs(dagma_W[i, j]) > 1e-6:
                dagma_edges.add((i, j))
            if abs(notears_W[i, j]) > 1e-6:
                notears_edges.add((i, j))
    
    common_edges = dagma_edges & notears_edges
    only_dagma = dagma_edges - notears_edges
    only_notears = notears_edges - dagma_edges
    
    print(f"\nEdge Statistics:")
    print(f"  DAGMA edges: {len(dagma_edges)}")
    print(f"  NOTEARS edges: {len(notears_edges)}")
    print(f"  Common edges: {len(common_edges)}")
    print(f"  Only in DAGMA: {len(only_dagma)}")
    print(f"  Only in NOTEARS: {len(only_notears)}")
    
    # Agreement rate
    total_possible = len(dagma_edges) + len(notears_edges) - len(common_edges)
    agreement = len(common_edges) / total_possible if total_possible > 0 else 0
    print(f"  Agreement rate: {agreement:.2%}")
    
    # Show differences
    if only_dagma:
        print(f"\nEdges only in DAGMA ({len(only_dagma)}):")
        for i, j in list(only_dagma)[:10]:
            print(f"  {feature_names[i]} → {feature_names[j]} (weight: {dagma_W[i,j]:.4f})")
        if len(only_dagma) > 10:
            print(f"  ... and {len(only_dagma) - 10} more")
    
    if only_notears:
        print(f"\nEdges only in NOTEARS ({len(only_notears)}):")
        for i, j in list(only_notears)[:10]:
            print(f"  {feature_names[i]} → {feature_names[j]} (weight: {notears_W[i,j]:.4f})")
        if len(only_notears) > 10:
            print(f"  ... and {len(only_notears) - 10} more")
    
    return {
        'dagma_edges': len(dagma_edges),
        'notears_edges': len(notears_edges),
        'common_edges': len(common_edges),
        'agreement_rate': agreement
    }


def print_constraint_impact(W_est_unconstrained, W_est_constrained, 
                           feature_names, constraints):
    """
    Show how constraints affected the learned graph
    
    Parameters
    ----------
    W_est_unconstrained : np.ndarray
        DAGMA result WITHOUT constraints
    W_est_constrained : np.ndarray
        DAGMA result WITH constraints
    feature_names : list
        Feature names
    constraints : CICIDSConstraints
        Constraint object
    """
    print("\n" + "="*80)
    print("CONSTRAINT IMPACT ANALYSIS")
    print("="*80)
    
    # Edges that were removed by constraints
    removed_edges = []
    for i in range(len(feature_names)):
        for j in range(len(feature_names)):
            if abs(W_est_unconstrained[i, j]) > 1e-6 and abs(W_est_constrained[i, j]) < 1e-6:
                removed_edges.append((i, j, W_est_unconstrained[i, j]))
    
    # Edges that were added (softly) by constraints
    added_edges = []
    for i in range(len(feature_names)):
        for j in range(len(feature_names)):
            if abs(W_est_unconstrained[i, j]) < 1e-6 and abs(W_est_constrained[i, j]) > 1e-6:
                added_edges.append((i, j, W_est_constrained[i, j]))
    
    print(f"\nEdges removed by constraints: {len(removed_edges)}")
    for i, j, weight in removed_edges[:10]:
        print(f"  {feature_names[i]} ✗→ {feature_names[j]} (was {weight:.4f})")
    
    print(f"\nEdges added by constraints: {len(added_edges)}")
    for i, j, weight in added_edges[:10]:
        print(f"  {feature_names[i]} → {feature_names[j]} (now {weight:.4f})")
    
    print(f"\nTotal impact: {len(removed_edges) + len(added_edges)} edges changed")


# Example usage
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Convert DAGMA output for falsification")
    parser.add_argument("--dagma-dir", default="results/dagma_thursday",
                       help="Directory with DAGMA results")
    parser.add_argument("--num-vars", type=int, default=68,
                       help="Number of variables (15, 20, 40, 68)")
    parser.add_argument("--output", default="results/dagma_structuremodel.pkl",
                       help="Output path for StructureModel")
    
    args = parser.parse_args()
    
    # Convert
    sm = convert_for_falsification(args.dagma_dir, args.num_vars, args.output)
    
    # Also save edge list
    W_est, feature_names = load_dagma_results(args.dagma_dir, args.num_vars)
    edge_df = dagma_to_edgelist_df(W_est, feature_names)
    edge_csv_path = Path(args.output).parent / f"dagma_edges_{args.num_vars}vars.csv"
    edge_df.to_csv(edge_csv_path, index=False)
    print(f"✓ Saved edge list CSV to: {edge_csv_path}")