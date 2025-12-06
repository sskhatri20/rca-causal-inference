"""
Replace binary adjacency values with actual weights from edge list
"""
import pandas as pd
import numpy as np

# ===== CONFIGURATION =====
BINARY_ADJ_FILE = "adj.csv"      # Input: binary adjacency (68x68)
EDGE_LIST_FILE = "edges.csv"      # Input: edge list with weights
OUTPUT_ADJ_FILE = "dagma_adj_attack.csv"  # Output: weighted adjacency

# ===== CONVERT =====
print("="*70)
print("MERGING BINARY ADJACENCY + EDGE WEIGHTS")
print("="*70)

# Load binary adjacency matrix (has all 68 features)
print(f"\nLoading binary adjacency: {BINARY_ADJ_FILE}")
adj_binary = pd.read_csv(BINARY_ADJ_FILE, index_col=0)
print(f"✓ Loaded: {adj_binary.shape}")
print(f"  Edges (binary 1s): {(adj_binary.values > 0.5).sum()}")

# Load edge list with weights
print(f"\nLoading edge weights: {EDGE_LIST_FILE}")
edges = pd.read_csv(EDGE_LIST_FILE)
print(f"✓ Loaded: {len(edges)} edges with weights")

# Create weighted adjacency matrix (start with zeros)
adj_weighted = pd.DataFrame(
    np.zeros_like(adj_binary.values),
    index=adj_binary.index,
    columns=adj_binary.columns
)

# Fill in weights from edge list
edges_added = 0
edges_not_found = 0

for _, row in edges.iterrows():
    source = row['source']
    target = row['target']
    weight = row['weight']
    
    # Check if edge exists in binary adjacency
    if source in adj_weighted.index and target in adj_weighted.columns:
        adj_weighted.loc[source, target] = weight
        edges_added += 1
    else:
        edges_not_found += 1
        if edges_not_found <= 3:  # Show first 3
            print(f"  Warning: Edge {source} -> {target} not in binary adjacency")

print(f"\nMerging complete:")
print(f"  Edges added: {edges_added}")
print(f"  Edges not found: {edges_not_found}")

# Statistics
num_edges = (np.abs(adj_weighted.values) > 1e-6).sum()
max_weight = np.abs(adj_weighted.values).max()
mean_weight = np.abs(adj_weighted.values[np.abs(adj_weighted.values) > 1e-6]).mean()

print(f"\nWeighted adjacency matrix:")
print(f"  Shape: {adj_weighted.shape}")
print(f"  Non-zero edges: {num_edges}")
print(f"  Max |weight|: {max_weight:.4f}")
print(f"  Mean |weight|: {mean_weight:.4f}")

# Save
adj_weighted.to_csv(OUTPUT_ADJ_FILE)
print(f"\n✓ Saved: {OUTPUT_ADJ_FILE}")

print("\n" + "="*70)
print("✅ CONVERSION COMPLETE!")
print("="*70)