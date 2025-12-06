"""
Convert DAGMA .npy adjacency matrix to CSV format
"""
import numpy as np
import pandas as pd
from pathlib import Path

# ===== CONFIGURATION =====
# Input files (DAGMA results for normal traffic)
NPY_FILE = "W_est_68vars_falsify.npy"  # Your .npy file path
FEATURE_NAMES_FILE = "../normal/dagma_no_constraints/feature_names_68vars.txt"  # Feature names

# Output file
OUTPUT_CSV = "dagma_adj_normal.csv"

# Edge weight threshold (edges below this are set to 0)
WEIGHT_THRESHOLD = 1e-6

# ===== CONVERT =====
print("="*70)
print("CONVERTING DAGMA .NPY TO CSV")
print("="*70)

# Load adjacency matrix
print(f"\nLoading: {NPY_FILE}")
W_est = np.load(NPY_FILE)
print(f"✓ Loaded matrix: {W_est.shape}")

# Load feature names
print(f"\nLoading: {FEATURE_NAMES_FILE}")
with open(FEATURE_NAMES_FILE) as f:
    feature_names = [line.strip() for line in f]
print(f"✓ Loaded {len(feature_names)} feature names")

# Apply threshold (optional - removes very small weights)
W_clean = W_est.copy()
W_clean[np.abs(W_clean) < WEIGHT_THRESHOLD] = 0

# Count edges
num_edges_original = np.sum(np.abs(W_est) > WEIGHT_THRESHOLD)
num_edges_clean = np.sum(np.abs(W_clean) > WEIGHT_THRESHOLD)

print(f"\nEdge statistics:")
print(f"  Original edges (threshold={WEIGHT_THRESHOLD}): {num_edges_original}")
print(f"  After cleaning: {num_edges_clean}")

# Convert to pandas DataFrame
adj_df = pd.DataFrame(
    W_clean,
    index=feature_names,
    columns=feature_names
)

# Save to CSV
output_path = Path(OUTPUT_CSV)
output_path.parent.mkdir(parents=True, exist_ok=True)
adj_df.to_csv(output_path)

print(f"\n✓ Saved adjacency CSV: {output_path}")
print(f"  Shape: {adj_df.shape}")
print(f"  Non-zero edges: {num_edges_clean}")

print("\n" + "="*70)
print("✅ CONVERSION COMPLETE!")
print("="*70)