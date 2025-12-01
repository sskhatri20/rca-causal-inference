"""
Compare DAGMA results with and without constraints
"""
import numpy as np
import pandas as pd
from pathlib import Path

# Load both adjacency matrices
W_constrained = np.load('../results/dagma_thursday/68vars/W_est_68vars.npy')
W_unconstrained = np.load('../results/dagma_no_constraints/68vars/W_est_68vars.npy')

# Load feature names
with open('../results/dagma_thursday/68vars/feature_names_68vars.txt') as f:
    feature_names = [line.strip() for line in f]

print("="*80)
print("DAGMA COMPARISON: WITH vs WITHOUT CONSTRAINTS")
print("="*80)

# Basic statistics
edges_constrained = np.sum(np.abs(W_constrained) > 1e-6)
edges_unconstrained = np.sum(np.abs(W_unconstrained) > 1e-6)

print(f"\n📊 EDGE COUNTS:")
print(f"  With constraints:    {edges_constrained:3d} edges")
print(f"  Without constraints: {edges_unconstrained:3d} edges")
print(f"  Difference:          {edges_unconstrained - edges_constrained:+3d} edges ({(edges_unconstrained - edges_constrained)/edges_constrained*100:+.1f}%)")

# Weight statistics
print(f"\n📊 WEIGHT STATISTICS:")
print(f"  {'':25s} | Constrained | Unconstrained")
print(f"  {'-'*25} | {'-'*11} | {'-'*13}")
print(f"  {'Max absolute weight':25s} | {np.max(np.abs(W_constrained)):11.4f} | {np.max(np.abs(W_unconstrained)):13.4f}")
print(f"  {'Mean non-zero weight':25s} | {np.mean(np.abs(W_constrained[np.abs(W_constrained) > 1e-6])):11.4f} | {np.mean(np.abs(W_unconstrained[np.abs(W_unconstrained) > 1e-6])):13.4f}")
print(f"  {'Sparsity':25s} | {(1 - edges_constrained/(68**2))*100:10.2f}% | {(1 - edges_unconstrained/(68**2))*100:12.2f}%")

# Edge agreement analysis
both_present = np.sum((np.abs(W_constrained) > 1e-6) & (np.abs(W_unconstrained) > 1e-6))
only_constrained = np.sum((np.abs(W_constrained) > 1e-6) & (np.abs(W_unconstrained) <= 1e-6))
only_unconstrained = np.sum((np.abs(W_constrained) <= 1e-6) & (np.abs(W_unconstrained) > 1e-6))

print(f"\n📊 EDGE AGREEMENT:")
print(f"  Edges in both:              {both_present:3d} ({both_present/edges_constrained*100:.1f}% of constrained)")
print(f"  Only in constrained:        {only_constrained:3d}")
print(f"  Only in unconstrained:      {only_unconstrained:3d}")
print(f"  Agreement rate:             {both_present/max(edges_constrained, edges_unconstrained)*100:.1f}%")

# Find edges removed by constraints
print(f"\n🚫 EDGES ADDED BY REMOVING CONSTRAINTS (top 10 by weight):")
added_edges = []
for i in range(68):
    for j in range(68):
        if abs(W_constrained[i, j]) <= 1e-6 and abs(W_unconstrained[i, j]) > 1e-6:
            added_edges.append((feature_names[i], feature_names[j], W_unconstrained[i, j]))

added_edges.sort(key=lambda x: abs(x[2]), reverse=True)
for parent, child, weight in added_edges[:10]:
    print(f"  {parent:40s} → {child:40s} | {weight:8.4f}")

# Find edges removed when adding constraints
print(f"\n✂️  EDGES REMOVED BY ADDING CONSTRAINTS (top 10 by weight):")
removed_edges = []
for i in range(68):
    for j in range(68):
        if abs(W_constrained[i, j]) > 1e-6 and abs(W_unconstrained[i, j]) <= 1e-6:
            removed_edges.append((feature_names[i], feature_names[j], W_constrained[i, j]))

removed_edges.sort(key=lambda x: abs(x[2]), reverse=True)
for parent, child, weight in removed_edges[:10]:
    print(f"  {parent:40s} → {child:40s} | {weight:8.4f}")

# Weight correlation for shared edges
shared_weights_constrained = []
shared_weights_unconstrained = []
for i in range(68):
    for j in range(68):
        if abs(W_constrained[i, j]) > 1e-6 and abs(W_unconstrained[i, j]) > 1e-6:
            shared_weights_constrained.append(W_constrained[i, j])
            shared_weights_unconstrained.append(W_unconstrained[i, j])

if len(shared_weights_constrained) > 0:
    correlation = np.corrcoef(shared_weights_constrained, shared_weights_unconstrained)[0, 1]
    print(f"\n📊 WEIGHT CORRELATION (for shared edges):")
    print(f"  Pearson correlation: {correlation:.4f}")
    print(f"  Interpretation: {'Very similar weights' if correlation > 0.9 else 'Moderately similar' if correlation > 0.7 else 'Different weights'}")

print(f"\n{'='*80}")
print("RECOMMENDATION")
print(f"{'='*80}")

# Decision logic
if edges_unconstrained < edges_constrained * 1.2:
    print("✓ Constraints had MINIMAL impact (<20% edge reduction)")
    print("  → Recommend: Use UNCONSTRAINED version (more complete causal discovery)")
elif edges_unconstrained > edges_constrained * 2:
    print("✓ Constraints had MAJOR impact (>100% edge reduction)")
    print("  → Recommend: Use CONSTRAINED version (more interpretable)")
else:
    print("✓ Constraints had MODERATE impact (20-100% edge reduction)")
    print("  → Recommend: Use CONSTRAINED version for main analysis")
    print("  → Include unconstrained in 'ablation study' section")

print(f"\n💡 For your report:")
print(f"  - Main analysis: Use constrained version ({edges_constrained} edges)")
print(f"  - Comparison section: Show both and discuss {only_unconstrained} edges added without constraints")
print(f"  - Emphasize: Constraints based on domain knowledge improve interpretability")

print(f"\n{'='*80}\n")