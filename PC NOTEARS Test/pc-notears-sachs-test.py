import numpy as np
import pandas as pd
from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.cit import fisherz, chisq, gsq, kci
from causalnex.structure.notears import from_numpy
import matplotlib.pyplot as plt
import networkx as nx

# Load the real Sachs dataset
print("Loading Sachs dataset...")
data = pd.read_csv('sachs_data.csv')

print(f"Dataset shape: {data.shape}")
print(f"Variables: {list(data.columns)}\n")
print("="*70 + "\n")

# Known true edges in Sachs dataset (from literature)
# Source: Sachs et al. (2005) Science
true_edges = [
    ('PKC', 'Raf'), ('PKC', 'Mek'), ('PKC', 'PKA'), ('PKC', 'P38'), ('PKC', 'Jnk'),
    ('PKA', 'Raf'), ('PKA', 'Mek'), ('PKA', 'Erk'), ('PKA', 'Akt'), ('PKA', 'Jnk'), ('PKA', 'P38'),
    ('Raf', 'Mek'),
    ('Mek', 'Erk'),
    ('Plcg', 'PIP2'), ('Plcg', 'PIP3'),
    ('PIP2', 'PIP3'),
    ('PIP3', 'Akt')
]

print(f"Known true edges from literature: {len(true_edges)} edges")
print("True causal relationships:")
for edge in true_edges:
    print(f"  {edge[0]} -> {edge[1]}")
print("\n" + "="*70 + "\n")

# ========== RUN PC ALGORITHM ==========
print("RUNNING PC ALGORITHM (Constraint-Based)...")
print("-" * 70)

# cg = pc(data.values, alpha=0.05, indep_test=fisherz)
# cg = pc(data.values, alpha=0.05, indep_test=chisq)
# cg = pc(data.values, alpha=0.05, indep_test=gsq)
cg = pc(data.values, alpha=0.05, indep_test=kci)
pc_graph = cg.G.graph

# Count edges (undirected, so divide by 2)
pc_edge_count = np.sum(pc_graph != 0) // 2
print(f"PC discovered {pc_edge_count} undirected edges\n")

# Extract PC edges
pc_edges = []
for i in range(pc_graph.shape[0]):
    for j in range(i+1, pc_graph.shape[1]):
        if pc_graph[i, j] != 0:
            pc_edges.append((data.columns[i], data.columns[j]))

print("PC Edges (undirected):")
for i, edge in enumerate(pc_edges, 1):
    print(f"  {i}. {edge[0]} -- {edge[1]}")

print("\n" + "="*70 + "\n")

# # ========== RUN NOTEARS ALGORITHM ==========
# print("RUNNING NOTEARS ALGORITHM (Score-Based)...")
# print("-" * 70)

# # Try different thresholds to get reasonable sparsity
# sm = from_numpy(data.values, max_iter=100, h_tol=1e-8, w_threshold=0.2)

# notears_edge_count = len(sm.edges())
# print(f"NOTEARS discovered {notears_edge_count} directed edges\n")

# # Extract NOTEARS edges with variable names
# notears_edges = []
# for edge in sm.edges():
#     source = data.columns[edge[0]]
#     target = data.columns[edge[1]]
#     notears_edges.append((source, target))

# print("NOTEARS Edges (directed):")
# for i, edge in enumerate(notears_edges, 1):
#     print(f"  {i}. {edge[0]} -> {edge[1]}")

# print("\n" + "="*70 + "\n")

# ========== EVALUATION ==========
print("EVALUATION: Comparing with Ground Truth")
print("="*70)

# For PC: check if undirected version of true edge exists
pc_correct = 0
for true_edge in true_edges:
    # Check both directions since PC is undirected
    if true_edge in pc_edges or (true_edge[1], true_edge[0]) in pc_edges:
        pc_correct += 1

# # For NOTEARS: check if directed edge exists
# notears_correct = 0
# for true_edge in true_edges:
#     if true_edge in notears_edges:
#         notears_correct += 1

print(f"\nPC Algorithm:")
print(f"  True positives: {pc_correct}/{len(true_edges)}")
print(f"  Precision: {pc_correct/len(pc_edges):.2%}" if pc_edges else "  Precision: N/A (no edges found)")
print(f"  Recall: {pc_correct/len(true_edges):.2%}")

# print(f"\nNOTEARS Algorithm:")
# print(f"  True positives: {notears_correct}/{len(true_edges)}")
# print(f"  Precision: {notears_correct/len(notears_edges):.2%}" if notears_edges else "  Precision: N/A (no edges found)")
# print(f"  Recall: {notears_correct/len(true_edges):.2%}")

print("\n" + "="*70 + "\n")

# ========== VISUALIZE BOTH RESULTS ==========
print("Generating visualizations...")

fig = plt.figure(figsize=(20, 6))

# Create node positions that will be shared across all graphs
all_nodes = list(data.columns)
pos_layout = nx.circular_layout(range(len(all_nodes)))
pos = {i: pos_layout[i] for i in range(len(all_nodes))}

# 1. Ground Truth Graph
ax1 = plt.subplot(131)
G_true = nx.DiGraph()
for i, node in enumerate(all_nodes):
    G_true.add_node(i)
for edge in true_edges:
    source_idx = list(data.columns).index(edge[0])
    target_idx = list(data.columns).index(edge[1])
    G_true.add_edge(source_idx, target_idx)

labels = {i: all_nodes[i] for i in range(len(all_nodes))}
ax1.set_title("Ground Truth (Literature)", fontsize=14, fontweight='bold')
nx.draw(G_true, pos, ax=ax1, labels=labels, node_color='lightgreen', 
        node_size=1500, font_size=9, font_weight='bold', 
        arrows=True, arrowsize=10, edge_color='green', width=1.5, 
        connectionstyle='arc3,rad=0.1')

# 2. PC Graph
ax2 = plt.subplot(132)
G_pc = nx.Graph()
for i, node in enumerate(all_nodes):
    G_pc.add_node(i)
for i in range(pc_graph.shape[0]):
    for j in range(i+1, pc_graph.shape[1]):
        if pc_graph[i, j] != 0:
            G_pc.add_edge(i, j)

ax2.set_title(f"PC Algorithm ({pc_edge_count} edges)", fontsize=14, fontweight='bold')
nx.draw(G_pc, pos, ax=ax2, labels=labels, node_color='lightcoral', 
        node_size=1500, font_size=9, font_weight='bold', 
        edge_color='red', width=1.5)

# # 3. NOTEARS Graph
# ax3 = plt.subplot(133)
# G_notears = nx.DiGraph()
# for i, node in enumerate(all_nodes):
#     G_notears.add_node(i)
# for edge in sm.edges():
#     G_notears.add_edge(edge[0], edge[1])

# ax3.set_title(f"NOTEARS Algorithm ({notears_edge_count} edges)", fontsize=14, fontweight='bold')
# nx.draw(G_notears, pos, ax=ax3, labels=labels, node_color='lightblue', 
#         node_size=1500, font_size=9, font_weight='bold', 
#         arrows=True, arrowsize=10, edge_color='blue', width=1.5,
#         connectionstyle='arc3,rad=0.1')

plt.tight_layout()
plt.savefig('sachs_comparison.png', dpi=300, bbox_inches='tight')
print("Saved visualization to: sachs_comparison.png")
plt.show()

# print("\n" + "="*70)
# print("SUMMARY")
# print("="*70)
# print(f"Ground Truth:  {len(true_edges)} directed edges")
# print(f"PC Algorithm:  {pc_edge_count} undirected edges | Recall: {pc_correct/len(true_edges):.1%}")
# print(f"NOTEARS:       {notears_edge_count} directed edges | Recall: {notears_correct/len(true_edges):.1%}")
# print("\nKey Observations:")
# print("- PC finds skeleton (undirected) but not direction")
# print("- NOTEARS finds directed edges but may miss some or add false positives")
# print("- Both algorithms have different strengths depending on data characteristics")
# print("="*70)

# # Run NOTEARS without thresholding first to see all weights
# sm_raw = from_numpy(data.values, max_iter=100, h_tol=1e-8, w_threshold=0.0)

# # Get the weight matrix
# import numpy as np
# W = np.array([[sm_raw.get_edge_data(i, j)['weight'] if sm_raw.has_edge(i, j) else 0 
#                for j in range(len(data.columns))] 
#               for i in range(len(data.columns))])

# print("Edge weight distribution:")
# non_zero_weights = W[W != 0]
# if len(non_zero_weights) > 0:
#     print(f"Min: {np.min(np.abs(non_zero_weights)):.4f}")
#     print(f"Max: {np.max(np.abs(non_zero_weights)):.4f}")
#     print(f"Mean: {np.mean(np.abs(non_zero_weights)):.4f}")
#     print(f"Median: {np.median(np.abs(non_zero_weights)):.4f}")
    
#     # Show percentiles to find good threshold
#     percentiles = [25, 50, 75, 90, 95]
#     print("\nWeight percentiles:")
#     for p in percentiles:
#         val = np.percentile(np.abs(non_zero_weights), p)
#         print(f"  {p}th percentile: {val:.4f}")

# # Now try with different thresholds
# for threshold in [0.0, 0.05, 0.1, 0.15, 0.2]:
#     sm = from_numpy(data.values, max_iter=100, h_tol=1e-8, w_threshold=threshold)
    
#     notears_edges = [(data.columns[e[0]], data.columns[e[1]]) for e in sm.edges()]
#     notears_correct = sum(1 for te in true_edges if te in notears_edges)
    
#     print(f"\nThreshold={threshold}: {len(notears_edges)} edges, " + 
#           f"Recall={notears_correct/len(true_edges):.1%}, " + 
#           f"Precision={notears_correct/len(notears_edges):.1%}" if len(notears_edges) > 0 else f"Precision=N/A")