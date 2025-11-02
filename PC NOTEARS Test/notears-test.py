# This code works

# import numpy as np
# import pandas as pd
# from causalnex.structure.notears import from_numpy
# import matplotlib.pyplot as plt
# import networkx as nx

# # Generate synthetic data for testing
# np.random.seed(42)
# n_samples = 500
# n_features = 5

# # Create a simple synthetic dataset
# X = np.random.randn(n_samples, n_features)
# for i in range(n_features):
#     if i > 0:
#         X[:, i] += 0.5 * X[:, i-1]

# # Run NOTEARS via CausalNex
# sm = from_numpy(X, max_iter=100, h_tol=1e-8)

# print("Learned Structure:")
# print(sm.edges())

# # Visualize the graph
# plt.figure(figsize=(8, 6))
# pos = nx.spring_layout(sm, seed=42)
# nx.draw(sm, pos, with_labels=True, node_color='lightblue', 
#         node_size=1500, font_size=16, font_weight='bold', 
#         arrows=True, arrowsize=20, edge_color='gray', width=2)
# plt.title("NOTEARS Causal Graph (CausalNex)")
# plt.show()

# Attempt to verify the learned structure


import numpy as np
import pandas as pd
from causalnex.structure.notears import from_numpy
import matplotlib.pyplot as plt
import networkx as nx

# Create a KNOWN causal structure: X0 -> X1 -> X2, X0 -> X3
np.random.seed(42)
n_samples = 1000

# Generate data with KNOWN causal relationships
X0 = np.random.randn(n_samples)
X1 = 2 * X0 + np.random.randn(n_samples) * 0.5  # X0 causes X1
X2 = 1.5 * X1 + np.random.randn(n_samples) * 0.5  # X1 causes X2
X3 = -1 * X0 + np.random.randn(n_samples) * 0.5  # X0 causes X3
X4 = np.random.randn(n_samples)  # X4 is independent

X = np.column_stack([X0, X1, X2, X3, X4])

print("TRUE CAUSAL STRUCTURE:")
print("X0 -> X1 -> X2")
print("X0 -> X3")
print("X4 is independent")
print()

# Run NOTEARS
sm = from_numpy(X, max_iter=10000, h_tol=1e-8, w_threshold=0.3)

print("DISCOVERED EDGES by NOTEARS:")
for edge in sm.edges():
    print(f"  {edge[0]} -> {edge[1]}")
print()

# Check if discovered structure matches ground truth
expected_edges = [(0, 1), (1, 2), (0, 3)]
discovered_edges = list(sm.edges())

print("VERIFICATION:")
for expected in expected_edges:
    if expected in discovered_edges:
        print(f"✓ Found expected edge: {expected[0]} -> {expected[1]}")
    else:
        print(f"✗ Missing expected edge: {expected[0]} -> {expected[1]}")

# Check for false positives
false_positives = [e for e in discovered_edges if e not in expected_edges]
if false_positives:
    print(f"⚠ False positive edges: {false_positives}")
else:
    print("✓ No false positive edges")

# Visualize both graphs
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# True graph
G_true = nx.DiGraph()
G_true.add_edges_from([(0, 1), (1, 2), (0, 3)])
G_true.add_nodes_from([0, 1, 2, 3, 4])
pos_true = nx.spring_layout(G_true, seed=42)
ax1.set_title("TRUE Causal Structure", fontsize=14, fontweight='bold')
nx.draw(G_true, pos_true, ax=ax1, with_labels=True, node_color='lightgreen', 
        node_size=1500, font_size=16, font_weight='bold', 
        arrows=True, arrowsize=20, edge_color='green', width=2)

# Discovered graph
pos_discovered = nx.spring_layout(sm, seed=42)
ax2.set_title("DISCOVERED by NOTEARS", fontsize=14, fontweight='bold')
nx.draw(sm, pos_discovered, ax=ax2, with_labels=True, node_color='lightblue', 
        node_size=1500, font_size=16, font_weight='bold', 
        arrows=True, arrowsize=20, edge_color='blue', width=2)

plt.tight_layout()
plt.show()