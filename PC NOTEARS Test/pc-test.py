# import numpy as np
# import pandas as pd
# from causallearn.search.ConstraintBased.PC import pc
# from causallearn.utils.cit import fisherz  # For continuous data
# from causallearn.utils.GraphUtils import GraphUtils
# import matplotlib.pyplot as plt
# import io

# # --- 1. Generate a simple synthetic dataset ---
# # Ground Truth Graph: X1 -> X2 and X1 -> X3 (a "fork" structure)
# print("Generating synthetic data...")
# np.random.seed(42)
# n_samples = 2000
# X1 = np.random.randn(n_samples)
# X2 = 0.8 * X1 + np.random.randn(n_samples) * 0.5
# X3 = 0.6 * X1 + np.random.randn(n_samples) * 0.5
# X4 = np.random.randn(n_samples) # An independent (exogenous) variable

# # Combine into a pandas DataFrame
# data = pd.DataFrame({'X1': X1, 'X2': X2, 'X3': X3, 'X4': X4})

# # --- 2. Run the PC Algorithm ---
# # The PC algorithm is "constraint-based." It starts with a fully connected
# # graph and removes edges based on conditional independence tests.
# print("Running the PC algorithm...")
# cg = pc(
#     data=data.to_numpy(),
#     alpha=0.05,  # Significance level for independence tests
#     indep_test=fisherz  # The conditional independence test for continuous data
# )

# # --- 3. Print and Visualize the Results ---
# # The output is a CausalGraph object. We can get the graph edges from it.
# print("\nDiscovered Causal Graph Edges:")
# print(cg.G)

# # Visualize the graph
# # print("\nVisualizing the discovered graph...")
# # pydot_graph = GraphUtils.to_pydot(cg.G, labels=data.columns)
# # plt.figure(figsize=(5, 4))
# # plt.title("PC Algorithm Output")
# # plt.imshow(plt.imread(io.BytesIO(pydot_graph.create_png())))
# # plt.axis('off')
# # plt.show()
# print("\nVisualizing the discovered graph...")

import numpy as np
import pandas as pd
from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.cit import fisherz
# New imports for visualization
import networkx as nx
import matplotlib.pyplot as plt

# --- 1. Generate a simple synthetic dataset ---
print("Generating synthetic data...")
np.random.seed(42)
n_samples = 2000
X1 = np.random.randn(n_samples)
X4 = np.random.randn(n_samples)
X2 = 0.8 * X4 + np.random.randn(n_samples) * 0.5
X3 = 0.6 * X1 + np.random.randn(n_samples) * 0.5

data = pd.DataFrame({'X1': X1, 'X2': X2, 'X3': X3, 'X4': X4})
labels = data.columns

# --- 2. Run the PC Algorithm ---
print("Running the PC algorithm...")
cg = pc(data=data.to_numpy(), alpha=0.05, indep_test=fisherz)

# --- 3. NEW VISUALIZATION SECTION ---
print("\nDiscovered Causal Graph Edges:")
print(cg.G)

# Create a new directed graph
G = nx.DiGraph()

# Add nodes and edges from the Causal-Learn graph object
G.add_nodes_from([str(node) for node in cg.G.nodes])
G.add_edges_from([(str(edge.node1), str(edge.node2)) for edge in cg.G.get_graph_edges()])

# Relabel nodes to match your data column names (e.g., 'X1', 'X2')
# The nodes in cg.G are objects, so we map their string representation to the labels
mapping = {str(node): labels[int(str(node).replace('X',''))-1] for node in G.nodes}
G = nx.relabel_nodes(G, mapping)

# Draw the graph
print("\nVisualizing the discovered graph with NetworkX...")
plt.figure(figsize=(6, 5))
pos = nx.circular_layout(G) # You can try other layouts like nx.spring_layout(G)
nx.draw(G, pos, with_labels=True, node_size=2000, node_color='skyblue', font_size=12, font_weight='bold', arrows=True, arrowsize=20)
plt.title("PC Algorithm Output (Visualized with NetworkX)")
plt.show()