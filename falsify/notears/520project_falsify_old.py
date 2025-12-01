import numpy as np
import pandas as pd
import networkx as nx
import matplotlib as mplt
import matplotlib.pyplot as plt
plt.ioff()  # Turn off interactive mode
mplt.use('Agg')  # Use non-interactive backend
from sklearn.ensemble import GradientBoostingRegressor
from dowhy.gcm.falsify import FalsifyConst, falsify_graph, plot_local_insights, run_validations, apply_suggestions
from dowhy.gcm.independence_test.generalised_cov_measure import generalised_cov_based
from dowhy.gcm.util import plot
from dowhy.gcm.util.general import set_random_seed
from dowhy.gcm.ml import SklearnRegressionModel
import warnings
warnings.filterwarnings('ignore')

def save_current_figure(filename):
    """Save current matplotlib figure and close it"""
    if plt.get_fignums():
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved: {filename}")

def save_plot(filename, description="plot"):
    """Save current matplotlib figure and close it"""
    if plt.get_fignums():
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved {description}: {filename}")


print("✓ Libraries imported (exact imports from DoWhy docs)")

print("\n" + "="*70)
print("LOADING DATA AND NOTEARS GRAPH")
print("="*70)

# Load data
data = pd.read_parquet('data/curated/CICIDS2017_continuous.parquet')
data = data.drop(columns=['label_text'], errors='ignore')
data = data.select_dtypes(include=['number'])

# Load adjacency matrix
adj_matrix = pd.read_csv('falsify/notears_adj.csv', index_col=0)

# Keep only variables in graph
graph_vars = list(adj_matrix.columns)
data = data[graph_vars]
data = data.fillna(data.mean())

# Optional: Set to None to use all data, or a number to sample
MAX_SAMPLES = None  # Change this to use all data
# MAX_SAMPLES = 50000  # Or keep this for faster testing
n_perm = 15  # Number of permutations for falsification tests

if MAX_SAMPLES and len(data) > MAX_SAMPLES:
    data = data.sample(n=MAX_SAMPLES, random_state=42)
    print(f"✓ Sampled {MAX_SAMPLES:,} rows for faster computation")
else:
    print(f"✓ Using full dataset: {len(data):,} rows")

print(f"✓ Data shape: {data.shape}")
print(f"✓ Adjacency matrix shape: {adj_matrix.shape}")

# Create NetworkX graph from adjacency matrix
G = nx.DiGraph()
for node in adj_matrix.columns:
    G.add_node(node)

for i, source in enumerate(adj_matrix.columns):
    for j, target in enumerate(adj_matrix.columns):
        if adj_matrix.iloc[i, j] == 1:
            G.add_edge(source, target)

print(f"✓ Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

# ========== CYCLE DETECTION AND VERIFICATION ==========
print("\n" + "="*70)
print("DAG VERIFICATION - DETAILED ANALYSIS")
print("="*70)

# Test 1: Is it a DAG?
is_dag = nx.is_directed_acyclic_graph(G)
print(f"\n1. Is this graph a DAG? {is_dag}")

if is_dag:
    print("   ✅ Graph is a valid DAG - no cycles found!")
    print("   You can proceed with DoWhy falsification.")
else:
    print("   ❌ Graph is NOT a DAG - contains cycles!")
    print("   Finding cycles...\n")

    # Test 2: Find all cycles
    print("2. Finding cycles in the graph:")
    print("-" * 70)

    try:
        # Find one cycle at a time
        G_temp = G.copy()
        cycle_count = 0
        all_cycles = []

        while True:
            try:
                # Find a cycle
                cycle = nx.find_cycle(G_temp, orientation='original')
                cycle_count += 1
                all_cycles.append(cycle)

                # Print the cycle
                print(f"\nCycle #{cycle_count}:")
                cycle_nodes = [edge[0] for edge in cycle] + [cycle[-1][1]]
                print(f"   Path: {' -> '.join(cycle_nodes)}")

                # Show individual edges
                for edge in cycle:
                    print(f"      {edge[0]} -> {edge[1]}")

                # Remove one edge from this cycle to find other cycles
                G_temp.remove_edge(cycle[0][0], cycle[0][1])

                # Stop after finding 10 cycles (to avoid infinite loop)
                if cycle_count >= 10:
                    print("\n   (Showing first 10 cycles only...)")
                    break

            except nx.NetworkXNoCycle:
                # No more cycles found
                break

        print(f"\n   Total cycles found: {cycle_count}")

    except Exception as e:
        print(f"   Error finding cycles: {e}")

    # Test 3: Show strongly connected components (groups of nodes with cycles)
    print("\n3. Strongly Connected Components (SCCs):")
    print("-" * 70)
    sccs = list(nx.strongly_connected_components(G))

    # SCCs with more than 1 node indicate cycles
    cycle_sccs = [scc for scc in sccs if len(scc) > 1]

    if cycle_sccs:
        print(f"   Found {len(cycle_sccs)} component(s) with cycles:\n")
        for i, scc in enumerate(cycle_sccs, 1):
            print(f"   Component #{i}: {len(scc)} nodes")
            print(f"      Nodes: {', '.join(sorted(scc))}")
    else:
        print("   No strongly connected components (this shouldn't happen if cycles exist)")

    # Test 4: Count self-loops (node pointing to itself)
    print("\n4. Self-loops (nodes with edges to themselves):")
    print("-" * 70)
    self_loops = list(nx.selfloop_edges(G))

    if self_loops:
        print(f"   Found {len(self_loops)} self-loop(s):")
        for node, _ in self_loops:
            print(f"      {node} -> {node}")
    else:
        print("   No self-loops found")

    # # Test 5: Topological sort (will fail if cycles exist)
    # print("\n5. Topological Sort Test:")
    # print("-" * 70)
    # try:
    #     topo_order = list(nx.topological_sort(G))
    #     print("   ✅ Topological sort succeeded (no cycles)")
    #     print(f"   Order: {' -> '.join(topo_order[:10])}" + (" ..." if len(topo_order) > 10 else ""))
    # except nx.NetworkXError as e:
    #     print(f"   ❌ Topological sort failed: {e}")
    #     print("   This confirms the graph has cycles")

# Test 6: Visualize problematic edges
if not is_dag and 'all_cycles' in locals() and all_cycles:
    print("\n6. Visualizing cycles:")
    print("-" * 70)

    # Create visualization highlighting cycle edges
    plt.figure(figsize=(14, 10))
    pos = nx.spring_layout(G, k=2, iterations=50, seed=42)

    # Draw normal edges
    nx.draw_networkx_nodes(G, pos, node_color='lightblue', node_size=1500)
    nx.draw_networkx_labels(G, pos, font_size=8, font_weight='bold')
    nx.draw_networkx_edges(G, pos, edge_color='gray', width=1,
                           arrows=True, arrowsize=10, alpha=0.3)

    # Highlight cycle edges in RED
    cycle_edges = []
    for cycle in all_cycles[:5]:  # Show first 5 cycles
        for edge in cycle:
            cycle_edges.append((edge[0], edge[1]))

    nx.draw_networkx_edges(G, pos, edgelist=cycle_edges,
                           edge_color='red', width=3, arrows=True,
                           arrowsize=15, connectionstyle='arc3,rad=0.1')

    plt.title(f"Graph with Cycles Highlighted in RED\n({len(cycle_edges)} problematic edges shown)",
              fontsize=14, fontweight='bold', color='red')
    plt.axis('off')
    plt.tight_layout()
    # Then replace all plt.show() with:
    save_plot('output_cycles_visualization.png', 'cycles visualization')
    print(f"   Red edges are part of cycles")

print("\n" + "="*70)
print("VERIFICATION COMPLETE")
print("="*70)

if is_dag:
    print("\n✅ Your graph IS a valid DAG!")
    print("   You can proceed with DoWhy falsification.")
else:
    print("\n❌ Your graph is NOT a DAG!")
    print("\nRecommendations:")
    print("   1. Re-run NOTEARS with stricter parameters:")
    print("      - Increase h_tol (e.g., 1e-10)")
    print("      - Increase w_threshold (e.g., 0.4 or 0.5)")
    print("      - Increase max_iter (e.g., 200)")
    print("\n   2. OR use the cycle removal code to automatically fix it")
    print("\n   3. Check your adjacency matrix file for errors")

if not is_dag:
    print("\n⚠️  WARNING: Graph contains cycles! NOTEARS should produce DAGs.")
    print("   Attempting to remove cycles...")

    # Find and remove cycles
    cycles_found = 0
    while not nx.is_directed_acyclic_graph(G):
        try:
            # Find a cycle
            cycle = nx.find_cycle(G)
            # Remove the edge with weakest connection (if you have weights)
            # For now, just remove the last edge in the cycle
            edge_to_remove = cycle[-1]
            G.remove_edge(edge_to_remove[0], edge_to_remove[1])
            cycles_found += 1
            print(f"   Removed edge: {edge_to_remove[0]} -> {edge_to_remove[1]}")
        except nx.NetworkXNoCycle:
            break

    print(f"✓ Removed {cycles_found} edges to make DAG")
    print(f"✓ Final graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    print(f"✓ Is DAG now: {nx.is_directed_acyclic_graph(G)}")

# ========== VISUALIZE WITHOUT PYGRAPHVIZ ==========
print("\nVisualizing graph with matplotlib...")

# import matplotlib.pyplot as plt

plt.figure(figsize=(12, 10))
pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
nx.draw(G, pos, with_labels=True, node_color='lightblue',
        node_size=1500, font_size=8, font_weight='bold',
        arrows=True, arrowsize=15, edge_color='blue',
        width=1.5, connectionstyle='arc3,rad=0.1')
plt.title("NOTEARS Graph (Cycles Removed)", fontsize=14, fontweight='bold')
plt.tight_layout()
save_plot('output_graph_cycles_removed.png', 'graph after cycle removal')
print("\n✓ Ready for falsification")

# # Visualize
# from dowhy.gcm.util import plot
# print("\nVisualizing graph...")
# plot(G)

# ========== CELL 5: Define Independence Test (FROM DOCS) ==========
"""
This is EXACTLY from the DoWhy documentation for the Sachs example.
Uses Generalized Covariance Measure (GCM) with Gradient Boosting.
"""

print("\n" + "="*70)
print("DEFINING INDEPENDENCE TEST (From DoWhy Docs)")
print("="*70)

def create_gradient_boost_regressor(**kwargs) -> SklearnRegressionModel:
    return SklearnRegressionModel(GradientBoostingRegressor(**kwargs))

def gcm(X, Y, Z=None):
    return generalised_cov_based(
        X, Y, Z=Z,
        prediction_model_X=create_gradient_boost_regressor,
        prediction_model_Y=create_gradient_boost_regressor
    )

print("✓ Independence test defined (GCM with Gradient Boosting)")
print("  (Exact code from Sachs example in DoWhy docs)")

# ========== CELL 6: RUN falsify_graph() - THE ACTUAL METHOD ==========
"""
THIS IS THE EXACT METHOD FROM DOWHY DOCUMENTATION!
From: https://www.pywhy.org/dowhy/v0.10/example_notebooks/gcm_falsify_dag.html

Parameters (from docs):
- G: NetworkX directed graph (your NOTEARS graph)
- data: pandas DataFrame
- n_permutations: number of random permutations to test (default 100)
- independence_test: test for unconditional independence
- conditional_independence_test: test for conditional independence
- plot_histogram: whether to plot results
- suggestions: whether to provide edge suggestions
"""

print("\n" + "="*70)
print("RUNNING falsify_graph() - EXACT METHOD FROM DOWHY DOCS")
print("="*70)

print("\nThis will:")
print("  1. Test Local Markov Conditions (LMCs)")
print("  2. Run permutation tests (baseline)")
print("  3. Calculate p-values for falsification")
print("\n⏱️  Started at:", pd.Timestamp.now().strftime('%H:%M:%S'))
print("(This will take a while...)\n")

import time
start_time = time.time()

# THE ACTUAL METHOD FROM THE DOCUMENTATION
result = falsify_graph(
    G,                                    # Your NOTEARS graph
    data,                                  # Your data
    n_permutations=n_perm,                    # Test 100 random permutations
    independence_test=gcm,                 # Use GCM for unconditional tests
    conditional_independence_test=gcm,     # Use GCM for conditional tests
    plot_histogram=True                    # Show the histogram plot
)

# Save any plots created by falsify_graph
for i, fignum in enumerate(plt.get_fignums()):
    plt.figure(fignum)
    plt.savefig(f'falsify_histogram_{i}.png', dpi=300, bbox_inches='tight')
    plt.close()
print("✓ Saved falsification plots")

elapsed = time.time() - start_time
print(f"\n⏱️  Completed in {elapsed/60:.2f} minutes")

# ========== CELL 7: Display Results (FROM DOCS) ==========
print("\n" + "="*70)
print("FALSIFICATION RESULTS")
print("="*70)

# Print the summary (this is from docs)
print(result)

# Check if graph is falsified (this is from docs)
print(f"\n✓ Graph is falsifiable: {result.falsifiable}")
print(f"✓ Graph is falsified: {result.falsified}")

# Interpretation
print("\n" + "="*70)
print("INTERPRETATION")
print("="*70)

if result.falsified:
    print("❌ REJECTED: The graph is falsified by the data")
    print("   The discovered causal structure contradicts statistical tests")
else:
    print("✅ NOT REJECTED: The graph is consistent with the data")
    print("   The discovered causal structure passes falsification tests")

# ========== CELL 8: Visualize Violations (FROM DOCS) ==========
"""
This uses plot_local_insights() from the documentation
to highlight which nodes violate Local Markov Conditions
"""

print("\n" + "="*70)
print("VISUALIZING LMC VIOLATIONS (From DoWhy Docs)")
print("="*70)

print("\nShowing which nodes violate Local Markov Conditions:")
plot_local_insights(G, result, method=FalsifyConst.VALIDATE_LMC)
save_plot('output_lmc_violations.png', 'LMC violations')

# ========== CELL 9: Get Edge Suggestions (FROM DOCS) ==========
"""
Re-run with suggestions=True to get recommendations
for which edges to remove (exactly from docs)
"""

print("\n" + "="*70)
print("GETTING EDGE SUGGESTIONS (From DoWhy Docs)")
print("="*70)

print("Re-running with suggestions enabled...")
print("(This will take another 5-10 minutes...)\n")

start_time = time.time()

result_with_suggestions = falsify_graph(
    G,
    data,
    n_permutations=n_perm,
    independence_test=gcm,
    conditional_independence_test=gcm,
    plot_histogram=True,
    suggestions=True  # Enable suggestions (from docs)
)

# Save any plots created by falsify_graph
for i, fignum in enumerate(plt.get_fignums()):
    plt.figure(fignum)
    plt.savefig(f'falsify_histogram_suggestion{i}.png', dpi=300, bbox_inches='tight')
    plt.close()
print("✓ Saved falsification plots")

elapsed = time.time() - start_time
print(f"\n⏱️  Completed in {elapsed/60:.2f} minutes")

# Print results with suggestions
print(result_with_suggestions)

# ========== CELL 10: Visualize Suggestions (FROM DOCS) ==========
print("\n" + "="*70)
print("VISUALIZING EDGE SUGGESTIONS")
print("="*70)

print("\nShowing suggested edges to remove:")
plot_local_insights(G, result_with_suggestions, method=FalsifyConst.VALIDATE_CM)
save_plot('output_edge_suggestions.png', 'edge suggestions')

# ========== CELL 11: Apply Suggestions (FROM DOCS) ==========
"""
This applies the suggestions to create a refined graph
Exactly from the documentation
"""

print("\n" + "="*70)
print("APPLYING SUGGESTIONS (From DoWhy Docs)")
print("="*70)

# Apply suggestions (from docs)
G_refined = apply_suggestions(G, result_with_suggestions)

print(f"✓ Original graph: {G.number_of_edges()} edges")
print(f"✓ Refined graph: {G_refined.number_of_edges()} edges")
print(f"✓ Edges removed: {G.number_of_edges() - G_refined.number_of_edges()}")

# Visualize refined graph
print("\nRefined graph after applying suggestions:")
plot(G_refined)
save_plot('output_edge_suggestions_v2.png', 'edge suggestions')

# ========== CELL 12: Save Results ==========
print("\n" + "="*70)
print("SAVING RESULTS")
print("="*70)

summary = {
    'original_graph': {
        'nodes': G.number_of_nodes(),
        'edges': G.number_of_edges(),
        'is_dag': nx.is_directed_acyclic_graph(G)
    },
    'falsification': {
        'falsifiable': result.falsifiable,
        'falsified': result.falsified,
    },
    'refined_graph': {
        'edges': G_refined.number_of_edges(),
        'edges_removed': G.number_of_edges() - G_refined.number_of_edges()
    }
}

import json
with open('dowhy_falsification_results.json', 'w') as f:
    json.dump(summary, f, indent=2)

print("✓ Saved: dowhy_falsification_results.json")

# Save refined graph as adjacency matrix
refined_adj = nx.to_pandas_adjacency(G_refined)
refined_adj.to_csv('notears_refined_adj.csv')
print("✓ Saved: notears_refined_adj.csv (refined graph)")

# files.download('dowhy_falsification_results.json')
# files.download('notears_refined_adj.csv')

print("\n✅ DoWhy falsification complete!")

