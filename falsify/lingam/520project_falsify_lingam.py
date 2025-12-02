import numpy as np
import pandas as pd
import networkx as nx
import matplotlib as mplt
import matplotlib.pyplot as plt
plt.ioff()  # Turn off interactive mode
mplt.use('Agg')  # Use non-interactive backend
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from dowhy.gcm.falsify import FalsifyConst, falsify_graph, plot_local_insights, run_validations, apply_suggestions
from dowhy.gcm.independence_test.generalised_cov_measure import generalised_cov_based
try:
    from dowhy.gcm.independence_test.partial_correlation import partial_correlation
except Exception:
    partial_correlation = None
from dowhy.gcm.util import plot
from dowhy.gcm.util.general import set_random_seed
from dowhy.gcm.ml import SklearnRegressionModel
import warnings
import argparse
warnings.filterwarnings('ignore')
from pathlib import Path

# Resolve project root so paths work no matter where the script is run from
BASE_DIR = Path(__file__).resolve().parents[2]

# ========== CONFIGURATION SECTION ==========
# Adjust these settings based on your needs

# Data sampling (set via CLI: --max-samples; None uses all rows)
def parse_args():
    ap = argparse.ArgumentParser(description="Falsify LiNGAM graph with DoWhy")
    ap.add_argument("--max-samples", type=int, default=2000, help="Row cap for faster runs (default: 2000)")
    ap.add_argument("--n-perm", type=int, default=0, help="Number of permutations for falsify_graph (default: 0)")
    ap.add_argument("--no-suggestions", action="store_true", default=False, help="Disable apply_suggestions pass (faster)")
    ap.add_argument("--ci", choices=["partial_corr", "gcm"], default="partial_corr", help="CI test to use")
    return ap.parse_args()

ARGS = parse_args()
MAX_SAMPLES = ARGS.max_samples      # None = use all data, or set to 5000, 20000, etc.
n_perm = ARGS.n_perm
RUN_WITH_SUGGESTIONS = not ARGS.no_suggestions
# Run basic falsification if permutations > 0
RUN_BASIC_FALSIFICATION = False
SAVE_REFINED_GRAPH = True

# Pick independence test
def fast_ci():
    if ARGS.ci == "partial_corr" and partial_correlation is not None:
        return partial_correlation
    return generalised_cov_based

print("="*70)
print("CONFIGURATION")
print("="*70)
print(f"MAX_SAMPLES: {MAX_SAMPLES if MAX_SAMPLES else 'ALL (~170k)'}")
print(f"n_permutations: {n_perm}")
print(f"RUN_BASIC_FALSIFICATION: {RUN_BASIC_FALSIFICATION}")
print(f"RUN_WITH_SUGGESTIONS: {RUN_WITH_SUGGESTIONS}")
print(f"CI test: {'partial_corr' if (ARGS.ci == 'partial_corr' and partial_correlation is not None) else 'gcm'}")
print("="*70)

if not RUN_BASIC_FALSIFICATION and not RUN_WITH_SUGGESTIONS:
    raise ValueError("Nothing to run: enable permutations (>0) or suggestions.")

# ========== HELPER FUNCTIONS ==========
def save_plot(filename, description="plot"):
    """Save current matplotlib figure and close it"""
    if plt.get_fignums():
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved {description}: {filename}")

print("\n✓ Libraries imported")

# ========== LOAD DATA AND GRAPH ==========
print("\n" + "="*70)
print("LOADING DATA AND NOTEARS GRAPH")
print("="*70)

# Load data
data_path = BASE_DIR / 'data/curated/CICIDS2017_thursday_continuous.parquet'
data = pd.read_parquet(data_path)
data = data.drop(columns=['label_text'], errors='ignore')
data = data.select_dtypes(include=['number'])

# Load adjacency matrix
adj_path = BASE_DIR / 'results/lingam_thursday/lingam_adj.csv'
adj_matrix = pd.read_csv(adj_path, index_col=0)

# Keep only variables in graph
graph_vars = list(adj_matrix.columns)
data = data[graph_vars]
data = data.fillna(data.mean())
# Replace inf/-inf before scaling to avoid failures
data = data.replace([np.inf, -np.inf], 0)

# Sample data if configured
if MAX_SAMPLES and len(data) > MAX_SAMPLES:
    data = data.sample(n=MAX_SAMPLES, random_state=42)
    print(f"✓ Sampled {MAX_SAMPLES:,} rows for faster computation")
else:
    print(f"✓ Using full dataset: {len(data):,} rows")

print(f"✓ Data shape: {data.shape}")

# Create NetworkX graph from adjacency matrix
G = nx.DiGraph()
for node in adj_matrix.columns:
    G.add_node(node)

for i, source in enumerate(adj_matrix.columns):
    for j, target in enumerate(adj_matrix.columns):
        if adj_matrix.iloc[i, j] == 1:
            G.add_edge(source, target)

print(f"✓ Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

# ========== DAG VERIFICATION ==========
print("\n" + "="*70)
print("DAG VERIFICATION")
print("="*70)

is_dag = nx.is_directed_acyclic_graph(G)
print(f"\nIs this graph a DAG? {is_dag}")

if is_dag:
    print("✅ Graph is a valid DAG - no cycles found!")
else:
    print("❌ Graph is NOT a DAG - contains cycles!")
    print("Finding and removing cycles...")

    # Find and visualize cycles
    try:
        G_temp = G.copy()
        cycle_count = 0
        all_cycles = []

        while True:
            try:
                cycle = nx.find_cycle(G_temp, orientation='original')
                cycle_count += 1
                all_cycles.append(cycle)
                
                if cycle_count <= 3:  # Print first 3 cycles
                    cycle_nodes = [edge[0] for edge in cycle] + [cycle[-1][1]]
                    print(f"\nCycle #{cycle_count}: {' -> '.join(cycle_nodes[:5])}{'...' if len(cycle_nodes) > 5 else ''}")
                
                G_temp.remove_edge(cycle[0][0], cycle[0][1])
                
                if cycle_count >= 10:
                    break
            except nx.NetworkXNoCycle:
                break

        print(f"\nTotal cycles found: {cycle_count}")

        # Visualize cycles
        if all_cycles:
            plt.figure(figsize=(14, 10))
            pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
            nx.draw_networkx_nodes(G, pos, node_color='lightblue', node_size=1500)
            nx.draw_networkx_labels(G, pos, font_size=8, font_weight='bold')
            nx.draw_networkx_edges(G, pos, edge_color='gray', width=1, arrows=True, arrowsize=10, alpha=0.3)
            
            cycle_edges = []
            for cycle in all_cycles[:5]:
                for edge in cycle:
                    cycle_edges.append((edge[0], edge[1]))
            
            nx.draw_networkx_edges(G, pos, edgelist=cycle_edges, edge_color='red', width=3, 
                                   arrows=True, arrowsize=15, connectionstyle='arc3,rad=0.1')
            
            plt.title(f"Graph with Cycles Highlighted in RED\n({len(cycle_edges)} problematic edges shown)",
                      fontsize=14, fontweight='bold', color='red')
            plt.axis('off')
            plt.tight_layout()
            save_plot('output_cycles_visualization.png', 'cycles visualization')

    except Exception as e:
        print(f"Error finding cycles: {e}")

    # Remove cycles
    print("\nRemoving cycles to create valid DAG...")
    cycles_removed = 0
    while not nx.is_directed_acyclic_graph(G):
        try:
            cycle = nx.find_cycle(G)
            edge_to_remove = cycle[-1]
            G.remove_edge(edge_to_remove[0], edge_to_remove[1])
            cycles_removed += 1
        except nx.NetworkXNoCycle:
            break

    print(f"✓ Removed {cycles_removed} edges")
    print(f"✓ Final graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    print(f"✓ Is DAG now: {nx.is_directed_acyclic_graph(G)}")

# Visualize final graph
plt.figure(figsize=(12, 10))
pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
nx.draw(G, pos, with_labels=True, node_color='lightblue',
        node_size=1500, font_size=8, font_weight='bold',
        arrows=True, arrowsize=15, edge_color='blue',
        width=1.5, connectionstyle='arc3,rad=0.1')
plt.title("NOTEARS Graph (DAG Verified)", fontsize=14, fontweight='bold')
plt.tight_layout()
save_plot('output_graph_dag_verified.png', 'graph after DAG verification')

print("\n✓ Ready for falsification")

# ========== DATA PREPARATION FOR FALSIFICATION ==========
print("\n" + "="*70)
print("PREPARING DATA FOR FALSIFICATION")
print("="*70)

print(f"Graph size: {G.number_of_nodes()} variables")

# For large graphs (20+ variables), standardize data to prevent numerical issues
if G.number_of_nodes() >= 20:
    print("⚠️  Large graph detected - applying standardization...")
    
    # Standardize all variables to mean=0, std=1
    scaler = StandardScaler()
    data_standardized = pd.DataFrame(
        scaler.fit_transform(data),
        columns=data.columns,
        index=data.index
    )
    
    # Safety: clip extreme values (beyond ±10 standard deviations) !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    data_standardized = data_standardized.clip(lower=-10, upper=10)
    
    # Replace any infinities
    data_standardized = data_standardized.replace([np.inf, -np.inf], 0)
    
    # Final checks
    assert not data_standardized.isnull().any().any(), "Still have NaN values!"
    assert not np.isinf(data_standardized.values).any(), "Still have infinity values!"
    
    data = data_standardized
    
    print(f"✓ Data standardized and clipped")
    print(f"  Range: [{data.min().min():.2f}, {data.max().max():.2f}]")
else:
    print(f"✓ Small graph ({G.number_of_nodes()} vars) - using data as-is")

print(f"✓ Data ready: {data.shape}")

# ========== DEFINE INDEPENDENCE TEST ==========
print("\n" + "="*70)
print("DEFINING INDEPENDENCE TEST")
print("="*70)

def gcm(X, Y, Z=None):
    test = fast_ci()
    try:
        return test(X, Y, Z=Z)
    except ValueError as e:
        # Handle degenerate cases (e.g., constant residuals) by treating as independent
        print(f"⚠️ CI test failed ({e}); returning p=1.0 (assume independent)")
        return 1.0

print(f"✓ Independence test defined ({'partial correlation' if (ARGS.ci == 'partial_corr' and partial_correlation is not None) else 'generalised covariance'})")

# ========== RUN BASIC FALSIFICATION (OPTIONAL) ==========
import time

if RUN_BASIC_FALSIFICATION:
    print("\n" + "="*70)
    print("RUNNING BASIC FALSIFICATION")
    print("="*70)
    
    print("\nThis will:")
    print("  1. Test Local Markov Conditions (LMCs)")
    print("  2. Run permutation tests")
    print("  3. Calculate p-values")
    print(f"\n⏱️  Started at: {pd.Timestamp.now().strftime('%H:%M:%S')}")
    print(f"⏱️  Estimated time: ~{n_perm * G.number_of_nodes() / 100:.0f}-{n_perm * G.number_of_nodes() / 50:.0f} minutes\n")
    
    start_time = time.time()
    
    result = falsify_graph(
        G,
        data,
        n_permutations=n_perm,
        independence_test=gcm,
        conditional_independence_test=gcm,
        plot_histogram=True
    )
    
    elapsed = time.time() - start_time
    print(f"\n⏱️  Completed in {elapsed/60:.2f} minutes ({elapsed:.1f} seconds)")
    
    # Save plots
    for i, fignum in enumerate(plt.get_fignums()):
        plt.figure(fignum)
        save_plot(f'output_falsify_histogram_{i}.png', 'falsification histogram')
    
    # Display results
    print("\n" + "="*70)
    print("FALSIFICATION RESULTS")
    print("="*70)
    print(result)
    print(f"\n✓ Graph is falsifiable: {result.falsifiable}")
    print(f"✓ Graph is falsified: {result.falsified}")
    
    if result.falsified:
        print("\n❌ REJECTED: The graph is falsified by the data")
    else:
        print("\n✅ NOT REJECTED: The graph is consistent with the data")
    
    # Visualize LMC violations
    print("\n" + "="*70)
    print("VISUALIZING LMC VIOLATIONS")
    print("="*70)
    plot_local_insights(G, result, method=FalsifyConst.VALIDATE_LMC)
    save_plot('output_lmc_violations_basic.png', 'LMC violations (basic)')

else:
    print("\n⏱️  Skipping basic falsification (RUN_BASIC_FALSIFICATION=False)")
    result = None

# ========== RUN FALSIFICATION WITH SUGGESTIONS ==========

if RUN_WITH_SUGGESTIONS:
    print("\n" + "="*70)
    print("RUNNING FALSIFICATION WITH EDGE SUGGESTIONS")
    print("="*70)
    
    print("\nThis will:")
    print("  1. Test Local Markov Conditions (LMCs)")
    print("  2. Run permutation tests")
    print("  3. Calculate p-values")
    print("  4. Suggest which edges to remove")
    print(f"\n⏱️  Started at: {pd.Timestamp.now().strftime('%H:%M:%S')}")
    print(f"⏱️  Estimated time: ~{n_perm * G.number_of_nodes() / 100:.0f}-{n_perm * G.number_of_nodes() / 50:.0f} minutes\n")
    
    start_time = time.time()
    
    result_with_suggestions = falsify_graph(
        G,
        data,
        n_permutations=n_perm,
        independence_test=gcm,
        conditional_independence_test=gcm,
        plot_histogram=True,
        suggestions=True  # Get edge suggestions
    )
    
    elapsed = time.time() - start_time
    print(f"\n⏱️  Completed in {elapsed/60:.2f} minutes ({elapsed:.1f} seconds)")
    
    # Save plots
    for i, fignum in enumerate(plt.get_fignums()):
        plt.figure(fignum)
        save_plot(f'output_falsify_with_suggestions_{i}.png', 'falsification with suggestions')
    
    # Display results
    print("\n" + "="*70)
    print("FALSIFICATION RESULTS (WITH SUGGESTIONS)")
    print("="*70)
    print(result_with_suggestions)
    print(f"\n✓ Graph is falsifiable: {result_with_suggestions.falsifiable}")
    print(f"✓ Graph is falsified: {result_with_suggestions.falsified}")
    
    if result_with_suggestions.falsified:
        print("\n❌ REJECTED: The graph is falsified by the data")
    else:
        print("\n✅ NOT REJECTED: The graph is consistent with the data")
    
    # Visualize LMC violations
    print("\n" + "="*70)
    print("VISUALIZING LMC VIOLATIONS")
    print("="*70)
    plot_local_insights(G, result_with_suggestions, method=FalsifyConst.VALIDATE_LMC)
    save_plot('output_lmc_violations.png', 'LMC violations')
    
    # Visualize edge suggestions
    print("\n" + "="*70)
    print("VISUALIZING EDGE SUGGESTIONS")
    print("="*70)
    plot_local_insights(G, result_with_suggestions, method=FalsifyConst.VALIDATE_CM)
    save_plot('output_edge_suggestions.png', 'edge suggestions')
    
    # Apply suggestions and save refined graph
    if SAVE_REFINED_GRAPH:
        print("\n" + "="*70)
        print("APPLYING EDGE SUGGESTIONS")
        print("="*70)
        
        G_refined = apply_suggestions(G, result_with_suggestions)
        
        print(f"✓ Original graph: {G.number_of_edges()} edges")
        print(f"✓ Refined graph: {G_refined.number_of_edges()} edges")
        print(f"✓ Edges removed: {G.number_of_edges() - G_refined.number_of_edges()}")
        
        # Visualize refined graph
        plt.figure(figsize=(12, 10))
        pos = nx.spring_layout(G_refined, k=2, iterations=50, seed=42)
        nx.draw(G_refined, pos, with_labels=True, node_color='lightgreen',
                node_size=1500, font_size=8, font_weight='bold',
                arrows=True, arrowsize=15, edge_color='blue',
                width=1.5, connectionstyle='arc3,rad=0.1')
        plt.title("Refined NOTEARS Graph (After Suggestions)", fontsize=14, fontweight='bold')
        plt.tight_layout()
        save_plot('output_refined_graph.png', 'refined graph')
        
        # Save refined adjacency matrix
        refined_adj = nx.to_pandas_adjacency(G_refined)
        refined_adj.to_csv('lingam_refined_adj.csv')
        print("✓ Saved: lingam_refined_adj.csv")

else:
    print("\n⏱️  Skipping suggestions (RUN_WITH_SUGGESTIONS=False)")
    result_with_suggestions = None

# ========== SAVE FINAL RESULTS ==========
print("\n" + "="*70)
print("SAVING FINAL RESULTS")
print("="*70)

summary = {
    'configuration': {
        'max_samples': MAX_SAMPLES if MAX_SAMPLES else 'all',
        'n_permutations': n_perm,
        'ran_basic': RUN_BASIC_FALSIFICATION,
        'ran_with_suggestions': RUN_WITH_SUGGESTIONS
    },
    'original_graph': {
        'nodes': G.number_of_nodes(),
        'edges': G.number_of_edges(),
        'is_dag': nx.is_directed_acyclic_graph(G)
    }
}

if RUN_BASIC_FALSIFICATION and result:
    summary['basic_falsification'] = {
        'falsifiable': result.falsifiable,
        'falsified': result.falsified,
    }

if RUN_WITH_SUGGESTIONS and result_with_suggestions:
    summary['falsification_with_suggestions'] = {
        'falsifiable': result_with_suggestions.falsifiable,
        'falsified': result_with_suggestions.falsified,
    }
    
    if SAVE_REFINED_GRAPH:
        summary['refined_graph'] = {
            'edges': G_refined.number_of_edges(),
            'edges_removed': G.number_of_edges() - G_refined.number_of_edges()
        }

import json
with open('dowhy_falsification_results.json', 'w') as f:
    json.dump(summary, f, indent=2)

print("✓ Saved: dowhy_falsification_results.json")

print("\n" + "="*70)
print("✅ FALSIFICATION COMPLETE!")
print("="*70)
print("\nOutput files:")
print("  - dowhy_falsification_results.json (summary)")
print("  - output_*.png (visualizations)")
if SAVE_REFINED_GRAPH and RUN_WITH_SUGGESTIONS:
    print("  - lingam_refined_adj.csv (improved graph)")
print("="*70)
