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
from dowhy.gcm.util import plot
from dowhy.gcm.util.general import set_random_seed
from dowhy.gcm.ml import SklearnRegressionModel
import warnings
warnings.filterwarnings('ignore')

# ========== CONFIGURATION SECTION ==========
# Adjust these settings based on your needs

# Data sampling (set to None to use all 170k rows)
MAX_SAMPLES = None      # None = use all data, or set to 5000, 20000, etc.

# Permutations for falsification (fewer = faster, more = more accurate)
n_perm = 3            # 20 for 68 vars, 50 for 40 vars, 100 for 15-20 vars

# What to run
RUN_BASIC_FALSIFICATION = False   # Set True to run basic test first
RUN_WITH_SUGGESTIONS = True       # Set True to get edge suggestions (RECOMMENDED)
SAVE_REFINED_GRAPH = True         # Set True to save improved graph

# Output directory
OUTPUT_DIR = 'falsify/dagma'

# Validation
if not RUN_BASIC_FALSIFICATION and not RUN_WITH_SUGGESTIONS:
    raise ValueError("Must run at least one falsification test!")

print("="*70)
print("DAGMA FALSIFICATION - CONFIGURATION")
print("="*70)
print(f"MAX_SAMPLES: {MAX_SAMPLES if MAX_SAMPLES else 'ALL (~170k)'}")
print(f"n_permutations: {n_perm}")
print(f"RUN_BASIC_FALSIFICATION: {RUN_BASIC_FALSIFICATION}")
print(f"RUN_WITH_SUGGESTIONS: {RUN_WITH_SUGGESTIONS}")
print(f"OUTPUT_DIR: {OUTPUT_DIR}")
print("="*70)

# Create output directory
from pathlib import Path
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

# ========== HELPER FUNCTIONS ==========
def save_plot(filename, description="plot"):
    """Save current matplotlib figure and close it"""
    if plt.get_fignums():
        output_path = Path(OUTPUT_DIR) / filename
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved {description}: {output_path}")

print("\n✓ Libraries imported")

# ========== LOAD DATA AND DAGMA GRAPH ==========
print("\n" + "="*70)
print("LOADING DATA AND DAGMA GRAPH")
print("="*70)

# Load data
data = pd.read_parquet('data/curated/CICIDS2017_continuous.parquet')
data = data.drop(columns=['label_text'], errors='ignore')
data = data.select_dtypes(include=['number'])

# Load DAGMA adjacency matrix (numpy format, not CSV!)
W_est = np.load('results/dagma_no_constraints/68vars/W_est_68vars_falsify.npy')
# W_est = np.load('results/dagma_dce_thursday/dagma_adj.csv')
print(f"✓ Loaded DAGMA adjacency matrix: {W_est.shape}")

# Load feature names
with open('results/dagma_no_constraints/68vars/feature_names_68vars.txt') as f:
    feature_names = [line.strip() for line in f]
print(f"✓ Loaded {len(feature_names)} feature names")

# Convert to pandas DataFrame (to match existing code flow)
adj_matrix = pd.DataFrame(W_est, columns=feature_names, index=feature_names)

# Convert to binary adjacency (edge exists if |weight| > threshold)
adj_matrix_binary = (np.abs(adj_matrix) > 1e-6).astype(int)
print(f"✓ Converted to binary adjacency matrix")
print(f"  Edges found: {adj_matrix_binary.sum().sum()}")

# Keep only variables in graph
graph_vars = list(adj_matrix.columns)
data = data[graph_vars]

# ========== CLEAN DATA ONCE (NaN + Inf) ==========
print("\n⚠️  Cleaning data...")

# 1. Handle NaN first
nan_count = data.isnull().sum().sum()
if nan_count > 0:
    print(f"  Found {nan_count} NaN values - filling with 0")
    data = data.fillna(0)

# 2. Handle Inf - OPTIMIZED VERSION
inf_count = np.isinf(data.values).sum()
if inf_count > 0:
    print(f"  Found {inf_count} Inf values - replacing with max/min finite values")
    
    # Convert to numpy for faster operations
    data_values = data.values
    
    for i, col in enumerate(data.columns):
        col_values = data_values[:, i]
        
        # Find finite values
        finite_mask = np.isfinite(col_values)
        
        if finite_mask.any():
            # Get max/min from finite values
            finite_vals = col_values[finite_mask]
            max_val = finite_vals.max()
            min_val = finite_vals.min()
            
            # Replace inf with max, -inf with min
            col_values[col_values == np.inf] = max_val
            col_values[col_values == -np.inf] = min_val
            
            data_values[:, i] = col_values
        else:
            # If all values are inf/nan, set to 0
            data_values[:, i] = 0
    
    # Update dataframe
    data = pd.DataFrame(data_values, columns=data.columns, index=data.index)

# 3. Final verification
final_nan = data.isnull().sum().sum()
final_inf = np.isinf(data.values).sum()

if final_nan > 0 or final_inf > 0:
    raise ValueError(f"Data still has NaN ({final_nan}) or Inf ({final_inf}) after cleaning!")

print(f"✓ Data cleaned and verified: no NaN or Inf")
# =================================================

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
        if adj_matrix_binary.iloc[i, j] == 1:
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
            
            plt.title(f"DAGMA Graph with Cycles Highlighted in RED\n({len(cycle_edges)} problematic edges shown)",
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
plt.title("DAGMA Graph (DAG Verified)", fontsize=14, fontweight='bold')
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
        scaler.fit_transform(data),  # Data already cleaned above
        columns=data.columns,
        index=data.index
    )
    
    # Safety: clip extreme values (beyond ±10 standard deviations)
    data_standardized = data_standardized.clip(lower=-10, upper=10)
    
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

def create_gradient_boost_regressor(**kwargs) -> SklearnRegressionModel:
    return SklearnRegressionModel(GradientBoostingRegressor(**kwargs))

def gcm(X, Y, Z=None):
    return generalised_cov_based(
        X, Y, Z=Z,
        prediction_model_X=create_gradient_boost_regressor,
        prediction_model_Y=create_gradient_boost_regressor
    )

print("✓ Independence test defined (GCM with Gradient Boosting)")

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
        plt.title("Refined DAGMA Graph (After Suggestions)", fontsize=14, fontweight='bold')
        plt.tight_layout()
        save_plot('output_refined_graph.png', 'refined graph')
        
        # Save refined adjacency matrix
        refined_adj = nx.to_pandas_adjacency(G_refined)
        refined_path = Path(OUTPUT_DIR) / 'dagma_refined_adj.csv'
        refined_adj.to_csv(refined_path)
        print(f"✓ Saved: {refined_path}")

else:
    print("\n⏱️  Skipping suggestions (RUN_WITH_SUGGESTIONS=False)")
    result_with_suggestions = None

# ========== SAVE FINAL RESULTS ==========
print("\n" + "="*70)
print("SAVING FINAL RESULTS")
print("="*70)

summary = {
    'algorithm': 'DAGMA_unconstrained',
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
results_path = Path(OUTPUT_DIR) / 'dowhy_falsification_results.json'
with open(results_path, 'w') as f:
    json.dump(summary, f, indent=2)

print(f"✓ Saved: {results_path}")

print("\n" + "="*70)
print("✅ DAGMA FALSIFICATION COMPLETE!")
print("="*70)
print(f"\nOutput directory: {OUTPUT_DIR}/")
print("Output files:")
print("  - dowhy_falsification_results.json (summary)")
print("  - output_*.png (visualizations)")
if SAVE_REFINED_GRAPH and RUN_WITH_SUGGESTIONS:
    print("  - dagma_refined_adj.csv (improved graph)")
print("="*70)