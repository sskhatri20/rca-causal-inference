# run_notears_cicids.py - NOTEARS with Progress Tracking
# This script discovers causal relationships in network traffic data using the NOTEARS algorithm

import numpy as np
import pandas as pd
import os
import time  # For timing operations
from datetime import datetime, timedelta  # For formatting time

# ========== IMPORT CAUSALNEX LIBRARY ==========
print("Importing causalnex...")
try:
    from causalnex.structure.notears import from_numpy
    print("✓ causalnex imported successfully")
except ImportError as e:
    print(f"✗ Error importing causalnex: {e}")
    print("Install with: pip install causalnex")
    exit(1)

import matplotlib.pyplot as plt
import networkx as nx

os.makedirs("results", exist_ok=True)

# Start total timer
script_start_time = time.time()

# ========== STEP 1: LOAD DATA ==========
print("\n" + "="*70)
print("STEP 1: LOADING DATA")
print("="*70)
step_start = time.time()

try:
    data = pd.read_parquet("data/curated/CICIDS2017_continuous.parquet")
    step_time = time.time() - step_start
    print(f"✓ Loaded {data.shape[0]:,} rows, {data.shape[1]} columns")
    print(f"⏱️  Time taken: {step_time:.2f} seconds")
except Exception as e:
    print(f"✗ Error loading data: {e}")
    exit(1)

# ========== STEP 2: SELECT FEATURES ==========
print("\n" + "="*70)
print("STEP 2: FEATURE SELECTION")
print("="*70)
step_start = time.time()

data = data.drop(columns=["label_text"], errors="ignore")
data = data.select_dtypes(include=["number"])

protect_cols = ["label", "ts_unix"]
feature_cols = [c for c in data.columns if c not in protect_cols]

MAX_VARS = 50
threshold = 0.5
iterations = 1500
h_tolr = 1e-10

print(f"Selecting top {MAX_VARS} features by variance...")

if len(feature_cols) > MAX_VARS:
    variances = data[feature_cols].var()
    top_features = variances.nlargest(MAX_VARS).index.tolist()
    feature_cols = top_features

data = data[feature_cols]

step_time = time.time() - step_start
print(f"✓ Selected features: {list(data.columns)}")
print(f"⏱️  Time taken: {step_time:.2f} seconds")

# ========== STEP 3: PREPROCESSING ==========
print("\n" + "="*70)
print("STEP 3: DATA PREPROCESSING")
print("="*70)
step_start = time.time()

print("  - Handling missing values...")
data = data.fillna(data.mean())

print("  - Standardizing data (z-score normalization)...")
data = (data - data.mean()) / (data.std() + 1e-10)
data = data.fillna(0)

if data.isnull().any().any():
    print("  - Cleaning remaining NaN values...")
    data = data.fillna(0)

if np.isinf(data.values).any():
    print("  - Cleaning infinite values...")
    data = data.replace([np.inf, -np.inf], 0)

step_time = time.time() - step_start
print(f"✓ Data shape: {data.shape}")
print(f"✓ Data range: [{data.min().min():.2f}, {data.max().max():.2f}]")
print(f"⏱️  Time taken: {step_time:.2f} seconds")

# ========== STEP 4: RUN NOTEARS (WITH PROGRESS TRACKING) ==========
print("\n" + "="*70)
print("STEP 4: RUNNING NOTEARS ALGORITHM")
print("="*70)

print(f"Parameters:")
print(f"  - Threshold: {threshold}")
print(f"  - Max iterations: {iterations}")
print(f"  - Variables: {len(data.columns)}")
print(f"  - Samples: {len(data):,}")

# Estimate time based on problem size
n_vars = len(data.columns)
n_samples = len(data)
estimated_minutes = (n_vars ** 2) * (n_samples / 10000) / 10  # Rough estimate

print(f"\n⏱️  Estimated time: {estimated_minutes:.1f}-{estimated_minutes*2:.1f} minutes")
print(f"⏱️  Started at: {datetime.now().strftime('%H:%M:%S')}")
print("\n🔄 Running NOTEARS optimization...")
print("   (This is the slowest step - please be patient)")

# Start NOTEARS timer
notears_start = time.time()

try:
    # Unfortunately, causalnex doesn't provide iteration callbacks
    # But we can track total time
    sm = from_numpy(
        data.values,
        max_iter=iterations,
        h_tol=h_tolr,
        w_threshold=threshold
    )
    
    notears_time = time.time() - notears_start
    
    print(f"\n✓ NOTEARS completed successfully!")
    print(f"⏱️  Actual time taken: {notears_time/60:.2f} minutes ({notears_time:.1f} seconds)")
    print(f"✓ Graph type: {type(sm)}")
    print(f"✓ Number of nodes: {sm.number_of_nodes()}")
    print(f"✓ Number of edges: {sm.number_of_edges()}")
    
except Exception as e:
    print(f"\n✗ NOTEARS failed after {(time.time() - notears_start)/60:.2f} minutes: {e}")
    print("\nTrying with relaxed parameters...")
    
    notears_start = time.time()  # Reset timer
    try:
        sm = from_numpy(
            data.values,
            max_iter=100,
            h_tol=1e-6,
            w_threshold=0.5
        )
        notears_time = time.time() - notears_start
        print(f"✓ Success with relaxed parameters")
        print(f"⏱️  Time taken: {notears_time/60:.2f} minutes")
    except Exception as e2:
        print(f"✗ Still failed: {e2}")
        exit(1)

# ========== check if graph is DAG ========== 

# Add this right after: sm = from_numpy(...)

# ========== DAG VERIFICATION ==========
print("\n" + "="*70)
print("DAG VERIFICATION")
print("="*70)

# Build NetworkX graph from NOTEARS result

G_verify = nx.DiGraph()

# Add nodes
for i, col in enumerate(data.columns):
    G_verify.add_node(col)

# Add edges
for edge in sm.edges():
    source = data.columns[edge[0]]
    target = data.columns[edge[1]]
    G_verify.add_edge(source, target)

# Check if it's a DAG
is_dag = nx.is_directed_acyclic_graph(G_verify)

print(f"\n✓ Graph has {G_verify.number_of_nodes()} nodes")
print(f"✓ Graph has {G_verify.number_of_edges()} edges")

if is_dag:
    print("✅ SUCCESS: Graph IS a valid DAG (no cycles)")
else:
    print("❌ WARNING: Graph is NOT a DAG (contains cycles)")
    print("\nFinding cycles...")
    try:
        cycle = nx.find_cycle(G_verify)
        print(f"Example cycle found ({len(cycle)} edges):")
        for i, (src, tgt) in enumerate(cycle[:5], 1):  # Show first 5 edges
            print(f"  {i}. {src} -> {tgt}")
        if len(cycle) > 5:
            print(f"  ... and {len(cycle) - 5} more edges in cycle")
    except nx.NetworkXNoCycle:
        print("  (Could not extract cycle)")

print("="*70)

# ========== STEP 5: EXTRACT EDGES ==========
print("\n" + "="*70)
print("STEP 5: EXTRACTING EDGES")
print("="*70)
step_start = time.time()

notears_edges = []

try:
    for edge in sm.edges():
        source = data.columns[edge[0]]
        target = data.columns[edge[1]]
        weight = sm.get_edge_data(edge[0], edge[1]).get('weight', 0)
        notears_edges.append((source, target, weight))
    
    step_time = time.time() - step_start
    print(f"✓ Extracted {len(notears_edges)} edges")
    print(f"⏱️  Time taken: {step_time:.2f} seconds")
    
except Exception as e:
    print(f"✗ Error extracting edges: {e}")
    for i, edge in enumerate(sm.edges()):
        if i < 5:
            print(f"  Edge {i}: {edge} (type: {type(edge)})")

# ========== STEP 6: DISPLAY EDGES ==========
if notears_edges:
    print("\n" + "="*70)
    print("DISCOVERED CAUSAL EDGES (Top 20 by weight)")
    print("="*70)
    
    notears_edges_sorted = sorted(notears_edges, key=lambda x: abs(x[2]), reverse=True)
    
    for i, (src, tgt, wgt) in enumerate(notears_edges_sorted[:20], 1):
        print(f"  {i:2d}. {src:30s} -> {tgt:30s} (weight: {wgt:7.4f})")
    
    if len(notears_edges) > 20:
        print(f"  ... and {len(notears_edges) - 20} more edges")

# ========== STEP 7: SAVE RESULTS ==========
print("\n" + "="*70)
print("STEP 6: SAVING RESULTS")
print("="*70)
step_start = time.time()

all_nodes = list(data.columns)
adj_matrix = np.zeros((len(all_nodes), len(all_nodes)), dtype=int)

for edge in sm.edges():
    adj_matrix[edge[0], edge[1]] = 1

adj_df = pd.DataFrame(adj_matrix, index=all_nodes, columns=all_nodes)
adj_df.to_csv("results/notears_adj.csv")
print("✓ Saved: results/notears_adj.csv")

if notears_edges:
    edge_df = pd.DataFrame(notears_edges, columns=['source', 'target', 'weight'])
    edge_df.to_csv("results/notears_edges.csv", index=False)
    print("✓ Saved: results/notears_edges.csv")

step_time = time.time() - step_start
print(f"⏱️  Time taken: {step_time:.2f} seconds")

# ========== STEP 8: VISUALIZE ==========
print("\n" + "="*70)
print("STEP 7: GENERATING VISUALIZATION")
print("="*70)
step_start = time.time()

try:
    plt.figure(figsize=(12, 10))
    
    G = nx.DiGraph()
    for i in range(len(all_nodes)):
        G.add_node(i)
    for edge in sm.edges():
        G.add_edge(edge[0], edge[1])
    
    if len(all_nodes) <= 10:
        pos = nx.circular_layout(G)
    else:
        pos = nx.spring_layout(G, k=1.5, iterations=50, seed=42)
    
    labels = {i: all_nodes[i] for i in range(len(all_nodes))}
    
    plt.title(f"NOTEARS Causal Graph - CICIDS2017\n({len(sm.edges())} edges discovered)", 
              fontsize=14, fontweight='bold')
    
    nx.draw(
        G, pos, labels=labels, node_color='lightblue',
        node_size=1500, font_size=8, font_weight='bold',
        arrows=True, arrowsize=12, edge_color='blue', width=1.5,
        connectionstyle='arc3,rad=0.1'
    )
    
    plt.tight_layout()
    plt.savefig('results/notears_graph.png', dpi=300, bbox_inches='tight')
    
    step_time = time.time() - step_start
    print("✓ Saved: results/notears_graph.png")
    print(f"⏱️  Time taken: {step_time:.2f} seconds")
    plt.close()
    
except Exception as e:
    print(f"✗ Visualization failed: {e}")

# ========== FINAL SUMMARY WITH TOTAL TIME ==========
total_time = time.time() - script_start_time
total_minutes = total_time / 60

print("\n" + "="*70)
print("✅ NOTEARS CAUSAL DISCOVERY COMPLETED!")
print("="*70)
print(f"Variables analyzed: {len(all_nodes)}")
print(f"Edges discovered: {len(sm.edges())}")
print(f"Graph density: {len(sm.edges()) / (len(all_nodes) * (len(all_nodes) - 1)):.3f}")
print(f"\n⏱️  TOTAL TIME: {total_minutes:.2f} minutes ({total_time:.1f} seconds)")
print(f"⏱️  Finished at: {datetime.now().strftime('%H:%M:%S')}")

# Time breakdown
print(f"\nTime breakdown:")
print(f"  - NOTEARS optimization: {notears_time/60:.2f} min ({notears_time/total_time*100:.1f}%)")
print(f"  - Other steps: {(total_time-notears_time)/60:.2f} min ({(total_time-notears_time)/total_time*100:.1f}%)")

print("\nOutput files in results/ folder:")
print("  1. notears_adj.csv - Binary adjacency matrix")
print("  2. notears_edges.csv - Edge list with weights")
print("  3. notears_graph.png - Visual representation")
print("="*70)

# Save timing info to file
timing_info = {
    'total_time_seconds': total_time,
    'total_time_minutes': total_minutes,
    'notears_time_seconds': notears_time,
    'notears_time_minutes': notears_time/60,
    'n_variables': len(all_nodes),
    'n_samples': len(data),
    'n_edges': len(sm.edges()),
    'finished_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
}

import json
with open('results/notears_timing.json', 'w') as f:
    json.dump(timing_info, f, indent=2)
print("\n✓ Saved timing info to: results/notears_timing.json")

# ========== EXPLANATION OF NOTEARS ALGORITHM ==========
"""
NOTEARS (Non-combinatorial Optimization via Trace Exponential and Augmented lagRangian)

Key Idea:
Traditional causal discovery methods search through combinatorially many DAGs.
NOTEARS reformulates the problem as continuous optimization with a constraint
that ensures the learned graph is acyclic (DAG = Directed Acyclic Graph).

How it works:
1. Start with a weight matrix W where W[i,j] represents edge weight from i to j
2. Optimize W to fit the data (minimize loss function)
3. Ensure acyclicity using constraint: trace(e^(W⊙W)) - d = 0
   (This constraint is 0 if and only if W represents a DAG)
4. Use L1 penalty to encourage sparsity (fewer edges)
5. Return W, threshold small weights to get final graph

Advantages:
- Fast (polynomial time vs exponential for combinatorial methods)
- Scalable to larger graphs (~50 variables)
- Finds continuous edge weights, not just binary edges

Limitations:
- Assumes linear relationships
- Sensitive to data scale (hence standardization)
- May not capture all types of causal relationships
"""