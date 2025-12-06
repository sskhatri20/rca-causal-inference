"""
Attack Signature Detection via Differential Causal Analysis
============================================================

Compares normal (Monday) vs attack (Thursday) causal graphs to identify
attack-specific causal relationships and attack chains.

Author: CS 520 Project
Date: December 2024
"""

import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from pathlib import Path
import json
import sys
from datetime import datetime

# ========== CONFIGURATION ==========
# Input directories
DAGMA_DIR = "dagma"
DAGMA_DCE_DIR = "dagma_dce"

# Output directory
OUTPUT_DIR = "results"

# Threshold for considering an edge as existing
EDGE_THRESHOLD = 1e-6

# Create output directory
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

# ========== SETUP LOGGING ==========
class Logger:
    """Tee-like class to write to both console and file"""
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, 'w', encoding='utf-8')
        
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()  # Ensure immediate write
        
    def flush(self):
        self.terminal.flush()
        self.log.flush()

# Create log file with timestamp
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
log_file = Path(OUTPUT_DIR) / f'analysis_log_{timestamp}.txt'
sys.stdout = Logger(log_file)

print("="*80)
print("ATTACK SIGNATURE DETECTION - DIFFERENTIAL CAUSAL ANALYSIS")
print("="*80)
print(f"\n📝 All output is being logged to: {log_file.name}")
print(f"⏱️  Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)
print(f"\nInput directories:")
print(f"  DAGMA: {DAGMA_DIR}")
print(f"  DAGMA-DCE: {DAGMA_DCE_DIR}")
print(f"\nOutput directory: {OUTPUT_DIR}")

# ========== HELPER FUNCTIONS ==========

def load_graph(adj_csv_path):
    """Load weighted graph from adjacency matrix CSV"""
    adj = pd.read_csv(adj_csv_path, index_col=0)
    G = nx.DiGraph()
    
    # Add all nodes
    for node in adj.columns:
        G.add_node(node)
    
    # Add weighted edges
    for i, source in enumerate(adj.index):
        for j, target in enumerate(adj.columns):
            weight = adj.iloc[i, j]
            if abs(weight) > EDGE_THRESHOLD:
                G.add_edge(source, target, weight=weight)
    
    return G, adj

def find_differential_edges(G_attack, G_normal):
    """Find edges unique to attack or normal traffic"""
    attack_edges = set(G_attack.edges())
    normal_edges = set(G_normal.edges())
    
    attack_only = attack_edges - normal_edges  # Attack-specific
    normal_only = normal_edges - attack_edges  # Normal-specific
    common = attack_edges & normal_edges        # Baseline
    
    return attack_only, normal_only, common

def get_weight_changes(G_attack, G_normal, common_edges):
    """Calculate weight changes for common edges"""
    changes = []
    
    for edge in common_edges:
        source, target = edge
        w_attack = G_attack[source][target]['weight']
        w_normal = G_normal[source][target]['weight']
        
        change = w_attack - w_normal
        pct_change = (change / abs(w_normal) * 100) if abs(w_normal) > 1e-6 else 0
        
        changes.append({
            'edge': edge,
            'source': source,
            'target': target,
            'normal_weight': w_normal,
            'attack_weight': w_attack,
            'change': change,
            'pct_change': pct_change,
            'abs_change': abs(change)
        })
    
    return sorted(changes, key=lambda x: x['abs_change'], reverse=True)

def find_attack_chains(G_attack, attack_only_edges, max_length=4):
    """Find causal chains (paths) that include attack-specific edges"""
    if len(attack_only_edges) == 0:
        return []
    
    chains = []
    
    # Create subgraph with only attack-specific edges
    G_attack_only = nx.DiGraph()
    G_attack_only.add_edges_from(attack_only_edges)
    
    # Find all simple paths up to max_length
    for source in G_attack_only.nodes():
        for target in G_attack_only.nodes():
            if source != target:
                try:
                    for path in nx.all_simple_paths(G_attack_only, source, target, cutoff=max_length):
                        if len(path) >= 3:  # At least 3 nodes (2 edges)
                            chains.append(path)
                except nx.NetworkXNoPath:
                    continue
    
    # Remove duplicate chains
    unique_chains = []
    seen = set()
    for chain in chains:
        chain_tuple = tuple(chain)
        if chain_tuple not in seen:
            unique_chains.append(chain)
            seen.add(chain_tuple)
    
    return sorted(unique_chains, key=lambda x: len(x), reverse=True)

def get_edge_importance(G, edge):
    """Calculate edge importance based on centrality"""
    source, target = edge
    
    # Try betweenness centrality
    try:
        edge_betweenness = nx.edge_betweenness_centrality(G, weight='weight')
        importance = edge_betweenness.get(edge, 0)
    except:
        importance = 0
    
    # Weight from graph
    weight = abs(G[source][target].get('weight', 0))
    
    return importance, weight

def categorize_features(features):
    """Categorize features by type for interpretation"""
    categories = {
        'temporal': [],
        'volume': [],
        'rate': [],
        'statistical': [],
        'flags': [],
        'other': []
    }
    
    for feat in features:
        feat_lower = feat.lower()
        if 'duration' in feat_lower or 'iat' in feat_lower or 'time' in feat_lower:
            categories['temporal'].append(feat)
        elif 'total' in feat_lower or 'length' in feat_lower or 'packets' in feat_lower and '_s' not in feat_lower:
            categories['volume'].append(feat)
        elif '_s' in feat_lower or 'rate' in feat_lower:
            categories['rate'].append(feat)
        elif 'mean' in feat_lower or 'std' in feat_lower or 'max' in feat_lower or 'min' in feat_lower or 'variance' in feat_lower:
            categories['statistical'].append(feat)
        elif 'flag' in feat_lower:
            categories['flags'].append(feat)
        else:
            categories['other'].append(feat)
    
    return categories

def save_visualization(G, edges_to_highlight, title, filename, node_colors_map=None):
    """Create and save graph visualization"""
    plt.figure(figsize=(20, 16))
    
    # Create subgraph with highlighted edges
    G_viz = nx.DiGraph()
    G_viz.add_edges_from(edges_to_highlight)
    
    if G_viz.number_of_nodes() == 0:
        plt.text(0.5, 0.5, f'No edges to visualize for:\n{title}', 
                ha='center', va='center', fontsize=14)
        plt.axis('off')
        plt.tight_layout()
        output_path = Path(OUTPUT_DIR) / filename
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        return
    
    # Layout
    pos = nx.spring_layout(G_viz, k=3, iterations=50, seed=42)
    
    # Node colors by category if provided
    if node_colors_map:
        node_colors = [node_colors_map.get(node, 'lightgray') for node in G_viz.nodes()]
    else:
        node_colors = []
        for node in G_viz.nodes():
            if 'flag' in node.lower():
                node_colors.append('red')
            elif '_s' in node.lower():
                node_colors.append('orange')
            elif 'duration' in node.lower() or 'iat' in node.lower():
                node_colors.append('lightblue')
            else:
                node_colors.append('lightgreen')
    
    # Draw
    nx.draw(G_viz, pos,
            node_color=node_colors,
            node_size=800,
            with_labels=True,
            font_size=7,
            font_weight='bold',
            arrows=True,
            arrowsize=12,
            edge_color='darkred',
            width=2,
            connectionstyle='arc3,rad=0.1')
    
    plt.title(title, fontsize=16, fontweight='bold', color='darkred')
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='red', label='TCP Flags'),
        Patch(facecolor='orange', label='Rate Features'),
        Patch(facecolor='lightblue', label='Temporal'),
        Patch(facecolor='lightgreen', label='Other')
    ]
    plt.legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    plt.tight_layout()
    output_path = Path(OUTPUT_DIR) / filename
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_path}")

# ========== LOAD GRAPHS ==========
print("\n" + "="*80)
print("LOADING GRAPHS")
print("="*80)

algorithms = {
    'DAGMA': {
        'normal': f'{DAGMA_DIR}/dagma_adj_normal_weighted.csv',
        'attack': f'{DAGMA_DIR}/dagma_adj_attack_weighted.csv'
    },
    'DAGMA-DCE': {
        'normal': f'{DAGMA_DCE_DIR}/dagma_dce_adj_normal_weighted.csv',
        'attack': f'{DAGMA_DCE_DIR}/dagma_dce_adj_attack_weighted.csv'
    }
}

graphs = {}

for algo_name, paths in algorithms.items():
    print(f"\n--- {algo_name} ---")
    
    # Load normal
    G_normal, adj_normal = load_graph(paths['normal'])
    print(f"  Normal: {G_normal.number_of_nodes()} nodes, {G_normal.number_of_edges()} edges")
    
    # Load attack
    G_attack, adj_attack = load_graph(paths['attack'])
    print(f"  Attack: {G_attack.number_of_nodes()} nodes, {G_attack.number_of_edges()} edges")
    
    graphs[algo_name] = {
        'normal': (G_normal, adj_normal),
        'attack': (G_attack, adj_attack)
    }

# ========== DIFFERENTIAL ANALYSIS ==========
print("\n" + "="*80)
print("DIFFERENTIAL ANALYSIS")
print("="*80)

all_results = {}

for algo_name in algorithms.keys():
    print(f"\n{'='*80}")
    print(f"{algo_name} - ATTACK SIGNATURES")
    print(f"{'='*80}")
    
    G_normal, _ = graphs[algo_name]['normal']
    G_attack, _ = graphs[algo_name]['attack']
    
    # Find differential edges
    attack_only, normal_only, common = find_differential_edges(G_attack, G_normal)
    
    print(f"\n📊 Edge Distribution:")
    print(f"  Attack-specific edges:  {len(attack_only):3d} (appear only during attacks)")
    print(f"  Normal-specific edges:  {len(normal_only):3d} (disappear during attacks)")
    print(f"  Common edges:           {len(common):3d} (baseline behavior)")
    print(f"  Total attack edges:     {G_attack.number_of_edges():3d}")
    print(f"  Total normal edges:     {G_normal.number_of_edges():3d}")
    
    # Calculate percentages
    attack_pct = len(attack_only) / G_attack.number_of_edges() * 100 if G_attack.number_of_edges() > 0 else 0
    normal_pct = len(normal_only) / G_normal.number_of_edges() * 100 if G_normal.number_of_edges() > 0 else 0
    
    print(f"\n  Attack-specific ratio:  {attack_pct:.1f}% of attack graph")
    print(f"  Normal-specific ratio:  {normal_pct:.1f}% of normal graph")
    
    # ========== ATTACK-SPECIFIC EDGES ==========
    print(f"\n🎯 ATTACK-SPECIFIC EDGES (ranked by importance):")
    
    # Calculate importance for each attack-specific edge
    edge_scores = []
    for edge in attack_only:
        importance, weight = get_edge_importance(G_attack, edge)
        edge_scores.append((edge, importance, weight))
    
    # Sort by weight (since importance might be 0 for many)
    edge_scores.sort(key=lambda x: abs(x[2]), reverse=True)
    
    # Print top 20
    print(f"\n  {'Rank':<6} {'Source':<30} {'Target':<30} {'Weight':<10}")
    print(f"  {'-'*6} {'-'*30} {'-'*30} {'-'*10}")
    
    for i, (edge, importance, weight) in enumerate(edge_scores[:20], 1):
        source, target = edge
        print(f"  {i:<6} {source:<30} {target:<30} {weight:>10.4f}")
    
    # Save full list
    edge_df = pd.DataFrame([
        {'rank': i, 'source': edge[0], 'target': edge[1], 'weight': w}
        for i, (edge, imp, w) in enumerate(edge_scores, 1)
    ])
    edge_csv = Path(OUTPUT_DIR) / f"{algo_name.lower().replace('-', '_')}_attack_specific_edges.csv"
    edge_df.to_csv(edge_csv, index=False)
    print(f"\n  ✓ Saved all {len(edge_scores)} attack-specific edges to {edge_csv}")
    
    # ========== WEIGHT CHANGES FOR COMMON EDGES ==========
    print(f"\n📈 WEIGHT CHANGES (common edges that change strength):")
    
    weight_changes = get_weight_changes(G_attack, G_normal, common)
    
    # Print top 10 largest changes
    print(f"\n  {'Rank':<6} {'Source':<28} {'Target':<28} {'Normal':<10} {'Attack':<10} {'Change':<10}")
    print(f"  {'-'*6} {'-'*28} {'-'*28} {'-'*10} {'-'*10} {'-'*10}")
    
    for i, change in enumerate(weight_changes[:10], 1):
        print(f"  {i:<6} {change['source']:<28} {change['target']:<28} "
              f"{change['normal_weight']:>10.4f} {change['attack_weight']:>10.4f} {change['change']:>10.4f}")
    
    # Save changes
    changes_df = pd.DataFrame(weight_changes)
    changes_csv = Path(OUTPUT_DIR) / f"{algo_name.lower().replace('-', '_')}_weight_changes.csv"
    changes_df.to_csv(changes_csv, index=False)
    print(f"\n  ✓ Saved {len(weight_changes)} weight changes to {changes_csv}")
    
    # ========== ATTACK CHAINS ==========
    print(f"\n🔗 ATTACK CHAINS (causal paths using attack-specific edges):")
    chains = find_attack_chains(G_attack, attack_only, max_length=5)
    
    print(f"  Found {len(chains)} attack chains (length 3-5 nodes)")
    
    if len(chains) > 0:
        # Show top 15 longest chains
        print(f"\n  Top 15 longest attack chains:")
        for i, chain in enumerate(chains[:15], 1):
            chain_str = ' → '.join(chain[:5])
            if len(chain) > 5:
                chain_str += ' → ...'
            print(f"  {i:2d}. [{len(chain)} nodes] {chain_str}")
        
        # Save all chains
        chain_df = pd.DataFrame([
            {'chain_id': i, 'length': len(chain), 'path': ' → '.join(chain)}
            for i, chain in enumerate(chains, 1)
        ])
        chain_csv = Path(OUTPUT_DIR) / f"{algo_name.lower().replace('-', '_')}_attack_chains.csv"
        chain_df.to_csv(chain_csv, index=False)
        print(f"\n  ✓ Saved all {len(chains)} chains to {chain_csv}")
    
    # ========== FEATURE CATEGORIZATION ==========
    attack_features = set()
    for edge in attack_only:
        attack_features.add(edge[0])
        attack_features.add(edge[1])
    
    categories = categorize_features(list(attack_features))
    
    print(f"\n📋 FEATURE CATEGORIES IN ATTACK-SPECIFIC EDGES:")
    for cat, feats in categories.items():
        if len(feats) > 0:
            print(f"  {cat.capitalize():15s}: {len(feats):2d} features")
            for feat in feats[:5]:
                print(f"    - {feat}")
            if len(feats) > 5:
                print(f"    ... and {len(feats)-5} more")
    
    # ========== VISUALIZATIONS ==========
    print(f"\n📊 Creating visualizations...")
    
    # Visualization 1: Attack-specific edges
    if len(attack_only) > 0:
        save_visualization(
            G_attack, 
            list(attack_only)[:50],  # Limit to 50 for readability
            f"{algo_name}: Top 50 Attack-Specific Causal Relationships",
            f"{algo_name.lower().replace('-', '_')}_attack_specific.png"
        )
    
    # Visualization 2: Edges that disappear during attacks
    if len(normal_only) > 0:
        save_visualization(
            G_normal,
            list(normal_only)[:50],
            f"{algo_name}: Top 50 Edges That Disappear During Attacks",
            f"{algo_name.lower().replace('-', '_')}_normal_only.png"
        )
    
    # Store results
    all_results[algo_name] = {
        'attack_specific': len(attack_only),
        'normal_specific': len(normal_only),
        'common': len(common),
        'attack_pct': attack_pct,
        'normal_pct': normal_pct,
        'chains': len(chains),
        'top_attack_edges': edge_scores[:20],
        'top_weight_changes': weight_changes[:20]
    }

# ========== COMPARISON BETWEEN ALGORITHMS ==========
print("\n" + "="*80)
print("ALGORITHM COMPARISON")
print("="*80)

print(f"\n{'Metric':<40} {'DAGMA':<20} {'DAGMA-DCE':<20}")
print(f"{'-'*40} {'-'*20} {'-'*20}")

metrics = [
    ('Attack-specific edges', 'attack_specific'),
    ('Normal-specific edges', 'normal_specific'),
    ('Common edges', 'common'),
    ('Attack-specific ratio (%)', 'attack_pct'),
    ('Attack chains found', 'chains')
]

for metric_name, key in metrics:
    dagma_val = all_results['DAGMA'][key]
    dce_val = all_results['DAGMA-DCE'][key]
    
    if 'pct' in key:
        print(f"{metric_name:<40} {dagma_val:>19.1f} {dce_val:>19.1f}")
    else:
        print(f"{metric_name:<40} {dagma_val:>19d} {dce_val:>19d}")

# ========== SAVE SUMMARY ==========
print("\n" + "="*80)
print("SAVING SUMMARY")
print("="*80)

summary = {
    'analysis_type': 'differential_causal_analysis',
    'comparison': 'Monday (normal) vs Thursday (attack)',
    'algorithms': {}
}

for algo_name in algorithms.keys():
    G_normal, _ = graphs[algo_name]['normal']
    G_attack, _ = graphs[algo_name]['attack']
    attack_only, normal_only, common = find_differential_edges(G_attack, G_normal)
    
    summary['algorithms'][algo_name] = {
        'normal_graph': {
            'nodes': G_normal.number_of_nodes(),
            'edges': G_normal.number_of_edges()
        },
        'attack_graph': {
            'nodes': G_attack.number_of_nodes(),
            'edges': G_attack.number_of_edges()
        },
        'differential': {
            'attack_specific_edges': len(attack_only),
            'normal_specific_edges': len(normal_only),
            'common_edges': len(common),
            'attack_specificity_pct': all_results[algo_name]['attack_pct'],
            'attack_chains': all_results[algo_name]['chains']
        }
    }

summary_path = Path(OUTPUT_DIR) / 'attack_signature_summary.json'
with open(summary_path, 'w') as f:
    json.dump(summary, f, indent=2)

print(f"✓ Saved summary: {summary_path}")

print("\n" + "="*80)
print("✅ ATTACK SIGNATURE ANALYSIS COMPLETE!")
print("="*80)
print(f"\nOutput directory: {OUTPUT_DIR}/")
print("\nGenerated files:")
print("  For each algorithm (DAGMA, DAGMA-DCE):")
print("    - *_attack_specific_edges.csv (ranked attack-specific edges)")
print("    - *_weight_changes.csv (weight changes for common edges)")
print("    - *_attack_chains.csv (causal attack paths)")
print("    - *_attack_specific.png (visualization)")
print("    - *_normal_only.png (edges that disappear)")
print("  Overall:")
print("    - attack_signature_summary.json (summary statistics)")
print(f"    - {log_file.name} (complete analysis log)")
print(f"\n⏱️  Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)
print(f"\n✓ Full analysis log saved to: {log_file}")