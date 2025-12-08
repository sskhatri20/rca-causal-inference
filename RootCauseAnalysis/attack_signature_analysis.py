"""
Attack Signature Detection via Differential Causal Analysis
============================================================

Compares normal (Monday) vs attack (Thursday) causal graphs to identify
attack-specific causal relationships and attack chains.

Features:
- 3 ranking methods for attack-specific edges (weight, importance, combined)
- Normal-specific edges analysis (edges that disappear during attacks)
- Fixed feature categorization based on CICIDS2017 semantics
- Full propagation chains with edge labeling (attack vs common)
- Chain length distribution analysis (max_length=10)
- Comprehensive logging

Author: Prantik Paul
Date: December 2025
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

def find_attack_propagation_chains(G_attack, attack_only_edges, max_length=10):
    """
    Find causal propagation chains through the full attack graph that include
    at least one attack-specific edge.
    
    Args:
        G_attack: Full attack graph
        attack_only_edges: Set of edges unique to attack
        max_length: Maximum chain length to search (default: 10 nodes)
    
    Returns:
        List of chain dictionaries with edge labeling
    """
    if len(attack_only_edges) == 0:
        return []
    
    chains = []
    
    # Find all simple paths in the FULL attack graph
    for source in G_attack.nodes():
        for target in G_attack.nodes():
            if source != target:
                try:
                    for path in nx.all_simple_paths(G_attack, source, target, cutoff=max_length):
                        if len(path) >= 3:  # At least 3 nodes (2 edges)
                            # Convert path to edges
                            path_edges = [(path[i], path[i+1]) for i in range(len(path)-1)]
                            
                            # Keep only if path includes at least one attack-specific edge
                            if any(edge in attack_only_edges for edge in path_edges):
                                # Count attack vs common edges
                                attack_count = sum(1 for e in path_edges if e in attack_only_edges)
                                common_count = len(path_edges) - attack_count
                                attack_pct = (attack_count / len(path_edges) * 100) if path_edges else 0
                                
                                # Label each edge type
                                edge_sequence = []
                                for e in path_edges:
                                    if e in attack_only_edges:
                                        edge_sequence.append('attack')
                                    else:
                                        edge_sequence.append('common')
                                
                                chains.append({
                                    'path': path,
                                    'length': len(path),
                                    'attack_edges': attack_count,
                                    'common_edges': common_count,
                                    'attack_pct': attack_pct,
                                    'edge_sequence': edge_sequence,
                                    'start_feature': path[0],
                                    'end_feature': path[-1]
                                })
                except nx.NetworkXNoPath:
                    continue
    
    # Remove duplicate chains
    unique_chains = []
    seen = set()
    for chain in chains:
        chain_tuple = tuple(chain['path'])
        if chain_tuple not in seen:
            unique_chains.append(chain)
            seen.add(chain_tuple)
    
    return sorted(unique_chains, key=lambda x: x['length'], reverse=True)

def get_edge_importance(G, edge):
    """
    Calculate edge importance based on betweenness centrality and weight
    
    Returns:
        importance: Edge betweenness centrality (0-1, measures how critical edge is for network flow)
        weight: Absolute causal strength
    """
    source, target = edge
    
    # Edge betweenness centrality
    try:
        edge_betweenness = nx.edge_betweenness_centrality(G, weight='weight')
        importance = edge_betweenness.get(edge, 0)
    except:
        importance = 0
    
    # Weight from graph
    weight = abs(G[source][target].get('weight', 0))
    
    return importance, weight

def rank_edges_three_methods(G, edges):
    """
    Rank edges using three methods:
    1. Weight only (causal strength)
    2. Betweenness centrality only (network importance)
    3. Combined score (normalized sum of both)
    
    Returns three sorted lists with scores
    """
    # Calculate all scores
    edge_data = []
    for edge in edges:
        importance, weight = get_edge_importance(G, edge)
        edge_data.append({
            'edge': edge,
            'source': edge[0],
            'target': edge[1],
            'betweenness': importance,
            'weight': weight,
            'abs_weight': abs(weight)
        })
    
    if len(edge_data) == 0:
        return [], [], []
    
    # Normalize scores to 0-1 range for combined score
    max_betweenness = max([e['betweenness'] for e in edge_data]) if edge_data else 1
    max_weight = max([e['abs_weight'] for e in edge_data]) if edge_data else 1
    
    for e in edge_data:
        e['norm_betweenness'] = e['betweenness'] / max_betweenness if max_betweenness > 0 else 0
        e['norm_weight'] = e['abs_weight'] / max_weight if max_weight > 0 else 0
        # Combined score: 50% betweenness + 50% weight
        e['combined_score'] = 0.5 * e['norm_betweenness'] + 0.5 * e['norm_weight']
    
    # Sort by each method
    by_weight = sorted(edge_data, key=lambda x: x['abs_weight'], reverse=True)
    by_importance = sorted(edge_data, key=lambda x: x['betweenness'], reverse=True)
    by_combined = sorted(edge_data, key=lambda x: x['combined_score'], reverse=True)
    
    return by_weight, by_importance, by_combined

def categorize_features(features):
    """
    Categorize CICIDS2017 features by network semantics
    
    Categories:
    - temporal: Time-based measurements (duration, IAT, idle, active times)
    - volume: Byte/packet counts and sizes
    - rate: Per-second metrics and ratios
    - statistical: Derived statistics (mean, std, max, min, variance)
    - flags: TCP flags
    - network: Protocol-level features (ports, windows)
    - other: Everything else
    """
    categories = {
        'temporal': [],
        'volume': [],
        'rate': [],
        'statistical': [],
        'flags': [],
        'network': [],
        'other': []
    }
    
    for feat in features:
        feat_lower = feat.lower()
        
        # FLAGS - check first (most specific)
        if 'flag' in feat_lower:
            categories['flags'].append(feat)
        
        # TEMPORAL - Time-based features
        elif ('iat' in feat_lower or 
              'idle' in feat_lower or 
              'active' in feat_lower or 
              'duration' in feat_lower or
              'ts_unix' in feat_lower or
              'time' in feat_lower):
            categories['temporal'].append(feat)
        
        # RATE - Per-second features and ratios
        elif (feat_lower.endswith('_s') or 'ratio' in feat_lower):
            categories['rate'].append(feat)
        
        # NETWORK - Protocol-specific features
        elif ('port' in feat_lower or 
              'init_win' in feat_lower or
              'ece' in feat_lower):
            categories['network'].append(feat)
        
        # VOLUME - Bytes, packets, lengths, sizes
        elif ('bytes' in feat_lower or 
              'packet' in feat_lower or 
              'length' in feat_lower or 
              'size' in feat_lower or
              'total' in feat_lower):
            # Further categorize into volume vs statistical
            if ('mean' in feat_lower or 'std' in feat_lower or 
                'max' in feat_lower or 'min' in feat_lower or 
                'variance' in feat_lower or 'avg' in feat_lower):
                categories['statistical'].append(feat)
            else:
                categories['volume'].append(feat)
        
        # STATISTICAL - Pure statistical features
        elif ('mean' in feat_lower or 'std' in feat_lower or 
              'max' in feat_lower or 'min' in feat_lower or 
              'variance' in feat_lower or 'avg' in feat_lower):
            categories['statistical'].append(feat)
        
        # OTHER - Catch-all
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
    
    # Node colors by category
    if node_colors_map:
        node_colors = [node_colors_map.get(node, 'lightgray') for node in G_viz.nodes()]
    else:
        node_colors = []
        for node in G_viz.nodes():
            if 'flag' in node.lower():
                node_colors.append('red')
            elif node.lower().endswith('_s'):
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
    
    # Initialize results dictionary for this algorithm
    all_results[algo_name] = {}
    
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
    
    # ========== ATTACK-SPECIFIC EDGES - THREE RANKING METHODS ==========
    print(f"\n🎯 ATTACK-SPECIFIC EDGES - THREE RANKING METHODS:")
    print(f"\n{'='*80}")
    
    # Calculate all three rankings
    by_weight, by_importance, by_combined = rank_edges_three_methods(G_attack, attack_only)
    
    # ========== METHOD 1: WEIGHT ONLY ==========
    print(f"\n📊 METHOD 1: RANKED BY WEIGHT (Causal Strength)")
    print(f"{'='*80}")
    print(f"Interpretation: Edges with strongest causal influence")
    print(f"\n  {'Rank':<6} {'Source':<30} {'Target':<30} {'Weight':<10}")
    print(f"  {'-'*6} {'-'*30} {'-'*30} {'-'*10}")
    
    for i, edge_info in enumerate(by_weight[:20], 1):
        print(f"  {i:<6} {edge_info['source']:<30} {edge_info['target']:<30} {edge_info['weight']:>10.4f}")
    
    # Save
    df_weight = pd.DataFrame([
        {
            'rank': i,
            'source': e['source'],
            'target': e['target'],
            'weight': e['weight'],
            'abs_weight': e['abs_weight']
        }
        for i, e in enumerate(by_weight, 1)
    ])
    csv_weight = Path(OUTPUT_DIR) / f"{algo_name.lower().replace('-', '_')}_attack_edges_by_weight.csv"
    df_weight.to_csv(csv_weight, index=False)
    print(f"\n  ✓ Saved {len(by_weight)} edges to {csv_weight.name}")
    
    # ========== METHOD 2: BETWEENNESS CENTRALITY ==========
    print(f"\n📊 METHOD 2: RANKED BY BETWEENNESS CENTRALITY (Network Importance)")
    print(f"{'='*80}")
    print(f"Interpretation: Edges critical for information flow (bottlenecks)")
    print(f"\n  {'Rank':<6} {'Source':<30} {'Target':<30} {'Betweenness':<12} {'Weight':<10}")
    print(f"  {'-'*6} {'-'*30} {'-'*30} {'-'*12} {'-'*10}")
    
    for i, edge_info in enumerate(by_importance[:20], 1):
        print(f"  {i:<6} {edge_info['source']:<30} {edge_info['target']:<30} "
              f"{edge_info['betweenness']:>12.6f} {edge_info['weight']:>10.4f}")
    
    # Save
    df_importance = pd.DataFrame([
        {
            'rank': i,
            'source': e['source'],
            'target': e['target'],
            'betweenness': e['betweenness'],
            'weight': e['weight']
        }
        for i, e in enumerate(by_importance, 1)
    ])
    csv_importance = Path(OUTPUT_DIR) / f"{algo_name.lower().replace('-', '_')}_attack_edges_by_importance.csv"
    df_importance.to_csv(csv_importance, index=False)
    print(f"\n  ✓ Saved {len(by_importance)} edges to {csv_importance.name}")
    
    # ========== METHOD 3: COMBINED SCORE ==========
    print(f"\n📊 METHOD 3: RANKED BY COMBINED SCORE (Weight + Importance)")
    print(f"{'='*80}")
    print(f"Interpretation: Edges that are both strong AND critical")
    print(f"Combined Score = 50% normalized betweenness + 50% normalized weight")
    print(f"\n  {'Rank':<6} {'Source':<30} {'Target':<30} {'Combined':<10} {'Weight':<10} {'Between.':<10}")
    print(f"  {'-'*6} {'-'*30} {'-'*30} {'-'*10} {'-'*10} {'-'*10}")
    
    for i, edge_info in enumerate(by_combined[:20], 1):
        print(f"  {i:<6} {edge_info['source']:<30} {edge_info['target']:<30} "
              f"{edge_info['combined_score']:>10.4f} {edge_info['weight']:>10.4f} {edge_info['betweenness']:>10.6f}")
    
    # Save
    df_combined = pd.DataFrame([
        {
            'rank': i,
            'source': e['source'],
            'target': e['target'],
            'combined_score': e['combined_score'],
            'weight': e['weight'],
            'betweenness': e['betweenness'],
            'norm_weight': e['norm_weight'],
            'norm_betweenness': e['norm_betweenness']
        }
        for i, e in enumerate(by_combined, 1)
    ])
    csv_combined = Path(OUTPUT_DIR) / f"{algo_name.lower().replace('-', '_')}_attack_edges_by_combined.csv"
    df_combined.to_csv(csv_combined, index=False)
    print(f"\n  ✓ Saved {len(by_combined)} edges to {csv_combined.name}")
    
    # ========== NORMAL-SPECIFIC EDGES (DISAPPEAR DURING ATTACKS) ==========
    print(f"\n🔻 NORMAL-SPECIFIC EDGES (disappear during attacks):")
    print(f"{'='*80}")
    
    if len(normal_only) > 0:
        # Rank by weight in normal graph
        normal_edge_data = []
        for edge in normal_only:
            importance, weight = get_edge_importance(G_normal, edge)
            normal_edge_data.append({
                'edge': edge,
                'source': edge[0],
                'target': edge[1],
                'normal_weight': weight,
                'betweenness': importance
            })
        
        # Sort by absolute weight
        normal_edge_data.sort(key=lambda x: abs(x['normal_weight']), reverse=True)
        
        print(f"\nTotal: {len(normal_only)} edges")
        print(f"\n  {'Rank':<6} {'Source':<30} {'Target':<30} {'Normal Weight':<14} {'Betweenness':<12}")
        print(f"  {'-'*6} {'-'*30} {'-'*30} {'-'*14} {'-'*12}")
        
        for i, edge_info in enumerate(normal_edge_data[:20], 1):
            print(f"  {i:<6} {edge_info['source']:<30} {edge_info['target']:<30} "
                  f"{edge_info['normal_weight']:>14.4f} {edge_info['betweenness']:>12.6f}")
        
        # Save
        df_normal = pd.DataFrame([
            {
                'rank': i,
                'source': e['source'],
                'target': e['target'],
                'normal_weight': e['normal_weight'],
                'betweenness': e['betweenness']
            }
            for i, e in enumerate(normal_edge_data, 1)
        ])
        csv_normal = Path(OUTPUT_DIR) / f"{algo_name.lower().replace('-', '_')}_normal_specific_edges.csv"
        df_normal.to_csv(csv_normal, index=False)
        print(f"\n  ✓ Saved {len(normal_edge_data)} edges to {csv_normal.name}")
        
        # Categorize features in normal-specific edges
        normal_features = set()
        for edge in normal_only:
            normal_features.add(edge[0])
            normal_features.add(edge[1])
        
        normal_categories = categorize_features(list(normal_features))
        
        print(f"\n📋 Feature Categories in Normal-Specific Edges:")
        for cat, feats in normal_categories.items():
            if len(feats) > 0:
                pct = len(feats) / len(normal_features) * 100 if normal_features else 0
                print(f"  {cat.capitalize():15s}: {len(feats):2d} features ({pct:5.1f}%)")
                for feat in sorted(feats)[:3]:
                    print(f"    - {feat}")
                if len(feats) > 3:
                    print(f"    ... and {len(feats)-3} more")
    else:
        print(f"\nNo normal-specific edges found")
    
    # ========== WEIGHT CHANGES FOR COMMON EDGES ==========
    print(f"\n📈 WEIGHT CHANGES (common edges that change strength):")
    print(f"{'='*80}")
    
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
    print(f"\n  ✓ Saved {len(weight_changes)} weight changes to {changes_csv.name}")
    
    # ========== ATTACK PROPAGATION CHAINS ==========
    print(f"\n🔗 ATTACK PROPAGATION CHAINS (full causal paths with edge labeling):")
    print(f"{'='*80}")
    chains = find_attack_propagation_chains(G_attack, attack_only, max_length=10)
    
    print(f"  Found {len(chains)} attack propagation chains (length 3-10 nodes)")
    
    if len(chains) > 0:
        # ========== CHAIN COMPOSITION ANALYSIS ==========
        print(f"\n📊 Chain Composition:")
        pure_attack = [c for c in chains if c['attack_pct'] == 100]
        mostly_attack = [c for c in chains if 70 <= c['attack_pct'] < 100]
        mixed = [c for c in chains if 30 <= c['attack_pct'] < 70]
        mostly_common = [c for c in chains if c['attack_pct'] < 30]
        
        print(f"  Pure attack (100%):        {len(pure_attack):3d} chains ({len(pure_attack)/len(chains)*100:5.1f}%)")
        print(f"  Mostly attack (70-99%):    {len(mostly_attack):3d} chains ({len(mostly_attack)/len(chains)*100:5.1f}%)")
        print(f"  Mixed (30-69%):            {len(mixed):3d} chains ({len(mixed)/len(chains)*100:5.1f}%)")
        print(f"  Mostly common (<30%):      {len(mostly_common):3d} chains ({len(mostly_common)/len(chains)*100:5.1f}%)")
        
        # ========== CHAIN LENGTH DISTRIBUTION ==========
        print(f"\n📊 Chain Length Distribution:")
        chain_length_dist = {}
        for chain in chains:
            length = chain['length']
            if length not in chain_length_dist:
                chain_length_dist[length] = []
            chain_length_dist[length].append(chain)
        
        print(f"\n  {'Length':<10} {'Count':<10} {'Percentage':<12}")
        print(f"  {'-'*10} {'-'*10} {'-'*12}")
        for length in sorted(chain_length_dist.keys()):
            count = len(chain_length_dist[length])
            pct = count / len(chains) * 100
            print(f"  {length} nodes   {count:<10} {pct:>10.1f}%")
        
        # Statistics
        avg_length = sum(c['length'] for c in chains) / len(chains)
        median_length = sorted([c['length'] for c in chains])[len(chains)//2]
        max_length_found = max(c['length'] for c in chains)
        min_length_found = min(c['length'] for c in chains)
        
        # Average length by composition
        avg_pure = sum(c['length'] for c in pure_attack) / len(pure_attack) if pure_attack else 0
        avg_mixed = sum(c['length'] for c in mixed) / len(mixed) if mixed else 0
        
        print(f"\n  Chain Length Statistics:")
        print(f"    Overall average:     {avg_length:.2f} nodes")
        print(f"    Median length:       {median_length} nodes")
        print(f"    Range:               {min_length_found}-{max_length_found} nodes")
        if pure_attack:
            print(f"    Pure attack avg:     {avg_pure:.2f} nodes")
        if mixed:
            print(f"    Mixed chains avg:    {avg_mixed:.2f} nodes")
        
        # Show longest chains (top 5)
        print(f"\n  🏆 Top 5 Longest Attack Propagation Chains:")
        for i, chain in enumerate(chains[:5], 1):
            path_str = ' → '.join(chain['path'][:8])
            if chain['length'] > 8:
                path_str += f' → ... ({chain["length"]-8} more)'
            edge_comp = f"{chain['attack_edges']} attack, {chain['common_edges']} common"
            print(f"  {i}. [{chain['length']} nodes, {edge_comp}] {path_str}")
        
        # Show example chains by composition
        if pure_attack:
            print(f"\n  📌 Example Pure Attack Chain (100% attack edges):")
            example = pure_attack[0]
            print(f"    {' → '.join(example['path'])}")
        
        if mixed:
            print(f"\n  📌 Example Mixed Propagation Chain:")
            example = mixed[0]
            path_with_labels = []
            for i, node in enumerate(example['path']):
                if i < len(example['edge_sequence']):
                    label = '(A)' if example['edge_sequence'][i] == 'attack' else '(C)'
                    path_with_labels.append(f"{node}{label}")
                else:
                    path_with_labels.append(node)
            print(f"    {' → '.join(path_with_labels)}")
            print(f"    Legend: (A)=attack edge, (C)=common edge")
        
        # Save all chains with full details
        chain_df = pd.DataFrame([
            {
                'chain_id': i,
                'length': c['length'],
                'path': ' → '.join(c['path']),
                'attack_edges': c['attack_edges'],
                'common_edges': c['common_edges'],
                'attack_pct': c['attack_pct'],
                'edge_sequence': ','.join(c['edge_sequence']),
                'start_feature': c['start_feature'],
                'end_feature': c['end_feature']
            }
            for i, c in enumerate(chains, 1)
        ])
        chain_csv = Path(OUTPUT_DIR) / f"{algo_name.lower().replace('-', '_')}_attack_propagation_chains.csv"
        chain_df.to_csv(chain_csv, index=False)
        print(f"\n  ✓ Saved all {len(chains)} chains to {chain_csv.name}")
        
        # Save distribution summary
        dist_df = pd.DataFrame([
            {
                'length': length,
                'count': len(chain_list),
                'percentage': len(chain_list)/len(chains)*100
            }
            for length, chain_list in sorted(chain_length_dist.items())
        ])
        dist_csv = Path(OUTPUT_DIR) / f"{algo_name.lower().replace('-', '_')}_chain_length_distribution.csv"
        dist_df.to_csv(dist_csv, index=False)
        print(f"  ✓ Saved chain length distribution to {dist_csv.name}")
        
        # Store for comparison
        all_results[algo_name]['chain_length_dist'] = chain_length_dist
        all_results[algo_name]['avg_chain_length'] = avg_length
        all_results[algo_name]['max_chain_length'] = max_length_found
        all_results[algo_name]['pure_attack_chains'] = len(pure_attack)
        all_results[algo_name]['mixed_chains'] = len(mixed)
    else:
        all_results[algo_name]['chain_length_dist'] = {}
        all_results[algo_name]['avg_chain_length'] = 0
        all_results[algo_name]['max_chain_length'] = 0
        all_results[algo_name]['pure_attack_chains'] = 0
        all_results[algo_name]['mixed_chains'] = 0
    
    # ========== FEATURE CATEGORIZATION IN ATTACK-SPECIFIC EDGES ==========
    attack_features = set()
    for edge in attack_only:
        attack_features.add(edge[0])
        attack_features.add(edge[1])
    
    categories = categorize_features(list(attack_features))
    
    print(f"\n📋 FEATURE CATEGORIES IN ATTACK-SPECIFIC EDGES:")
    print(f"{'='*80}")
    for cat, feats in categories.items():
        if len(feats) > 0:
            pct = len(feats) / len(attack_features) * 100 if attack_features else 0
            print(f"  {cat.capitalize():15s}: {len(feats):2d} features ({pct:5.1f}%)")
            for feat in sorted(feats)[:5]:
                print(f"    - {feat}")
            if len(feats) > 5:
                print(f"    ... and {len(feats)-5} more")
    
    # ========== VISUALIZATIONS ==========
    print(f"\n📊 Creating visualizations...")
    
    # Visualization 1: Attack-specific edges (top 50 by combined score)
    if len(attack_only) > 0:
        top_edges_combined = [e['edge'] for e in by_combined[:50]]
        save_visualization(
            G_attack,
            top_edges_combined,
            f"{algo_name}: Top 50 Attack Signatures (by Combined Score)",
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
    
    # Store results (update existing dict to preserve chain data)
    all_results[algo_name].update({
        'attack_specific': len(attack_only),
        'normal_specific': len(normal_only),
        'common': len(common),
        'attack_pct': attack_pct,
        'normal_pct': normal_pct,
        'chains': len(chains) if chains else 0,
        'top_by_weight': by_weight[:20],
        'top_by_importance': by_importance[:20],
        'top_by_combined': by_combined[:20],
        'top_weight_changes': weight_changes[:20]
    })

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
    ('Attack chains found', 'chains'),
    ('Pure attack chains', 'pure_attack_chains'),
    ('Mixed chains', 'mixed_chains'),
    ('Average chain length', 'avg_chain_length'),
    ('Longest chain (nodes)', 'max_chain_length')
]

for metric_name, key in metrics:
    dagma_val = all_results['DAGMA'][key]
    dce_val = all_results['DAGMA-DCE'][key]
    
    if 'pct' in key or 'avg' in key:
        print(f"{metric_name:<40} {dagma_val:>19.2f} {dce_val:>19.2f}")
    else:
        print(f"{metric_name:<40} {dagma_val:>19d} {dce_val:>19d}")

# Chain length distribution comparison
if all_results['DAGMA']['chains'] > 0 or all_results['DAGMA-DCE']['chains'] > 0:
    print(f"\n{'='*80}")
    print("CHAIN LENGTH DISTRIBUTION COMPARISON")
    print(f"{'='*80}")
    
    # Get all unique lengths
    all_lengths = set()
    all_lengths.update(all_results['DAGMA']['chain_length_dist'].keys())
    all_lengths.update(all_results['DAGMA-DCE']['chain_length_dist'].keys())
    
    print(f"\n{'Length':<10} {'DAGMA Count':<15} {'DAGMA %':<12} {'DCE Count':<15} {'DCE %':<12}")
    print(f"{'-'*10} {'-'*15} {'-'*12} {'-'*15} {'-'*12}")
    
    for length in sorted(all_lengths):
        dagma_chains = all_results['DAGMA']['chain_length_dist'].get(length, [])
        dce_chains = all_results['DAGMA-DCE']['chain_length_dist'].get(length, [])
        
        dagma_count = len(dagma_chains)
        dce_count = len(dce_chains)
        
        dagma_pct = (dagma_count / all_results['DAGMA']['chains'] * 100) if all_results['DAGMA']['chains'] > 0 else 0
        dce_pct = (dce_count / all_results['DAGMA-DCE']['chains'] * 100) if all_results['DAGMA-DCE']['chains'] > 0 else 0
        
        print(f"{length} nodes   {dagma_count:<15} {dagma_pct:>10.1f}%  {dce_count:<15} {dce_pct:>10.1f}%")
    
    print(f"\n💡 Interpretation:")
    if all_results['DAGMA']['avg_chain_length'] > all_results['DAGMA-DCE']['avg_chain_length']:
        diff = all_results['DAGMA']['avg_chain_length'] - all_results['DAGMA-DCE']['avg_chain_length']
        print(f"  DAGMA finds longer chains on average ({all_results['DAGMA']['avg_chain_length']:.2f} vs {all_results['DAGMA-DCE']['avg_chain_length']:.2f} nodes, +{diff:.2f})")
        print(f"  → DAGMA may capture more complex, multi-hop attack propagation")
    elif all_results['DAGMA']['avg_chain_length'] < all_results['DAGMA-DCE']['avg_chain_length']:
        diff = all_results['DAGMA-DCE']['avg_chain_length'] - all_results['DAGMA']['avg_chain_length']
        print(f"  DAGMA-DCE finds longer chains on average ({all_results['DAGMA-DCE']['avg_chain_length']:.2f} vs {all_results['DAGMA']['avg_chain_length']:.2f} nodes, +{diff:.2f})")
        print(f"  → DAGMA-DCE may capture more complex, multi-hop attack propagation")
    else:
        print(f"  Both algorithms find similar average chain lengths ({all_results['DAGMA']['avg_chain_length']:.2f} nodes)")
        print(f"  → Consistent attack propagation patterns across both methods")

# ========== SAVE SUMMARY ==========
print("\n" + "="*80)
print("SAVING SUMMARY")
print("="*80)

summary = {
    'analysis_type': 'differential_causal_analysis',
    'comparison': 'Monday (normal) vs Thursday (attack)',
    'ranking_methods': {
        'weight': 'Ranked by causal strength (absolute weight)',
        'importance': 'Ranked by betweenness centrality (network criticality)',
        'combined': 'Ranked by combined score (50% weight + 50% betweenness)'
    },
    'chain_analysis': 'Full propagation chains with edge labeling (attack vs common)',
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
            'attack_chains': all_results[algo_name]['chains'],
            'pure_attack_chains': all_results[algo_name]['pure_attack_chains'],
            'mixed_chains': all_results[algo_name]['mixed_chains'],
            'avg_chain_length': all_results[algo_name]['avg_chain_length'],
            'max_chain_length': all_results[algo_name]['max_chain_length']
        }
    }

summary_path = Path(OUTPUT_DIR) / 'attack_signature_summary.json'
with open(summary_path, 'w') as f:
    json.dump(summary, f, indent=2)

print(f"✓ Saved summary: {summary_path.name}")

print("\n" + "="*80)
print("✅ ATTACK SIGNATURE ANALYSIS COMPLETE!")
print("="*80)
print(f"\nOutput directory: {OUTPUT_DIR}/")
print("\nGenerated files:")
print("  For each algorithm (DAGMA, DAGMA-DCE):")
print("    Attack-Specific Edges:")
print("      - *_attack_edges_by_weight.csv (Method 1: ranked by causal strength)")
print("      - *_attack_edges_by_importance.csv (Method 2: ranked by network criticality)")
print("      - *_attack_edges_by_combined.csv (Method 3: ranked by combined score)")
print("    Normal-Specific Edges:")
print("      - *_normal_specific_edges.csv (edges that disappear, with categorization)")
print("    Common Edges:")
print("      - *_weight_changes.csv (weight changes for baseline edges)")
print("    Attack Chains:")
print("      - *_attack_propagation_chains.csv (full paths with edge labeling)")
print("      - *_chain_length_distribution.csv (chain length statistics)")
print("    Visualizations:")
print("      - *_attack_specific.png (top 50 attack signatures)")
print("      - *_normal_only.png (edges that disappear)")
print("  Overall:")
print("    - attack_signature_summary.json (summary statistics)")
print(f"    - {log_file.name} (complete analysis log)")
print(f"\n⏱️  Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)
print(f"\n✓ Full analysis log saved to: {log_file}")