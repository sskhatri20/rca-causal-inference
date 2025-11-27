"""
Leave-One-Variable-Out (LOVO) Cross-Validation for Causal Discovery
Based on: "Cross-validating causal discovery via Leave-One-Variable-Out" (arXiv:2411.05625)

Validates NOTEARS-discovered graphs by testing if marginal graphs can predict
relationships between excluded variable pairs.
"""

import numpy as np
import pandas as pd
import networkx as nx
from causalnex.structure.notears import from_numpy
import time
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime

# ====================================================================
# CONFIGURATION
# ====================================================================
MAX_VARS = 30  # Number of variables to use
NUM_PAIRS_TO_TEST = 20  # Number of (X,Y) pairs to evaluate
MAX_SAMPLES = 80000  # Data samples for each LOVO run
RANDOM_SEED = 42

# NOTEARS parameters (match your run_notears_cicids.py)
NOTEARS_MAX_ITER = 500
NOTEARS_H_TOL = 1e-8
NOTEARS_W_THRESHOLD = 0.5

# Output directory
OUTPUT_DIR = 'lovo_results'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ====================================================================
# HELPER FUNCTIONS
# ====================================================================

def load_data(max_vars=20, max_samples=5000):
    """Load preprocessed CICIDS2017 data with variance-based feature selection"""
    print(f"Loading data with {max_vars} variables, {max_samples} samples...")
    
    data_path = 'data/curated/CICIDS2017_continuous.parquet'
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data not found: {data_path}. Run curate_continuous.py first.")
    
    df = pd.read_parquet(data_path)
    
    # Remove label column if present
    if 'Label' in df.columns:
        df = df.drop(columns=['Label'])
    if 'label_text' in df.columns:
        df = df.drop(columns=['label_text'])
    if 'label' in df.columns:
        df = df.drop(columns=['label'])
    if 'ts_unix' in df.columns:
        df = df.drop(columns=['ts_unix'])
    
    # Select only numeric columns
    df = df.select_dtypes(include=['number'])
    
    # VARIANCE-BASED FEATURE SELECTION (matches run_notears_cicids.py)
    print(f"Selecting top {max_vars} features by variance...")
    if len(df.columns) > max_vars:
        variances = df.var()
        top_features = variances.nlargest(max_vars).index.tolist()
        df = df[top_features]
    
    print(f"Selected features: {list(df.columns)}")
    
    # Sample rows
    if len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=RANDOM_SEED)
    
    # Standardize data (z-score normalization) - matches run_notears preprocessing
    print("Standardizing data...")
    df = (df - df.mean()) / (df.std() + 1e-10)
    df = df.fillna(0)
    
    # Clean any remaining issues
    df = df.replace([np.inf, -np.inf], 0)
    
    print(f"Loaded data shape: {df.shape}")
    print(f"Data range: [{df.min().min():.2f}, {df.max().max():.2f}]")
    
    return df


def run_notears(X_data, var_names):
    """Run NOTEARS algorithm on given data using CausalNex"""
    # Run NOTEARS via CausalNex
    sm = from_numpy(
        X_data,
        max_iter=NOTEARS_MAX_ITER,
        h_tol=NOTEARS_H_TOL,
        w_threshold=NOTEARS_W_THRESHOLD
    )
    
    # Extract adjacency matrix from StructureModel
    n_vars = len(var_names)
    W_est = np.zeros((n_vars, n_vars))
    
    for i, source in enumerate(var_names):
        for j, target in enumerate(var_names):
            if sm.has_edge(source, target):
                # Get edge weight
                weight = sm.edges[source, target].get('weight', 1.0)
                W_est[i, j] = weight
    
    # Ensure DAG by removing cycles if present
    G = nx.DiGraph(W_est)
    if not nx.is_directed_acyclic_graph(G):
        print("  Warning: Non-DAG detected, removing weakest edges in cycles...")
        while not nx.is_directed_acyclic_graph(G):
            try:
                cycle = nx.find_cycle(G)
                weakest_edge = min(cycle, key=lambda e: abs(W_est[e[0], e[1]]))
                W_est[weakest_edge[0], weakest_edge[1]] = 0
                G = nx.DiGraph(W_est)
            except nx.NetworkXNoCycle:
                break
    
    return W_est


def get_parents_from_graph(W, target_idx):
    """Get parent node indices for a target variable"""
    parents = np.where(W[:, target_idx] != 0)[0]
    return parents


def predict_via_parent_adjustment(data, marginal_graph_X, marginal_graph_Y, x_idx, y_idx):
    """
    Predict Y from X using parent adjustment from marginal graphs.
    
    If we can identify parents of Y from the marginal graphs, we use them
    as adjustment set for prediction.
    
    Returns: predictions, actual_y, prediction_error
    """
    n_samples = len(data)
    
    # Get parents of Y from marginal graph containing Y
    y_parents = get_parents_from_graph(marginal_graph_Y, y_idx)
    
    # Remove X from y_parents if present (X is excluded in this test)
    y_parents = y_parents[y_parents != x_idx]
    
    if len(y_parents) == 0:
        # No parents found, use simple linear regression X -> Y
        X_train = data[:, x_idx].reshape(-1, 1)
        Y_train = data[:, y_idx]
        
        # Simple linear fit
        X_mean = np.mean(X_train)
        Y_mean = np.mean(Y_train)
        
        if np.std(X_train) < 1e-10:
            # X is constant, predict mean of Y
            predictions = np.full(n_samples, Y_mean)
        else:
            beta = np.sum((X_train.flatten() - X_mean) * (Y_train - Y_mean)) / np.sum((X_train.flatten() - X_mean)**2)
            alpha = Y_mean - beta * X_mean
            predictions = alpha + beta * X_train.flatten()
    else:
        # Use parent adjustment: regress Y on [X, parents(Y)]
        parent_indices = list(y_parents)
        predictor_indices = [x_idx] + parent_indices
        
        X_train = data[:, predictor_indices]
        Y_train = data[:, y_idx]
        
        # Linear regression with multiple predictors
        try:
            # Add intercept
            X_train_with_intercept = np.column_stack([np.ones(n_samples), X_train])
            
            # Solve normal equations
            coeffs = np.linalg.lstsq(X_train_with_intercept, Y_train, rcond=None)[0]
            
            # Predict
            predictions = X_train_with_intercept @ coeffs
        except np.linalg.LinAlgError:
            # Fall back to mean prediction if regression fails
            predictions = np.full(n_samples, np.mean(Y_train))
    
    # Compute prediction error (MSE)
    actual_y = data[:, y_idx]
    mse = np.mean((predictions - actual_y)**2)
    
    return predictions, actual_y, mse


def lovo_test_pair(data, x_idx, y_idx, var_names):
    """
    Perform LOVO test for a single (X, Y) pair.
    
    Steps:
    1. Create marginal datasets: {X, Z} and {Y, Z}
    2. Run NOTEARS on each marginal dataset
    3. Predict Y from X using marginal graphs
    4. Compute prediction error
    
    Returns: LOVO prediction error (MSE)
    """
    n_vars = data.shape[1]
    all_indices = np.arange(n_vars)
    
    # Indices for Z (all variables except X and Y)
    z_indices = all_indices[(all_indices != x_idx) & (all_indices != y_idx)]
    
    print(f"\n  Testing pair: {var_names[x_idx]} (X) -> {var_names[y_idx]} (Y)")
    print(f"    Z variables: {len(z_indices)}")
    
    # Create marginal datasets
    x_z_indices = np.concatenate([[x_idx], z_indices])
    y_z_indices = np.concatenate([[y_idx], z_indices])
    
    data_X_Z = data[:, x_z_indices]
    data_Y_Z = data[:, y_z_indices]
    
    # Run NOTEARS on marginal datasets
    print("    Running NOTEARS on {X, Z}...")
    start_time = time.time()
    W_X_Z = run_notears(data_X_Z, [var_names[i] for i in x_z_indices])
    print(f"      Completed in {time.time() - start_time:.2f}s")
    
    print("    Running NOTEARS on {Y, Z}...")
    start_time = time.time()
    W_Y_Z = run_notears(data_Y_Z, [var_names[i] for i in y_z_indices])
    print(f"      Completed in {time.time() - start_time:.2f}s")
    
    # Map back to original indices for prediction
    # In W_X_Z: X is at index 0, Z variables follow
    # In W_Y_Z: Y is at index 0, Z variables follow
    
    # For prediction, we need to work with the marginal graphs
    # Create full-size graphs with proper indexing
    W_X_Z_full = np.zeros((n_vars, n_vars))
    W_Y_Z_full = np.zeros((n_vars, n_vars))
    
    for i, orig_i in enumerate(x_z_indices):
        for j, orig_j in enumerate(x_z_indices):
            W_X_Z_full[orig_i, orig_j] = W_X_Z[i, j]
    
    for i, orig_i in enumerate(y_z_indices):
        for j, orig_j in enumerate(y_z_indices):
            W_Y_Z_full[orig_i, orig_j] = W_Y_Z[i, j]
    
    # Predict Y from X using parent adjustment
    print("    Computing LOVO prediction...")
    predictions, actual_y, mse = predict_via_parent_adjustment(
        data, W_X_Z_full, W_Y_Z_full, x_idx, y_idx
    )
    
    # Also compute correlation for interpretability
    if np.std(predictions) > 1e-10 and np.std(actual_y) > 1e-10:
        correlation = np.corrcoef(predictions, actual_y)[0, 1]
    else:
        correlation = 0.0
    
    print(f"    LOVO MSE: {mse:.4f}")
    print(f"    Prediction correlation: {correlation:.4f}")
    
    return {
        'x_var': var_names[x_idx],
        'y_var': var_names[y_idx],
        'x_idx': x_idx,
        'y_idx': y_idx,
        'mse': mse,
        'correlation': correlation,
        'n_samples': len(data)
    }


def select_variable_pairs(n_vars, num_pairs, seed=42):
    """
    Select variable pairs to test.
    
    Strategy: Random sampling of pairs, ensuring X != Y
    """
    np.random.seed(seed)
    
    pairs = []
    max_attempts = num_pairs * 10
    attempts = 0
    
    while len(pairs) < num_pairs and attempts < max_attempts:
        x_idx = np.random.randint(0, n_vars)
        y_idx = np.random.randint(0, n_vars)
        
        if x_idx != y_idx and (x_idx, y_idx) not in pairs:
            pairs.append((x_idx, y_idx))
        
        attempts += 1
    
    return pairs


def save_results(results, output_dir):
    """Save LOVO results to CSV and generate summary plot"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save detailed results
    df = pd.DataFrame(results)
    csv_path = os.path.join(output_dir, f'lovo_results_{MAX_VARS}vars_{timestamp}.csv')
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to: {csv_path}")
    
    # Generate summary statistics
    mean_mse = df['mse'].mean()
    std_mse = df['mse'].std()
    mean_corr = df['correlation'].mean()
    
    print("\n" + "="*60)
    print("LOVO EVALUATION SUMMARY")
    print("="*60)
    print(f"Number of variables: {MAX_VARS}")
    print(f"Number of pairs tested: {len(results)}")
    print(f"Samples per test: {results[0]['n_samples']}")
    print(f"\nAverage LOVO MSE: {mean_mse:.4f} ± {std_mse:.4f}")
    print(f"Average correlation: {mean_corr:.4f}")
    print("="*60)
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # MSE distribution
    axes[0].hist(df['mse'], bins=20, edgecolor='black', alpha=0.7)
    axes[0].axvline(mean_mse, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_mse:.4f}')
    axes[0].set_xlabel('LOVO Prediction Error (MSE)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title(f'LOVO MSE Distribution ({MAX_VARS} variables)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Correlation distribution
    axes[1].hist(df['correlation'], bins=20, edgecolor='black', alpha=0.7, color='green')
    axes[1].axvline(mean_corr, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_corr:.4f}')
    axes[1].set_xlabel('Prediction Correlation')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title(f'LOVO Correlation Distribution ({MAX_VARS} variables)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, f'lovo_summary_{MAX_VARS}vars_{timestamp}.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Summary plot saved to: {plot_path}")
    
    return mean_mse, mean_corr


# ====================================================================
# MAIN EVALUATION
# ====================================================================

def main():
    print("="*60)
    print("LOVO EVALUATION FOR CAUSAL DISCOVERY")
    print("="*60)
    print(f"Configuration:")
    print(f"  Variables: {MAX_VARS}")
    print(f"  Pairs to test: {NUM_PAIRS_TO_TEST}")
    print(f"  Samples: {MAX_SAMPLES}")
    print(f"  NOTEARS w_threshold: {NOTEARS_W_THRESHOLD}")
    print(f"  Random seed: {RANDOM_SEED}")
    print("="*60)
    
    # Load data
    start_time = time.time()
    df = load_data(max_vars=MAX_VARS, max_samples=MAX_SAMPLES)
    data = df.values
    var_names = df.columns.tolist()
    
    # Select variable pairs to test
    print(f"\nSelecting {NUM_PAIRS_TO_TEST} variable pairs to test...")
    pairs_to_test = select_variable_pairs(MAX_VARS, NUM_PAIRS_TO_TEST, seed=RANDOM_SEED)
    print(f"Selected pairs: {[(var_names[x], var_names[y]) for x, y in pairs_to_test]}")
    
    # Run LOVO tests
    results = []
    total_start = time.time()
    
    for pair_num, (x_idx, y_idx) in enumerate(pairs_to_test, 1):
        print(f"\n{'='*60}")
        print(f"Pair {pair_num}/{NUM_PAIRS_TO_TEST}")
        print(f"{'='*60}")
        
        result = lovo_test_pair(data, x_idx, y_idx, var_names)
        results.append(result)
        
        elapsed = time.time() - total_start
        avg_time_per_pair = elapsed / pair_num
        remaining_pairs = NUM_PAIRS_TO_TEST - pair_num
        est_remaining = avg_time_per_pair * remaining_pairs
        
        print(f"\nProgress: {pair_num}/{NUM_PAIRS_TO_TEST}")
        print(f"Elapsed: {elapsed/60:.1f} min")
        print(f"Estimated remaining: {est_remaining/60:.1f} min")
    
    # Save and summarize results
    mean_mse, mean_corr = save_results(results, OUTPUT_DIR)
    
    total_time = time.time() - start_time
    print(f"\nTotal execution time: {total_time/60:.2f} minutes")
    print(f"\nLOVO evaluation complete!")
    print(f"Lower MSE = Better causal graph quality")
    print(f"Higher correlation = Better predictive performance")


if __name__ == "__main__":
    main()