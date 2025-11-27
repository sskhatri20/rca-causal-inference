# DAGMA with Domain Constraints for CICIDS2017

## Overview

This implementation runs DAGMA (DAGs via M-matrices) causal discovery algorithm on CICIDS2017 Thursday web attack data with domain knowledge constraints.

## Files

1. **`examine_data.py`** - Examine your data and understand feature types
2. **`domain_constraints.py`** - Domain knowledge constraints for network traffic
3. **`run_dagma_cicids.py`** - Main DAGMA execution script
4. **`compare_algorithms.py`** - Compare DAGMA vs NOTEARS vs PC vs GES

## Quick Start

### Step 1: Install Dependencies

```bash
pip install dagma pandas numpy matplotlib networkx scikit-learn
```

### Step 2: Examine Your Data

First, understand what features you have:

```bash
python examine_data.py
```

Update `DATA_PATH` in the script to point to your processed Thursday data.

Expected output:
- List of all features
- Categorization (time-based, counts, rates, statistics, etc.)
- Causal relationships identified
- Top features by variance

### Step 3: Run DAGMA with Constraints

```bash
python run_dagma_cicids.py
```

**Configuration** (edit at top of `run_dagma_cicids.py`):

```python
DATA_PATH = "results/cicids_continuous_processed.parquet"
OUTPUT_DIR = "results/dagma_thursday"
MAX_VARS = 68  # 15, 20, 40, or 68

# Hyperparameters
LAMBDA1 = 0.02      # L1 regularization (higher = sparser)
LAMBDA2 = 0.0       # L2 regularization (try 0.01 for 68 vars)
T = 5               # Iterations (increase if not DAG)
W_THRESHOLD = 0.3   # Edge weight threshold
```

**Output**:
- `W_est_{N}vars.npy` - Adjacency matrix
- `feature_names_{N}vars.txt` - Feature names
- `edge_list_{N}vars.txt` - Human-readable edge list
- `dagma_graph_{N}vars.png` - Visualization
- `metadata_{N}vars.json` - Run metadata

### Step 4: Use with Falsification

The output can be directly used with your existing falsification script:

```python
# In your 520project_falsify.py:
import numpy as np

W_est = np.load('results/dagma_thursday/W_est_68vars.npy')
with open('results/dagma_thursday/feature_names_68vars.txt') as f:
    feature_names = [line.strip() for line in f]

# Continue with your DoWhy falsification...
```

## Domain Constraints

### Constraint Types

The `domain_constraints.py` module automatically creates:

#### 1. **Parent-Only Features** (Cannot be caused)
- Flow Duration (time is fundamental)
- Total Fwd/Bwd Packets (raw counts)
- Header Lengths (protocol data)
- TCP Flags (SYN, ACK, FIN, etc.)

#### 2. **Child-Only Features** (Always derived)
- Rates (Flow Bytes/s, Flow Packets/s)
- Statistics (Mean, Std, Max, Min)
- Ratios (Down/Up Ratio)

#### 3. **Forbidden Edges**
- Rate → Duration (rate cannot cause time)
- Mean → Count (statistic cannot cause raw value)
- Child → Parent (derived cannot cause fundamental)

#### 4. **Required Edges** (Soft constraint)
- Duration → Rate features
- Total Bytes → Flow Bytes/s
- Total Packets → Packet statistics

### Customizing Constraints

Edit `domain_constraints.py` to add specific constraints:

```python
class CICIDSConstraints:
    def _build_forbidden_edges(self):
        # Add custom forbidden edges
        if 'Feature_A' in self.name_to_idx and 'Feature_B' in self.name_to_idx:
            idx_a = self.name_to_idx['Feature_A']
            idx_b = self.name_to_idx['Feature_B']
            forbidden.append((idx_a, idx_b))  # A ✗→ B
```

## Troubleshooting

### Issue: Not a DAG

**Solution**: Increase `T` parameter:

```python
T = 6  # or 7, 8
```

### Issue: Too many edges (not sparse)

**Solution**: Increase `LAMBDA1`:

```python
LAMBDA1 = 0.03  # or 0.04, 0.05
```

### Issue: Numerical instability (NaN/Inf)

**Solution**: Add L2 regularization:

```python
LAMBDA2 = 0.01  # or 0.005
```

### Issue: Forbidden edges still present

**Problem**: DAGMA guarantees exclude_edges removal during optimization

**Check**:
1. Verify constraint indices are correct
2. Check W_est directly: `W_est[i, j]` should be ~0
3. Review constraint verification output

### Issue: Required edges missing

**Note**: `include_edges` is a SOFT constraint in DAGMA
- DAGMA will TRY to include these edges
- But won't force them if data doesn't support them

**Solution**: Use stronger required edges as forbidden exclusions:
```python
# Instead of: include_edges = [(duration, rate)]
# Force it by excluding all OTHER parents of rate:
for i in range(len(features)):
    if i != duration_idx:
        exclude_edges.append((i, rate_idx))
```

## Comparison with Other Algorithms

See `compare_algorithms.py` (TODO) for:
- DAGMA vs NOTEARS vs PC vs GES
- Runtime comparison
- Edge agreement/disagreement
- Structural Hamming Distance

## Understanding the Output

### Edge List Format

```
Flow Duration → Flow Bytes/s | 0.8234
Total Fwd Packets → Fwd Packet Length Mean | 0.6123
```

- **Weight > 0.3**: Strong causal relationship
- **Weight 0.1-0.3**: Moderate relationship  
- **Weight < 0.1**: Weak (usually thresholded to 0)

### Graph Visualization

- **Node size**: All equal (can customize based on degree)
- **Edge thickness**: Proportional to |weight|
- **Arrow direction**: Parent → Child

## Professor's Feedback Checklist

✅ **Scalability**: DAGMA handles 68 variables easily
✅ **Constraints**: Domain knowledge applied via exclude_edges/include_edges
✅ **NaN/Inf investigation**: Check adjacency matrix diagnostics
✅ **Variable selection**: Currently variance-based (can improve with MI)

## Next Steps

1. **Run with 15, 20, 40, 68 variables** - Test scalability
2. **Compare with NOTEARS** - See if DAGMA is more stable
3. **Validate with DoWhy** - Use existing falsification script
4. **Analyze differences** - Where do constraints matter most?
5. **Justify variable selection** - Implement mutual information

## References

- **DAGMA Paper**: Bello et al. (2022) "DAGMA: Learning DAGs via M-matrices and a Log-Determinant Acyclicity Characterization" (NeurIPS 2022)
- **DAGMA GitHub**: https://github.com/kevinsbello/dagma
- **CICIDS2017**: Canadian Institute for Cybersecurity, UNB

## Contact

For questions about this implementation, refer to:
- DAGMA documentation: https://dagma.readthedocs.io
- Original NOTEARS paper for comparison