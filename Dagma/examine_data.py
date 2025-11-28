"""
Examine CICIDS2017 Thursday (Web Attack) data to understand features
and design appropriate causal constraints
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ===== CONFIGURATION =====
# Update this path to your actual data location
DATA_PATH = "../data/curated/CICIDS2017_continuous.parquet"  # or your actual path

def load_and_examine_data(data_path):
    """Load data and provide comprehensive feature analysis"""
    
    print("="*80)
    print("CICIDS2017 THURSDAY WEB ATTACK DATA EXAMINATION")
    print("="*80)
    
    # Load data
    df = pd.read_parquet(data_path)
    print(f"\n✓ Loaded {len(df)} samples with {len(df.columns)} features")
    
    # Get all column names
    columns = df.columns.tolist()
    print(f"\n{'='*80}")
    print(f"ALL FEATURES ({len(columns)} total):")
    print(f"{'='*80}")
    for i, col in enumerate(columns, 1):
        print(f"{i:3d}. {col}")
    
    # Categorize features by type
    print(f"\n{'='*80}")
    print("FEATURE CATEGORIZATION")
    print(f"{'='*80}")
    
    # 1. TIME-BASED (always parent)
    time_features = [c for c in columns if 'duration' in c.lower() or 'time' in c.lower()]
    print(f"\n1. TIME-BASED FEATURES (Always Parent):")
    for f in time_features:
        print(f"   - {f}")
    
    # 2. RAW COUNTS (typically parent)
    count_features = [c for c in columns if 
                     ('total' in c.lower() and ('packet' in c.lower() or 'byte' in c.lower())) or
                     ('count' in c.lower())]
    print(f"\n2. RAW COUNT FEATURES (Typically Parent):")
    for f in count_features:
        print(f"   - {f}")
    
    # 3. RATE/DERIVED FEATURES (always child)
    rate_features = [c for c in columns if '/s' in c.lower()]
    print(f"\n3. RATE FEATURES (Always Child - Derived from Duration):")
    for f in rate_features:
        print(f"   - {f}")
    
    # 4. STATISTICAL FEATURES (child - derived from raw values)
    stat_features = [c for c in columns if 
                    any(x in c.lower() for x in ['mean', 'std', 'max', 'min', 'avg'])]
    print(f"\n4. STATISTICAL FEATURES (Child - Derived from Counts):")
    for f in stat_features:
        print(f"   - {f}")
    
    # 5. HEADER-BASED (typically parent)
    header_features = [c for c in columns if 'header' in c.lower()]
    print(f"\n5. HEADER FEATURES (Typically Parent - Raw Protocol Data):")
    for f in header_features:
        print(f"   - {f}")
    
    # 6. FLAG-BASED
    flag_features = [c for c in columns if 'flag' in c.lower() or 
                    any(x in c.lower() for x in ['psh', 'urg', 'syn', 'fin', 'rst', 'ack'])]
    print(f"\n6. FLAG FEATURES (Network Protocol Flags):")
    for f in flag_features:
        print(f"   - {f}")
    
    # 7. IAT (Inter-Arrival Time)
    iat_features = [c for c in columns if 'iat' in c.lower()]
    print(f"\n7. IAT FEATURES (Inter-Arrival Time Statistics):")
    for f in iat_features:
        print(f"   - {f}")
    
    # 8. LENGTH-BASED
    length_features = [c for c in columns if 'length' in c.lower()]
    print(f"\n8. LENGTH FEATURES:")
    for f in length_features:
        print(f"   - {f}")
    
    # Check for label column
    label_col = [c for c in columns if 'label' in c.lower()]
    if label_col:
        print(f"\n9. LABEL (Should be excluded from causal discovery):")
        for f in label_col:
            print(f"   - {f}")
            print(f"   - Class distribution:")
            print(df[f].value_counts())
    
    # Show statistics
    print(f"\n{'='*80}")
    print("DATA STATISTICS")
    print(f"{'='*80}")
    print(f"Shape: {df.shape}")
    print(f"Missing values: {df.isnull().sum().sum()}")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    # Show variance (for variable selection)
    print(f"\n{'='*80}")
    print("TOP 20 FEATURES BY VARIANCE (for selection):")
    print(f"{'='*80}")
    variances = df.var().sort_values(ascending=False)
    for i, (col, var) in enumerate(variances.head(20).items(), 1):
        print(f"{i:2d}. {col:40s} | Variance: {var:,.2f}")
    
    return df, columns

def identify_causal_relationships(columns):
    """
    Identify definite causal relationships in network traffic features
    """
    print(f"\n{'='*80}")
    print("DEFINITE CAUSAL RELATIONSHIPS")
    print(f"{'='*80}")
    
    relationships = []
    
    # Rule 1: Duration causes rates
    duration_cols = [c for c in columns if 'duration' in c.lower()]
    rate_cols = [c for c in columns if '/s' in c]
    
    if duration_cols and rate_cols:
        print(f"\n1. DURATION → RATE relationships:")
        for dur in duration_cols:
            for rate in rate_cols:
                relationships.append((dur, rate, "Duration used in rate calculation"))
                print(f"   {dur} → {rate}")
    
    # Rule 2: Total counts cause means/statistics
    print(f"\n2. TOTAL COUNT → STATISTICS relationships:")
    for col in columns:
        if 'total' in col.lower() and 'packet' in col.lower():
            # Find corresponding mean/std
            if 'fwd' in col.lower():
                mean_cols = [c for c in columns if 'fwd' in c.lower() and 'mean' in c.lower()]
                for mean_col in mean_cols:
                    relationships.append((col, mean_col, "Count affects average"))
                    print(f"   {col} → {mean_col}")
    
    # Rule 3: Totals cause rates
    print(f"\n3. TOTAL VALUES → RATE relationships:")
    total_bytes = [c for c in columns if 'total' in c.lower() and 'byte' in c.lower()]
    for tot in total_bytes:
        for rate in rate_cols:
            if 'byte' in rate.lower():
                relationships.append((tot, rate, "Total used in rate calculation"))
                print(f"   {tot} → {rate}")
    
    return relationships

if __name__ == "__main__":
    # Try to load data from common locations
    possible_paths = [
        "cicids_continuous.parquet"
    ]
    
    data_loaded = False
    for path in possible_paths:
        if Path(path).exists():
            print(f"Found data at: {path}")
            df, columns = load_and_examine_data(path)
            identify_causal_relationships(columns)
            data_loaded = True
            break
    
    if not data_loaded:
        print("\n" + "="*80)
        print("DATA NOT FOUND - USING STANDARD CICIDS2017 FEATURES")
        print("="*80)
        print("\nStandard CICIDS2017 features expected:")
        
        # Standard CICIDS2017 features (for reference)
        standard_features = [
            "Flow Duration",
            "Total Fwd Packets", "Total Backward Packets",
            "Total Length of Fwd Packets", "Total Length of Bwd Packets",
            "Fwd Packet Length Max", "Fwd Packet Length Min",
            "Fwd Packet Length Mean", "Fwd Packet Length Std",
            "Bwd Packet Length Max", "Bwd Packet Length Min", 
            "Bwd Packet Length Mean", "Bwd Packet Length Std",
            "Flow Bytes/s", "Flow Packets/s",
            "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
            "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
            "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
            "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags",
            "Fwd Header Length", "Bwd Header Length",
            "Fwd Packets/s", "Bwd Packets/s",
            "Min Packet Length", "Max Packet Length", "Packet Length Mean", "Packet Length Std", "Packet Length Variance",
            "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count", "URG Flag Count",
            "Down/Up Ratio", "Average Packet Size", "Avg Fwd Segment Size", "Avg Bwd Segment Size",
            "Subflow Fwd Packets", "Subflow Fwd Bytes", "Subflow Bwd Packets", "Subflow Bwd Bytes",
            "Init_Win_bytes_forward", "Init_Win_bytes_backward",
            "act_data_pkt_fwd", "min_seg_size_forward",
            "Active Mean", "Active Std", "Active Max", "Active Min",
            "Idle Mean", "Idle Std", "Idle Max", "Idle Min"
        ]
        
        print(f"\nTotal standard features: {len(standard_features)}")
        for i, feat in enumerate(standard_features, 1):
            print(f"{i:2d}. {feat}")
        
        print("\n" + "="*80)
        print("Please run this script from the directory containing your data,")
        print("or update DATA_PATH at the top of the script.")
        print("="*80)