"""
Example: Domain Constraints for Standard CICIDS2017 Thursday Features
======================================================================

This shows exactly what constraints will be applied to typical CICIDS2017 data.
Run this to understand the constraint logic before running DAGMA.
"""

from domain_constraints import create_constraints

# Standard CICIDS2017 Thursday (Web Attack) features
# These are the typical features after preprocessing
STANDARD_FEATURES = [
    # === TIME-BASED (Parent Only) ===
    "Flow Duration",
    
    # === RAW COUNTS (Parent Only) ===
    "Total Fwd Packets",
    "Total Backward Packets",
    
    # === RAW LENGTHS ===
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    
    # === PACKET LENGTH STATISTICS (Child Only - derived from counts) ===
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Fwd Packet Length Mean",  # <- CHILD (derived from Total / Count)
    "Fwd Packet Length Std",   # <- CHILD
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Bwd Packet Length Mean",  # <- CHILD
    "Bwd Packet Length Std",   # <- CHILD
    
    # === RATES (Child Only - always derived from Duration) ===
    "Flow Bytes/s",    # <- CHILD (Total Bytes / Duration)
    "Flow Packets/s",  # <- CHILD (Total Packets / Duration)
    
    # === IAT (Inter-Arrival Time) ===
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Bwd IAT Max",
    "Bwd IAT Min",
    
    # === HEADER LENGTHS (Parent Only - raw protocol data) ===
    "Fwd Header Length",
    "Bwd Header Length",
    
    # === FLAG COUNTS (Parent Only - TCP protocol flags) ===
    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "URG Flag Count",
    "Fwd PSH Flags",
    "Bwd PSH Flags",
    "Fwd URG Flags",
    "Bwd URG Flags",
    
    # === ADDITIONAL RATES (Child Only) ===
    "Fwd Packets/s",  # <- CHILD
    "Bwd Packets/s",  # <- CHILD
    
    # === PACKET LENGTH OVERALL ===
    "Min Packet Length",
    "Max Packet Length",
    "Packet Length Mean",  # <- CHILD
    "Packet Length Std",   # <- CHILD
    "Packet Length Variance",  # <- CHILD
    
    # === ADDITIONAL STATISTICS ===
    "Down/Up Ratio",  # <- CHILD (ratio)
    "Average Packet Size",  # <- CHILD
    "Avg Fwd Segment Size",  # <- CHILD
    "Avg Bwd Segment Size",  # <- CHILD
    
    # === SUBFLOW FEATURES ===
    "Subflow Fwd Packets",
    "Subflow Fwd Bytes",
    "Subflow Bwd Packets",
    "Subflow Bwd Bytes",
    
    # === WINDOW SIZE ===
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
    
    # === ADDITIONAL ===
    "act_data_pkt_fwd",
    "min_seg_size_forward",
    
    # === ACTIVE/IDLE TIME STATISTICS ===
    "Active Mean",
    "Active Std",
    "Active Max",
    "Active Min",
    "Idle Mean",
    "Idle Std",
    "Idle Max",
    "Idle Min"
]


def demonstrate_constraints():
    """
    Show exactly what constraints will be applied
    """
    print("\n" + "="*80)
    print("DOMAIN CONSTRAINTS FOR CICIDS2017 THURSDAY DATA")
    print("="*80)
    print(f"\nTotal features: {len(STANDARD_FEATURES)}")
    
    # Create constraints
    constraints = create_constraints(STANDARD_FEATURES, verbose=True)
    
    # Get constraint tuples
    exclude_edges, include_edges = constraints.get_dagma_constraints()
    
    print("\n" + "="*80)
    print("KEY CONSTRAINT EXAMPLES")
    print("="*80)
    
    print("\n1️⃣  FORBIDDEN: Rate cannot cause Duration")
    print("   ✗ Flow Bytes/s → Flow Duration")
    print("   ✗ Flow Packets/s → Flow Duration")
    print("   Reason: Rate is computed FROM duration")
    
    print("\n2️⃣  FORBIDDEN: Statistics cannot cause Raw Counts")
    print("   ✗ Fwd Packet Length Mean → Total Fwd Packets")
    print("   ✗ Packet Length Std → Total Fwd Packets")
    print("   Reason: Mean is computed FROM count")
    
    print("\n3️⃣  REQUIRED: Duration causes Rates")
    print("   ✓ Flow Duration → Flow Bytes/s")
    print("   ✓ Flow Duration → Flow Packets/s")
    print("   Reason: Duration used in rate calculation")
    
    print("\n4️⃣  REQUIRED: Counts cause Statistics")
    print("   ✓ Total Fwd Packets → Fwd Packet Length Mean")
    print("   ✓ Total Length of Fwd Packets → Fwd Packet Length Mean")
    print("   Reason: Count and total used to compute mean")
    
    print("\n5️⃣  PARENT-ONLY: Time & Raw Measurements")
    print("   Examples:")
    for feat in ["Flow Duration", "Total Fwd Packets", "Fwd Header Length", "SYN Flag Count"]:
        if feat in STANDARD_FEATURES:
            print(f"   - {feat}")
    print("   These CANNOT have incoming edges")
    
    print("\n6️⃣  CHILD-ONLY: Derived Features")
    print("   Examples:")
    for feat in ["Flow Bytes/s", "Fwd Packet Length Mean", "Down/Up Ratio"]:
        if feat in STANDARD_FEATURES:
            print(f"   - {feat}")
    print("   These CANNOT have outgoing edges to parent-only features")
    
    # Detailed breakdown
    print("\n" + "="*80)
    print("CONSTRAINT STATISTICS")
    print("="*80)
    
    print(f"\nTotal forbidden edges: {len(exclude_edges)}")
    print(f"Total required edges: {len(include_edges)}")
    print(f"Parent-only features: {len(constraints.parent_only_features)}")
    print(f"Child-only features: {len(constraints.child_only_features)}")
    
    # Calculate impact
    n = len(STANDARD_FEATURES)
    total_possible_edges = n * (n - 1)  # No self-loops
    constrained_edges = len(exclude_edges)
    constrained_pct = 100 * constrained_edges / total_possible_edges
    
    print(f"\nPossible edges (no self-loops): {total_possible_edges}")
    print(f"Constrained edges: {constrained_edges} ({constrained_pct:.1f}%)")
    print(f"Free edges: {total_possible_edges - constrained_edges}")
    
    print("\n" + "="*80)
    print("WHAT THIS MEANS FOR CAUSAL DISCOVERY")
    print("="*80)
    
    print("\n✅ BENEFITS:")
    print("  1. Prevents physically impossible edges")
    print("  2. Encodes network protocol domain knowledge")
    print("  3. Reduces search space (faster optimization)")
    print("  4. More interpretable results (align with reality)")
    print("  5. Better generalization (constraints act as regularization)")
    
    print("\n⚠️  IMPORTANT NOTES:")
    print("  1. exclude_edges is HARD constraint (guaranteed)")
    print("  2. include_edges is SOFT constraint (not guaranteed)")
    print("  3. If data contradicts constraints, DAGMA will still try to respect them")
    print("  4. Always verify constraints after running DAGMA")
    
    print("\n" + "="*80)
    print("NEXT STEPS")
    print("="*80)
    print("\n1. Review the constraints above")
    print("2. Modify domain_constraints.py if needed")
    print("3. Run: python run_dagma_cicids.py")
    print("4. Check constraint verification in output")
    print("5. Use with falsification: python 520project_falsify.py")
    
    return constraints


def show_specific_feature_subset():
    """
    Show constraints for a smaller feature subset (e.g., 20 variables)
    """
    print("\n\n" + "="*80)
    print("EXAMPLE: CONSTRAINTS FOR 20-VARIABLE SUBSET")
    print("="*80)
    
    # Typical 20 high-variance features
    subset_20 = [
        "Flow Duration",
        "Total Fwd Packets",
        "Total Backward Packets",
        "Total Length of Fwd Packets",
        "Total Length of Bwd Packets",
        "Fwd Packet Length Mean",
        "Bwd Packet Length Mean",
        "Flow Bytes/s",
        "Flow Packets/s",
        "Flow IAT Mean",
        "Flow IAT Std",
        "Fwd Header Length",
        "Bwd Header Length",
        "FIN Flag Count",
        "SYN Flag Count",
        "ACK Flag Count",
        "Average Packet Size",
        "Avg Fwd Segment Size",
        "Init_Win_bytes_forward",
        "Active Mean"
    ]
    
    print(f"\nSubset: {len(subset_20)} features")
    for i, feat in enumerate(subset_20, 1):
        print(f"{i:2d}. {feat}")
    
    # Create constraints for subset
    constraints_20 = create_constraints(subset_20, verbose=False)
    exclude_20, include_20 = constraints_20.get_dagma_constraints()
    
    print(f"\nConstraints for 20-var subset:")
    print(f"  Forbidden edges: {len(exclude_20)}")
    print(f"  Required edges: {len(include_20)}")
    print(f"  Parent-only: {len(constraints_20.parent_only_features)}")
    print(f"  Child-only: {len(constraints_20.child_only_features)}")
    
    # Show key constraints
    print(f"\nKey forbidden edges:")
    name_to_idx = constraints_20.name_to_idx
    for (i, j) in exclude_20[:10]:
        print(f"  ✗ {subset_20[i]} → {subset_20[j]}")
    
    print(f"\nKey required edges:")
    for (i, j) in include_20[:10]:
        print(f"  ✓ {subset_20[i]} → {subset_20[j]}")


if __name__ == "__main__":
    # Show full constraints
    constraints = demonstrate_constraints()
    
    # Show subset example
    show_specific_feature_subset()
    
    print("\n" + "="*80)
    print("✅ CONSTRAINT DEMONSTRATION COMPLETE")
    print("="*80)
    print("\nNow run: python run_dagma_cicids.py")
    print("="*80 + "\n")