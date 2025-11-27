"""
Domain Knowledge Constraints for CICIDS2017 Network Traffic
===========================================================

This module defines causal constraints based on network traffic domain knowledge.
Constraints are derived from the physical/logical structure of network packets.

Constraint Types:
1. FORBIDDEN edges: Physically/logically impossible relationships
2. REQUIRED edges: Known causal relationships from network protocol structure
"""

import numpy as np
from typing import Tuple, List, Dict


class CICIDSConstraints:
    """
    Encapsulates domain knowledge constraints for CICIDS2017 network traffic data
    """
    
    def __init__(self, feature_names: List[str], verbose: bool = True):
        """
        Initialize constraints based on feature names
        
        Parameters
        ----------
        feature_names : list of str
            List of feature names in the order they appear in the data
        verbose : bool
            If True, print detailed constraint information
        """
        self.feature_names = feature_names
        self.name_to_idx = {name: i for i, name in enumerate(feature_names)}
        self.verbose = verbose
        
        # Build constraint sets
        self.parent_only_features = self._identify_parent_only()
        self.child_only_features = self._identify_child_only()
        self.exclude_edges = self._build_forbidden_edges()
        self.include_edges = self._build_required_edges()
        
        if self.verbose:
            self._print_summary()
    
    def _identify_parent_only(self) -> List[str]:
        """
        Identify features that can ONLY be parents (never caused by other features)
        
        These are fundamental measurements that cannot be derived from other features.
        """
        parent_only = []
        
        # 1. TIME: Duration is fundamental - time flows forward
        for name in self.feature_names:
            if 'duration' in name.lower() and 'iat' not in name.lower():
                parent_only.append(name)
        
        # 2. RAW PACKET COUNTS: Fundamental observations
        for name in self.feature_names:
            if ('total' in name.lower() and 
                ('fwd packet' in name.lower() or 'backward packet' in name.lower() or
                 'bwd packet' in name.lower())):
                # But not "Total Length" - that's derived
                if 'length' not in name.lower():
                    parent_only.append(name)
        
        # 3. HEADER LENGTHS: Raw protocol data
        for name in self.feature_names:
            if 'header length' in name.lower() or 'header_length' in name.lower():
                parent_only.append(name)
        
        # 4. TCP FLAGS: Set at packet creation
        for name in self.feature_names:
            flag_types = ['fin flag count', 'syn flag count', 'rst flag count', 
                         'psh flag count', 'ack flag count', 'urg flag count']
            if any(flag in name.lower() for flag in flag_types):
                parent_only.append(name)
        
        return parent_only
    
    def _identify_child_only(self) -> List[str]:
        """
        Identify features that can ONLY be children (always derived)
        
        These are computed statistics that cannot cause raw measurements.
        """
        child_only = []
        
        # 1. RATES: Always derived (value / duration)
        for name in self.feature_names:
            if '/s' in name.lower() or 'per_second' in name.lower():
                child_only.append(name)
        
        # 2. STATISTICS: Mean, Std, Max, Min, Variance
        for name in self.feature_names:
            stat_keywords = ['mean', 'std', 'max', 'min', 'variance', 'avg']
            if any(kw in name.lower() for kw in stat_keywords):
                # Exception: IAT statistics might be parent-like
                # But for safety, we'll only mark packet length stats as child-only
                if 'packet length' in name.lower() or 'segment size' in name.lower():
                    child_only.append(name)
        
        # 3. RATIOS: Always derived
        for name in self.feature_names:
            if 'ratio' in name.lower() or 'down/up' in name.lower():
                child_only.append(name)
        
        return child_only
    
    def _build_forbidden_edges(self) -> Tuple[Tuple[int, int], ...]:
        """
        Build list of forbidden edges (parent, child) as index tuples
        
        These edges are physically/logically impossible.
        """
        forbidden = []
        
        # RULE 1: Child-only features cannot cause parent-only features
        for child_name in self.child_only_features:
            if child_name not in self.name_to_idx:
                continue
            child_idx = self.name_to_idx[child_name]
            
            for parent_name in self.parent_only_features:
                if parent_name not in self.name_to_idx:
                    continue
                parent_idx = self.name_to_idx[parent_name]
                
                # Forbid: child → parent
                forbidden.append((child_idx, parent_idx))
        
        # RULE 2: Rate features cannot cause their constituent parts
        for name in self.feature_names:
            if '/s' in name.lower():
                rate_idx = self.name_to_idx[name]
                
                # Rate cannot cause duration
                duration_names = [n for n in self.feature_names if 'duration' in n.lower()]
                for dur_name in duration_names:
                    if dur_name in self.name_to_idx:
                        dur_idx = self.name_to_idx[dur_name]
                        forbidden.append((rate_idx, dur_idx))
                
                # Flow Bytes/s cannot cause Total Flow Bytes
                if 'byte' in name.lower():
                    for byte_name in self.feature_names:
                        if 'total' in byte_name.lower() and 'byte' in byte_name.lower():
                            if byte_name in self.name_to_idx:
                                byte_idx = self.name_to_idx[byte_name]
                                forbidden.append((rate_idx, byte_idx))
                
                # Flow Packets/s cannot cause Total Packets
                if 'packet' in name.lower():
                    for pkt_name in self.feature_names:
                        if 'total' in pkt_name.lower() and 'packet' in pkt_name.lower():
                            if pkt_name in self.name_to_idx:
                                pkt_idx = self.name_to_idx[pkt_name]
                                forbidden.append((rate_idx, pkt_idx))
        
        # RULE 3: Statistics cannot cause raw counts
        for name in self.feature_names:
            if any(kw in name.lower() for kw in ['mean', 'std', 'max', 'min']):
                if name not in self.name_to_idx:
                    continue
                stat_idx = self.name_to_idx[name]
                
                # Check if this is a packet length statistic
                if 'packet length' in name.lower():
                    # Cannot cause Total Packets
                    for pkt_name in self.feature_names:
                        if 'total' in pkt_name.lower() and 'packet' in pkt_name.lower():
                            if pkt_name in self.name_to_idx:
                                pkt_idx = self.name_to_idx[pkt_name]
                                forbidden.append((stat_idx, pkt_idx))
        
        # Remove duplicates
        forbidden = list(set(forbidden))
        
        return tuple(forbidden)
    
    def _build_required_edges(self) -> Tuple[Tuple[int, int], ...]:
        """
        Build list of required edges (parent, child) as index tuples
        
        These edges represent known causal relationships from network protocols.
        Note: DAGMA's include_edges is a soft constraint.
        """
        required = []
        
        # RULE 1: Duration → Rate features
        duration_names = [n for n in self.feature_names if 'duration' in n.lower() 
                         and 'iat' not in n.lower()]
        rate_names = [n for n in self.feature_names if '/s' in n.lower()]
        
        for dur_name in duration_names:
            if dur_name not in self.name_to_idx:
                continue
            dur_idx = self.name_to_idx[dur_name]
            
            for rate_name in rate_names:
                if rate_name not in self.name_to_idx:
                    continue
                rate_idx = self.name_to_idx[rate_name]
                required.append((dur_idx, rate_idx))
        
        # RULE 2: Total Bytes → Flow Bytes/s
        for name in self.feature_names:
            if 'total' in name.lower() and 'byte' in name.lower() and 'length' not in name.lower():
                if name not in self.name_to_idx:
                    continue
                total_idx = self.name_to_idx[name]
                
                for rate_name in rate_names:
                    if 'byte' in rate_name.lower():
                        if rate_name in self.name_to_idx:
                            rate_idx = self.name_to_idx[rate_name]
                            required.append((total_idx, rate_idx))
        
        # RULE 3: Total Packets → Packet statistics
        total_packet_names = [n for n in self.feature_names 
                             if 'total' in n.lower() and 'packet' in n.lower()]
        
        for total_name in total_packet_names:
            if total_name not in self.name_to_idx:
                continue
            total_idx = self.name_to_idx[total_name]
            
            # Find matching packet length statistics
            if 'fwd' in total_name.lower():
                stat_names = [n for n in self.feature_names 
                            if 'fwd' in n.lower() and 'packet length' in n.lower() 
                            and any(kw in n.lower() for kw in ['mean', 'std'])]
            elif 'bwd' in total_name.lower() or 'backward' in total_name.lower():
                stat_names = [n for n in self.feature_names 
                            if 'bwd' in n.lower() and 'packet length' in n.lower() 
                            and any(kw in n.lower() for kw in ['mean', 'std'])]
            else:
                stat_names = []
            
            for stat_name in stat_names:
                if stat_name in self.name_to_idx:
                    stat_idx = self.name_to_idx[stat_name]
                    required.append((total_idx, stat_idx))
        
        # RULE 4: Total Length → Packet Length Mean
        for name in self.feature_names:
            if 'total length' in name.lower():
                if name not in self.name_to_idx:
                    continue
                length_idx = self.name_to_idx[name]
                
                # Find corresponding mean
                if 'fwd' in name.lower():
                    mean_names = [n for n in self.feature_names 
                                if 'fwd' in n.lower() and 'mean' in n.lower() 
                                and 'packet' in n.lower()]
                elif 'bwd' in name.lower():
                    mean_names = [n for n in self.feature_names 
                                if 'bwd' in n.lower() and 'mean' in n.lower() 
                                and 'packet' in n.lower()]
                else:
                    mean_names = []
                
                for mean_name in mean_names:
                    if mean_name in self.name_to_idx:
                        mean_idx = self.name_to_idx[mean_name]
                        required.append((length_idx, mean_idx))
        
        # Remove duplicates
        required = list(set(required))
        
        return tuple(required)
    
    def _print_summary(self):
        """Print a summary of all constraints"""
        print("\n" + "="*80)
        print("DOMAIN KNOWLEDGE CONSTRAINTS SUMMARY")
        print("="*80)
        
        print(f"\n📊 Total Features: {len(self.feature_names)}")
        
        print(f"\n✓ Parent-Only Features ({len(self.parent_only_features)}):")
        print("  (Cannot be caused by other features)")
        for name in self.parent_only_features:
            print(f"  - {name}")
        
        print(f"\n✓ Child-Only Features ({len(self.child_only_features)}):")
        print("  (Always derived, cannot cause raw measurements)")
        for name in self.child_only_features:
            print(f"  - {name}")
        
        print(f"\n🚫 Forbidden Edges ({len(self.exclude_edges)}):")
        print("  (Physically/logically impossible)")
        if len(self.exclude_edges) <= 20:
            for (i, j) in self.exclude_edges:
                print(f"  - {self.feature_names[i]} ✗→ {self.feature_names[j]}")
        else:
            print(f"  - {len(self.exclude_edges)} forbidden edges (too many to display)")
            print(f"  - Example: {self.feature_names[self.exclude_edges[0][0]]} ✗→ {self.feature_names[self.exclude_edges[0][1]]}")
        
        print(f"\n✅ Required Edges ({len(self.include_edges)}):")
        print("  (Known causal relationships - soft constraint in DAGMA)")
        for (i, j) in self.include_edges:
            print(f"  - {self.feature_names[i]} → {self.feature_names[j]}")
        
        print("\n" + "="*80)
    
    def get_dagma_constraints(self) -> Tuple[Tuple, Tuple]:
        """
        Get constraints in DAGMA format
        
        Returns
        -------
        exclude_edges : tuple of tuples
            Forbidden edges as (parent_idx, child_idx)
        include_edges : tuple of tuples
            Required edges as (parent_idx, child_idx)
        """
        return self.exclude_edges, self.include_edges
    
    def verify_constraints(self, W_est: np.ndarray) -> Dict:
        """
        Verify that learned adjacency matrix respects constraints
        
        Parameters
        ----------
        W_est : np.ndarray
            Estimated adjacency matrix from DAGMA
        
        Returns
        -------
        dict
            Verification results with violations
        """
        violations = {
            'forbidden_edge_violations': [],
            'missing_required_edges': [],
            'parent_only_violations': [],
            'child_only_violations': []
        }
        
        # Check forbidden edges
        for (i, j) in self.exclude_edges:
            if abs(W_est[i, j]) > 1e-6:
                violations['forbidden_edge_violations'].append(
                    (self.feature_names[i], self.feature_names[j], W_est[i, j])
                )
        
        # Check required edges (soft constraint, just report)
        for (i, j) in self.include_edges:
            if abs(W_est[i, j]) < 1e-6:
                violations['missing_required_edges'].append(
                    (self.feature_names[i], self.feature_names[j])
                )
        
        # Check parent-only features (should have no incoming edges)
        for name in self.parent_only_features:
            if name not in self.name_to_idx:
                continue
            idx = self.name_to_idx[name]
            incoming = np.where(np.abs(W_est[:, idx]) > 1e-6)[0]
            if len(incoming) > 0:
                for parent_idx in incoming:
                    violations['parent_only_violations'].append(
                        (self.feature_names[parent_idx], name, W_est[parent_idx, idx])
                    )
        
        # Check child-only features (should have no outgoing edges)
        for name in self.child_only_features:
            if name not in self.name_to_idx:
                continue
            idx = self.name_to_idx[name]
            outgoing = np.where(np.abs(W_est[idx, :]) > 1e-6)[0]
            if len(outgoing) > 0:
                for child_idx in outgoing:
                    violations['child_only_violations'].append(
                        (name, self.feature_names[child_idx], W_est[idx, child_idx])
                    )
        
        return violations
    
    def print_verification(self, violations: Dict):
        """Print verification results in a readable format"""
        print("\n" + "="*80)
        print("CONSTRAINT VERIFICATION RESULTS")
        print("="*80)
        
        total_violations = sum(len(v) for v in violations.values())
        
        if total_violations == 0:
            print("\n✅ ALL CONSTRAINTS SATISFIED!")
            return
        
        print(f"\n⚠️  Found {total_violations} constraint violations:")
        
        if violations['forbidden_edge_violations']:
            print(f"\n🚫 Forbidden Edge Violations ({len(violations['forbidden_edge_violations'])}):")
            for parent, child, weight in violations['forbidden_edge_violations']:
                print(f"  - {parent} ✗→ {child} (weight: {weight:.4f})")
        
        if violations['missing_required_edges']:
            print(f"\n❓ Missing Required Edges ({len(violations['missing_required_edges'])}):")
            print("  (Note: These are soft constraints in DAGMA)")
            for parent, child in violations['missing_required_edges'][:10]:  # Limit output
                print(f"  - {parent} → {child}")
            if len(violations['missing_required_edges']) > 10:
                print(f"  ... and {len(violations['missing_required_edges']) - 10} more")
        
        if violations['parent_only_violations']:
            print(f"\n⚠️  Parent-Only Violations ({len(violations['parent_only_violations'])}):")
            for parent, child, weight in violations['parent_only_violations']:
                print(f"  - {parent} → {child} (weight: {weight:.4f})")
        
        if violations['child_only_violations']:
            print(f"\n⚠️  Child-Only Violations ({len(violations['child_only_violations'])}):")
            for parent, child, weight in violations['child_only_violations']:
                print(f"  - {parent} → {child} (weight: {weight:.4f})")


# Convenience function
def create_constraints(feature_names: List[str], verbose: bool = True) -> CICIDSConstraints:
    """
    Create constraint object for CICIDS2017 data
    
    Parameters
    ----------
    feature_names : list of str
        List of feature names in the data
    verbose : bool
        If True, print detailed constraint information
    
    Returns
    -------
    CICIDSConstraints
        Constraint object with all domain knowledge encoded
    """
    return CICIDSConstraints(feature_names, verbose=verbose)