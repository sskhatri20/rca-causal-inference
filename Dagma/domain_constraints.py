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
            name_lower = name.lower().strip()
            # Duration is parent (but NOT rates like flow_bytes_s)
            if 'duration' in name_lower and not name_lower.endswith('_s'):
                parent_only.append(name)
        
        # 2. RAW PACKET COUNTS: Fundamental observations
        for name in self.feature_names:
            name_lower = name.lower().strip()
            # Total packet counts (not rates, not lengths)
            if ('total_fwd_packets' in name_lower or 
                'total_backward_packets' in name_lower):
                parent_only.append(name)
        
        # 3. HEADER LENGTHS: Raw protocol data (but not _1 suffix which might be derived)
        for name in self.feature_names:
            name_lower = name.lower().strip()
            if ('header_length' in name_lower and 
                not name_lower.endswith('_1')):  # fwd_header_length, bwd_header_length
                parent_only.append(name)
        
        # 4. TCP FLAGS: Set at packet creation
        for name in self.feature_names:
            name_lower = name.lower().strip()
            flag_types = ['fin_flag_count', 'syn_flag_count', 'rst_flag_count', 
                        'psh_flag_count', 'ack_flag_count', 'urg_flag_count',
                        'ece_flag_count']
            if any(flag in name_lower for flag in flag_types):
                parent_only.append(name)
        
        # 5. PORT: Network addressing (fundamental)
        for name in self.feature_names:
            if 'port' in name.lower():
                parent_only.append(name)
        
        # 6. RAW TOTALS: Total length, total IAT
        for name in self.feature_names:
            name_lower = name.lower().strip()
            if ('total_length' in name_lower or 
                'fwd_iat_total' in name_lower or 
                'bwd_iat_total' in name_lower):
                parent_only.append(name)
        
        # 7. TIMESTAMP: Time is always fundamental
        for name in self.feature_names:
            if 'ts_unix' in name.lower() or 'timestamp' in name.lower():
                parent_only.append(name)
        
        return list(set(parent_only))  # Remove duplicates
    
    def _identify_child_only(self) -> List[str]:
        """
        Identify features that can ONLY be children (always derived)
        
        These are computed statistics that cannot cause raw measurements.
        """
        child_only = []
        
        # 1. RATES: Always derived (value / duration or value / time)
        for name in self.feature_names:
            name_lower = name.lower().strip()
            # Features ending in _s are rates (flow_bytes_s, flow_packets_s, etc.)
            # But NOT if they're in the parent list (like duration_s)
            if name_lower.endswith('_s') and 'duration' not in name_lower:
                child_only.append(name)
        
        # 2. STATISTICS: Mean, Std, Max, Min, Variance
        for name in self.feature_names:
            name_lower = name.lower().strip()
            stat_keywords = ['_mean', '_std', '_max', '_min', '_variance']
            
            # Packet length statistics (clearly derived from counts)
            if 'packet_length' in name_lower and any(kw in name_lower for kw in stat_keywords):
                child_only.append(name)
            
            # IAT statistics (mean, std, max, min - but not total)
            if 'iat' in name_lower and any(kw in name_lower for kw in stat_keywords):
                child_only.append(name)
            
            # Active/Idle statistics (all derived)
            if ('active_' in name_lower or 'idle_' in name_lower) and any(kw in name_lower for kw in stat_keywords):
                child_only.append(name)
        
        # 3. RATIOS: Always derived
        for name in self.feature_names:
            name_lower = name.lower().strip()
            if 'ratio' in name_lower or 'down_up' in name_lower:
                child_only.append(name)
        
        # 4. AVERAGES: Average packet size, segment sizes
        for name in self.feature_names:
            name_lower = name.lower().strip()
            if name_lower.startswith('avg_') or name_lower.startswith('average_'):
                child_only.append(name)
        
        return list(set(child_only))  # Remove duplicates
    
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
        rate_features = [n for n in self.feature_names if n.lower().endswith('_s')]
        
        for rate_name in rate_features:
            if rate_name not in self.name_to_idx:
                continue
            rate_idx = self.name_to_idx[rate_name]
            
            # Rate cannot cause duration
            if 'flow_duration' in self.name_to_idx:
                dur_idx = self.name_to_idx['flow_duration']
                forbidden.append((rate_idx, dur_idx))
            
            # flow_bytes_s cannot cause total lengths
            if 'bytes' in rate_name.lower():
                for total_name in ['total_length_of_fwd_packets', 'total_length_of_bwd_packets']:
                    if total_name in self.name_to_idx:
                        total_idx = self.name_to_idx[total_name]
                        forbidden.append((rate_idx, total_idx))
            
            # flow_packets_s, fwd_packets_s, bwd_packets_s cannot cause packet counts
            if 'packets' in rate_name.lower():
                for count_name in ['total_fwd_packets', 'total_backward_packets']:
                    if count_name in self.name_to_idx:
                        count_idx = self.name_to_idx[count_name]
                        forbidden.append((rate_idx, count_idx))
        
        # RULE 3: Statistics cannot cause raw counts/totals
        stat_keywords = ['_mean', '_std', '_max', '_min', '_variance']
        
        for name in self.feature_names:
            if not any(kw in name.lower() for kw in stat_keywords):
                continue
            if name not in self.name_to_idx:
                continue
            stat_idx = self.name_to_idx[name]
            
            # Packet length statistics cannot cause packet counts
            if 'packet_length' in name.lower():
                for count_name in ['total_fwd_packets', 'total_backward_packets']:
                    if count_name in self.name_to_idx:
                        count_idx = self.name_to_idx[count_name]
                        forbidden.append((stat_idx, count_idx))
                
                # Also cannot cause total lengths
                for total_name in ['total_length_of_fwd_packets', 'total_length_of_bwd_packets']:
                    if total_name in self.name_to_idx:
                        total_idx = self.name_to_idx[total_name]
                        forbidden.append((stat_idx, total_idx))
            
            # IAT statistics cannot cause IAT totals
            if 'iat' in name.lower():
                if 'fwd' in name.lower() and 'fwd_iat_total' in self.name_to_idx:
                    forbidden.append((stat_idx, self.name_to_idx['fwd_iat_total']))
                if 'bwd' in name.lower() and 'bwd_iat_total' in self.name_to_idx:
                    forbidden.append((stat_idx, self.name_to_idx['bwd_iat_total']))
        
        # RULE 4: Ratios cannot cause their components
        if 'down_up_ratio' in self.name_to_idx:
            ratio_idx = self.name_to_idx['down_up_ratio']
            # Ratio cannot cause packet counts or lengths
            for base_name in ['total_fwd_packets', 'total_backward_packets',
                            'total_length_of_fwd_packets', 'total_length_of_bwd_packets']:
                if base_name in self.name_to_idx:
                    forbidden.append((ratio_idx, self.name_to_idx[base_name]))
        
        # RULE 5: Averages cannot cause totals or counts
        avg_features = [n for n in self.feature_names if 'avg_' in n.lower() or 'average_' in n.lower()]
        
        for avg_name in avg_features:
            if avg_name not in self.name_to_idx:
                continue
            avg_idx = self.name_to_idx[avg_name]
            
            # Average packet size cannot cause packet counts
            if 'packet' in avg_name.lower():
                for count_name in ['total_fwd_packets', 'total_backward_packets']:
                    if count_name in self.name_to_idx:
                        forbidden.append((avg_idx, self.name_to_idx[count_name]))
            
            # Average segment size cannot cause totals
            if 'segment' in avg_name.lower():
                for total_name in ['total_length_of_fwd_packets', 'total_length_of_bwd_packets']:
                    if total_name in self.name_to_idx:
                        forbidden.append((avg_idx, self.name_to_idx[total_name]))
        
        # RULE 6: Derived window/subflow features cannot cause base counts
        derived_features = ['init_win_bytes_forward', 'init_win_bytes_backward',
                        'subflow_fwd_packets', 'subflow_fwd_bytes',
                        'subflow_bwd_packets', 'subflow_bwd_bytes']
        
        for derived_name in derived_features:
            if derived_name not in self.name_to_idx:
                continue
            derived_idx = self.name_to_idx[derived_name]
            
            # Cannot cause base packet counts
            for base_name in ['total_fwd_packets', 'total_backward_packets']:
                if base_name in self.name_to_idx:
                    forbidden.append((derived_idx, self.name_to_idx[base_name]))
        
        # RULE 7: Active/Idle statistics cannot cause duration
        active_idle_features = [n for n in self.feature_names 
                            if 'active_' in n.lower() or 'idle_' in n.lower()]
        
        for ai_name in active_idle_features:
            if ai_name not in self.name_to_idx:
                continue
            ai_idx = self.name_to_idx[ai_name]
            
            # Cannot cause flow duration
            if 'flow_duration' in self.name_to_idx:
                forbidden.append((ai_idx, self.name_to_idx['flow_duration']))
        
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
        duration_names = [n for n in self.feature_names if 'duration' in n.lower() and not n.lower().endswith('_s')]
        rate_names = [n for n in self.feature_names if n.lower().endswith('_s')]
        
        for dur_name in duration_names:
            if dur_name not in self.name_to_idx:
                continue
            dur_idx = self.name_to_idx[dur_name]
            
            for rate_name in rate_names:
                if rate_name not in self.name_to_idx:
                    continue
                rate_idx = self.name_to_idx[rate_name]
                required.append((dur_idx, rate_idx))
        
        # RULE 2: Total bytes → Flow Bytes/s
        if 'total_length_of_fwd_packets' in self.name_to_idx and 'flow_bytes_s' in self.name_to_idx:
            required.append((self.name_to_idx['total_length_of_fwd_packets'], 
                            self.name_to_idx['flow_bytes_s']))
        
        if 'total_length_of_bwd_packets' in self.name_to_idx and 'flow_bytes_s' in self.name_to_idx:
            required.append((self.name_to_idx['total_length_of_bwd_packets'], 
                            self.name_to_idx['flow_bytes_s']))
        
        # RULE 3: Total Packets → Packet statistics
        if 'total_fwd_packets' in self.name_to_idx:
            total_fwd_idx = self.name_to_idx['total_fwd_packets']
            
            # Forward packet statistics
            fwd_stats = ['fwd_packet_length_mean', 'fwd_packet_length_std', 
                        'fwd_packet_length_max', 'fwd_packet_length_min']
            for stat_name in fwd_stats:
                if stat_name in self.name_to_idx:
                    required.append((total_fwd_idx, self.name_to_idx[stat_name]))
        
        if 'total_backward_packets' in self.name_to_idx:
            total_bwd_idx = self.name_to_idx['total_backward_packets']
            
            # Backward packet statistics
            bwd_stats = ['bwd_packet_length_mean', 'bwd_packet_length_std',
                        'bwd_packet_length_max', 'bwd_packet_length_min']
            for stat_name in bwd_stats:
                if stat_name in self.name_to_idx:
                    required.append((total_bwd_idx, self.name_to_idx[stat_name]))
        
        # RULE 4: Total Length → Packet Length Mean
        if 'total_length_of_fwd_packets' in self.name_to_idx and 'fwd_packet_length_mean' in self.name_to_idx:
            required.append((self.name_to_idx['total_length_of_fwd_packets'],
                            self.name_to_idx['fwd_packet_length_mean']))
        
        if 'total_length_of_bwd_packets' in self.name_to_idx and 'bwd_packet_length_mean' in self.name_to_idx:
            required.append((self.name_to_idx['total_length_of_bwd_packets'],
                            self.name_to_idx['bwd_packet_length_mean']))
        
        # RULE 5: IAT Total → IAT statistics
        if 'fwd_iat_total' in self.name_to_idx:
            fwd_iat_total_idx = self.name_to_idx['fwd_iat_total']
            fwd_iat_stats = ['fwd_iat_mean', 'fwd_iat_std', 'fwd_iat_max', 'fwd_iat_min']
            for stat_name in fwd_iat_stats:
                if stat_name in self.name_to_idx:
                    required.append((fwd_iat_total_idx, self.name_to_idx[stat_name]))
        
        if 'bwd_iat_total' in self.name_to_idx:
            bwd_iat_total_idx = self.name_to_idx['bwd_iat_total']
            bwd_iat_stats = ['bwd_iat_mean', 'bwd_iat_std', 'bwd_iat_max', 'bwd_iat_min']
            for stat_name in bwd_iat_stats:
                if stat_name in self.name_to_idx:
                    required.append((bwd_iat_total_idx, self.name_to_idx[stat_name]))
        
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
        
        # Convert empty tuples to None (DAGMA expects None, not empty tuple)
        exclude_edges = self.exclude_edges if len(self.exclude_edges) > 0 else None
        include_edges = self.include_edges if len(self.include_edges) > 0 else None

        return exclude_edges, include_edges
    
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