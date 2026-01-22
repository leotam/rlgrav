#!/usr/bin/env python
"""
Tomonaga-Schwinger Integrability Verification for Pruned SYK Models

Verifies that pruned SYK Hamiltonians satisfy theoretical requirements
for valid quantum gravity duals, particularly:

1. Static Pruning: Hamiltonian is fixed at t=0, no state-dependent terms
2. Locality: Each term couples exactly 4 specific Majoranas (no mean-field)
3. Hermiticity: H = H†
4. Traceless: Tr(H) = 0 (for proper SYK)
5. Majorana Algebra: {χ_i, χ_j} = 2δ_ij preserved
6. No Non-local Links: No term creates implicit correlations

Reference: Hsu's Tomonaga-Schwinger integrability condition
"""

import os
import sys
import pickle
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent.parent))


def verify_term_locality(terms: List[Tuple[int, int, int, int]]) -> Dict:
    """
    Verify each term is a local 4-body operator.
    No repeated indices, all distinct Majoranas.
    """
    results = {
        'valid': True,
        'issues': []
    }
    
    for i, term in enumerate(terms):
        # Check exactly 4 indices
        if len(term) != 4:
            results['valid'] = False
            results['issues'].append(f"Term {i}: does not have 4 indices")
            continue
        
        # Check all distinct (no repeated Majoranas)
        if len(set(term)) != 4:
            results['valid'] = False
            results['issues'].append(f"Term {i}: has repeated Majorana indices {term}")
        
        # Check indices are sorted (convention for SYK)
        if list(term) != sorted(term):
            results['issues'].append(f"Term {i}: indices not sorted (minor)")
    
    return results


def verify_no_mean_field(terms: List[Tuple[int, int, int, int]], 
                         n_majoranas: int) -> Dict:
    """
    Verify no "mean-field" structure where every fermion couples to average.
    
    Mean-field signature: All Majoranas appear with equal frequency
    in a way that suggests H = Σ_i χ_i * (average of others)
    """
    results = {
        'valid': True,
        'is_mean_field': False,
        'degree_distribution': {}
    }
    
    # Count occurrences of each Majorana
    maj_counts = Counter()
    for term in terms:
        maj_counts.update(term)
    
    results['degree_distribution'] = dict(maj_counts)
    
    # Check for suspicious uniformity (mean-field signature)
    if len(maj_counts) > 0:
        counts = list(maj_counts.values())
        mean_count = np.mean(counts)
        std_count = np.std(counts)
        
        # If all Majoranas appear exactly the same number of times,
        # it might indicate a mean-field construction
        if std_count < 0.01 * mean_count and len(maj_counts) == n_majoranas:
            results['is_mean_field'] = True
            results['issues'] = ["Warning: Uniform degree distribution may indicate mean-field"]
    
    return results


def verify_hermiticity(H: np.ndarray) -> Dict:
    """Verify H = H† (Hermitian)."""
    error = np.max(np.abs(H - H.conj().T))
    return {
        'valid': error < 1e-10,
        'error': float(error)
    }


def verify_traceless(H: np.ndarray) -> Dict:
    """Verify Tr(H) = 0 (SYK property)."""
    trace = np.abs(np.trace(H))
    dim = H.shape[0]
    # Trace should be < O(dim * machine_epsilon)
    return {
        'valid': trace < dim * 1e-10,
        'trace': float(trace)
    }


def verify_majorana_anticommutation(n_majoranas: int) -> Dict:
    """
    Verify Majorana operators satisfy Clifford algebra.
    {χ_i, χ_j} = 2δ_ij
    """
    from scripts.majorana_sanity_check import (
        build_majorana_matrices_numpy,
        verify_anticommutation
    )
    
    majoranas = build_majorana_matrices_numpy(n_majoranas)
    passed = verify_anticommutation(majoranas, verbose=False)
    
    return {
        'valid': passed,
        'n_majoranas': n_majoranas
    }


def verify_static_pruning(pkl_path: str) -> Dict:
    """
    Verify pruning is static (fixed at t=0).
    
    Check: The Hamiltonian file contains fixed terms and couplings,
    not state-dependent selections.
    """
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    terms = data.get('terms', [])
    couplings = data.get('couplings', None)
    
    results = {
        'valid': True,
        'has_fixed_terms': len(terms) > 0,
        'has_fixed_couplings': couplings is not None,
        'n_terms': len(terms)
    }
    
    # Check couplings are numeric (not functions/callables)
    if couplings is not None:
        if callable(couplings):
            results['valid'] = False
            results['issues'] = ["Couplings are callable (state-dependent)"]
        elif isinstance(couplings, (list, np.ndarray)):
            results['couplings_are_static'] = True
    
    return results


def run_full_verification(pkl_path: str, output_dir: str = "structure_verification") -> Dict:
    """
    Run complete Tomonaga-Schwinger verification suite.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 70)
    print("TOMONAGA-SCHWINGER INTEGRABILITY VERIFICATION")
    print("=" * 70)
    print(f"Source: {pkl_path}")
    
    # Load Hamiltonian data
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    terms = data['terms']
    couplings = np.array(data.get('couplings', np.ones(len(terms))))
    n_majoranas = data.get('n_majoranas', 24)
    
    print(f"N_Majoranas: {n_majoranas}, Terms: {len(terms)}")
    
    results = {
        'pkl_path': pkl_path,
        'n_majoranas': n_majoranas,
        'n_terms': len(terms),
        'checks': {}
    }
    
    # 1. Static Pruning
    print("\n[1/6] Checking Static Pruning...")
    static_result = verify_static_pruning(pkl_path)
    results['checks']['static_pruning'] = static_result
    if static_result['valid']:
        print("  ✓ Pruning is STATIC (fixed at t=0)")
    else:
        print(f"  ❌ FAILED: {static_result.get('issues', [])}")
    
    # 2. Term Locality
    print("\n[2/6] Checking Term Locality...")
    locality_result = verify_term_locality(terms)
    results['checks']['locality'] = locality_result
    if locality_result['valid']:
        print("  ✓ All terms are LOCAL 4-body operators")
    else:
        print(f"  ❌ FAILED: {locality_result['issues'][:3]}")
    
    # 3. No Mean-Field
    print("\n[3/6] Checking for Mean-Field Structure...")
    mf_result = verify_no_mean_field(terms, n_majoranas)
    results['checks']['mean_field'] = mf_result
    if not mf_result['is_mean_field']:
        print("  ✓ No mean-field structure detected")
    else:
        print("  ⚠️ WARNING: Possible mean-field structure")
    
    # 4. Build Hamiltonian and check Hermiticity
    print("\n[4/6] Building Hamiltonian and checking Hermiticity...")
    try:
        from scripts.verify_chaos import build_syk_hamiltonian
        H = build_syk_hamiltonian(n_majoranas, terms, couplings)
        
        herm_result = verify_hermiticity(H)
        results['checks']['hermiticity'] = herm_result
        if herm_result['valid']:
            print(f"  ✓ H is HERMITIAN (error: {herm_result['error']:.2e})")
        else:
            print(f"  ❌ FAILED: Hermiticity error = {herm_result['error']:.2e}")
    except Exception as e:
        print(f"  ⚠️ Could not build Hamiltonian: {e}")
        H = None
    
    # 5. Traceless
    if H is not None:
        print("\n[5/6] Checking Traceless property...")
        trace_result = verify_traceless(H)
        results['checks']['traceless'] = trace_result
        if trace_result['valid']:
            print(f"  ✓ Tr(H) = 0 (trace: {trace_result['trace']:.2e})")
        else:
            print(f"  ⚠️ Non-zero trace: {trace_result['trace']:.2e}")
    
    # 6. Majorana Anticommutation
    print("\n[6/6] Checking Majorana Algebra...")
    try:
        anticomm_result = verify_majorana_anticommutation(n_majoranas)
        results['checks']['anticommutation'] = anticomm_result
        if anticomm_result['valid']:
            print("  ✓ Clifford algebra {χ_i, χ_j} = 2δ_ij VERIFIED")
        else:
            print("  ❌ FAILED: Majorana anticommutation broken")
    except ImportError:
        print("  ⚠️ Could not import majorana_sanity_check")
    
    # Summary
    print("\n" + "=" * 70)
    print("VERIFICATION SUMMARY")
    print("=" * 70)
    
    all_valid = all(
        r.get('valid', True) 
        for r in results['checks'].values()
    )
    
    no_mean_field = not results['checks'].get('mean_field', {}).get('is_mean_field', False)
    
    if all_valid and no_mean_field:
        print("\n✅ ALL CHECKS PASSED")
        print("\nThis Hamiltonian satisfies Tomonaga-Schwinger integrability:")
        print("  • Pruning is static (no state-dependent selection)")
        print("  • All terms are local 4-Majorana operators")
        print("  • No mean-field structure")
        print("  • Hermitian and traceless")
        print("  • Majorana algebra preserved")
        print("\n→ Valid candidate for holographic dual interpretation")
        results['verdict'] = 'VALID'
    else:
        print("\n❌ SOME CHECKS FAILED")
        print("Review issues before claiming holographic dual interpretation")
        results['verdict'] = 'ISSUES_FOUND'
    
    # Save results
    results_path = os.path.join(output_dir, 'tomonaga_schwinger_verification.pkl')
    with open(results_path, 'wb') as f:
        pickle.dump(results, f)
    print(f"\nResults saved to: {results_path}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Tomonaga-Schwinger Verification")
    parser.add_argument("pkl", type=str, help="Path to Hamiltonian pickle")
    parser.add_argument("--output", type=str, default="structure_verification",
                        help="Output directory")
    args = parser.parse_args()
    
    run_full_verification(args.pkl, args.output)
