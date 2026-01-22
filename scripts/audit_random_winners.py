#!/usr/bin/env python
"""
Audit Top Random Baseline Winners

Extracts the top N samples from random baseline by global gap ratio,
then subjects each to parity-sector analysis to verify if the "chaos"
is real or an artifact of parity mixing.
"""

import os
import sys
import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.final_audit import (
    build_hamiltonian_matrix,
    project_to_parity_sector,
    compute_gap_ratio
)
from src.rl.hardware import generate_sycamore_compatible_terms, SYCAMORE_5x5


def generate_random_hamiltonian(
    n_majoranas: int = 24,
    n_terms: int = 18,
    seed: int = None
) -> Tuple[List, np.ndarray]:
    """Generate a random Hamiltonian topology with couplings."""
    if seed is not None:
        np.random.seed(seed)
    
    all_terms = generate_sycamore_compatible_terms(n_majoranas, SYCAMORE_5x5, max_distance=2)
    
    # Sample random terms
    indices = np.random.choice(len(all_terms), size=min(n_terms, len(all_terms)), replace=False)
    terms = [all_terms[i] for i in indices]
    
    # Random Gaussian couplings
    couplings = np.random.normal(0, 1.0, size=len(terms))
    
    return terms, couplings


def audit_many_random(
    n_samples: int = 100,
    n_majoranas: int = 24,
    n_terms: int = 18,
    top_k: int = 20,
    output_dir: str = "random_audit_results"
) -> Dict:
    """
    Generate random Hamiltonians, compute global gap ratio,
    then audit top K through parity sectors.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print(f"RANDOM BASELINE PARITY AUDIT")
    print("=" * 60)
    print(f"Generating {n_samples} random Hamiltonians (N={n_majoranas}, M={n_terms})...")
    
    # Phase 1: Generate samples and compute global gap ratio
    samples = []
    
    for i in tqdm(range(n_samples), desc="Generating"):
        terms, couplings = generate_random_hamiltonian(n_majoranas, n_terms, seed=i)
        
        # Check coverage
        used = set()
        for t in terms:
            used.update(t)
        coverage = len(used) / n_majoranas
        
        if coverage < 1.0:
            continue  # Skip incomplete coverage
        
        # Build Hamiltonian
        H = build_hamiltonian_matrix(terms, couplings, n_majoranas)
        
        # Compute global gap ratio
        eigenvalues = np.linalg.eigvalsh(H)
        r_global = compute_gap_ratio(eigenvalues)
        
        samples.append({
            'seed': i,
            'terms': terms,
            'couplings': couplings,
            'r_global': r_global,
            'coverage': coverage
        })
    
    print(f"\nGenerated {len(samples)} samples with 100% coverage")
    
    # Sort by global gap ratio (descending)
    samples.sort(key=lambda x: x['r_global'], reverse=True)
    
    # Phase 2: Audit top K through parity sectors
    print(f"\nAuditing top {top_k} 'chaotic' samples through parity sectors...")
    
    audit_results = []
    
    for i, sample in enumerate(tqdm(samples[:top_k], desc="Parity Audit")):
        H = build_hamiltonian_matrix(sample['terms'], sample['couplings'], n_majoranas)
        
        # Project to parity sectors
        H_even = project_to_parity_sector(H, 'even')
        H_odd = project_to_parity_sector(H, 'odd')
        
        # Compute sector gap ratios
        eig_even = np.linalg.eigvalsh(H_even)
        eig_odd = np.linalg.eigvalsh(H_odd)
        
        r_even = compute_gap_ratio(eig_even)
        r_odd = compute_gap_ratio(eig_odd)
        
        result = {
            'rank': i + 1,
            'seed': sample['seed'],
            'r_global': sample['r_global'],
            'r_even': r_even,
            'r_odd': r_odd,
            'r_sector_avg': (r_even + r_odd) / 2,
            'collapsed': max(r_even, r_odd) < 0.38
        }
        audit_results.append(result)
    
    # Summary
    print("\n" + "=" * 60)
    print("PARITY AUDIT RESULTS - TOP 20 'CHAOTIC' RANDOM SAMPLES")
    print("=" * 60)
    print(f"\n{'Rank':>4} | {'Global r':>10} | {'Even r':>10} | {'Odd r':>10} | {'Status':>12}")
    print("-" * 60)
    
    n_collapsed = 0
    n_marginal = 0
    n_chaotic = 0
    
    for r in audit_results:
        status = ""
        if r['collapsed']:
            status = "❌ Collapsed"
            n_collapsed += 1
        elif max(r['r_even'], r['r_odd']) > 0.45:
            status = "⚠️ Marginal"
            n_marginal += 1
        else:
            status = "? Poisson"
            
        if max(r['r_even'], r['r_odd']) > 0.50:
            status = "✅ GOE!"
            n_chaotic += 1
            
        print(f"{r['rank']:>4} | {r['r_global']:>10.4f} | {r['r_even']:>10.4f} | {r['r_odd']:>10.4f} | {status:>12}")
    
    print("-" * 60)
    print(f"\nSUMMARY:")
    print(f"  Collapsed (r < 0.38): {n_collapsed}/{top_k} ({100*n_collapsed/top_k:.0f}%)")
    print(f"  Marginal (0.38-0.50): {top_k - n_collapsed - n_chaotic}/{top_k}")
    print(f"  True GOE (r > 0.50):  {n_chaotic}/{top_k} ({100*n_chaotic/top_k:.0f}%)")
    
    if n_chaotic == 0:
        print(f"\n🚫 RANDOM SEARCH CLOSED: Not a single 'chaotic' sample survived parity audit!")
    elif n_chaotic < 3:
        print(f"\n⚠️ EXTREMELY RARE: Only {n_chaotic} samples show true chaos")
    else:
        print(f"\n✅ Random search can find chaos, but it's rare")
    
    # Save results
    results = {
        'n_samples': n_samples,
        'n_terms': n_terms,
        'n_majoranas': n_majoranas,
        'top_k': top_k,
        'audit_results': audit_results,
        'n_collapsed': n_collapsed,
        'n_chaotic': n_chaotic
    }
    
    with open(os.path.join(output_dir, 'parity_audit_random.pkl'), 'wb') as f:
        pickle.dump(results, f)
    
    print(f"\nResults saved to: {output_dir}/parity_audit_random.pkl")
    
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Audit random baseline winners")
    parser.add_argument("--n_samples", type=int, default=500, help="Number of random samples")
    parser.add_argument("--n_terms", type=int, default=18, help="Number of terms")
    parser.add_argument("--top_k", type=int, default=20, help="Top K to audit")
    parser.add_argument("--output", type=str, default="random_audit_results", help="Output dir")
    args = parser.parse_args()
    
    audit_many_random(
        n_samples=args.n_samples,
        n_majoranas=24,
        n_terms=args.n_terms,
        top_k=args.top_k,
        output_dir=args.output
    )
