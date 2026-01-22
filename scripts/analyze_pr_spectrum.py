#!/usr/bin/env python
"""
Participation Ratio Spectrum Analysis for SYK Hamiltonians

Rigorous analysis of eigenstate delocalization across energy scales.
This is a standard diagnostic for Many-Body Localization (MBL) vs Chaos.

NO unsubstantiated claims about gravity or wormholes.
Pure condensed matter physics analysis.

Key diagnostics:
1. PR(E) vs Energy: How delocalized are states at each energy?
2. PR statistics: Mean, variance, and distribution
3. MBL vs ETH classification: Do mid-spectrum states delocalize?
"""

import os
import sys
import pickle
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Tuple, Dict
from scipy.stats import gaussian_kde

sys.path.insert(0, str(Path(__file__).parent.parent))


def build_hamiltonian_from_pkl(pkl_path: str) -> Tuple[np.ndarray, Dict]:
    """Load Hamiltonian and build matrix."""
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    terms = data['terms']
    couplings = np.array(data.get('couplings', np.ones(len(terms))))
    n_maj = data.get('n_majoranas', 24)
    
    # Use GPU-compatible builder
    from scripts.verify_chaos import build_syk_hamiltonian
    H = build_syk_hamiltonian(n_maj, terms, couplings)
    
    return H, {'n_majoranas': n_maj, 'n_terms': len(terms), 'pkl_path': pkl_path}


def compute_pr_spectrum(H: np.ndarray) -> Dict:
    """
    Compute Participation Ratio for each eigenstate.
    
    PR = 1 / Σ_i |ψ_i|^4
    
    Normalized PR = PR / dim
    
    GOE random matrix: PR ≈ dim/3 (ergodic)
    Localized: PR ≈ 1 (single state dominates)
    """
    dim = H.shape[0]
    
    # Full diagonalization
    eigenvalues, eigenvectors = np.linalg.eigh(H)
    
    # Compute PR for each eigenstate
    pr_values = []
    normalized_pr = []
    
    for i in range(dim):
        psi = eigenvectors[:, i]
        ipr = np.sum(np.abs(psi)**4)  # Inverse PR
        pr = 1.0 / ipr if ipr > 0 else 0
        pr_values.append(pr)
        normalized_pr.append(pr / dim)
    
    return {
        'eigenvalues': eigenvalues,
        'pr_values': np.array(pr_values),
        'normalized_pr': np.array(normalized_pr),
        'dim': dim
    }


def analyze_pr_by_energy(eigenvalues: np.ndarray, 
                         pr_values: np.ndarray,
                         n_bands: int = 10) -> Dict:
    """
    Analyze PR as a function of energy (band analysis).
    
    ETH prediction: PR should be uniform across bands
    MBL: PR varies significantly with energy
    """
    n = len(eigenvalues)
    band_size = n // n_bands
    
    band_results = []
    for i in range(n_bands):
        start = i * band_size
        end = start + band_size if i < n_bands - 1 else n
        
        band_pr = pr_values[start:end]
        band_E = eigenvalues[start:end]
        
        band_results.append({
            'band': i,
            'E_min': band_E[0],
            'E_max': band_E[-1],
            'E_mean': np.mean(band_E),
            'pr_mean': np.mean(band_pr),
            'pr_std': np.std(band_pr),
            'pr_min': np.min(band_pr),
            'pr_max': np.max(band_pr)
        })
    
    # Check for energy-dependent structure (MBL signature)
    pr_means = [b['pr_mean'] for b in band_results]
    pr_variation = np.std(pr_means) / np.mean(pr_means) if np.mean(pr_means) > 0 else 0
    
    return {
        'bands': band_results,
        'pr_variation': pr_variation,
        'is_uniform': pr_variation < 0.1,  # Less than 10% variation = uniform
        'diagnosis': 'ETH-like (ergodic)' if pr_variation < 0.1 else 'Energy-dependent (MBL-like)'
    }


def compare_pr_spectra(pkl_paths: List[str], 
                       names: List[str],
                       output_dir: str = "pr_analysis") -> Dict:
    """
    Compare PR spectra for multiple Hamiltonians.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 80)
    print("PARTICIPATION RATIO SPECTRUM ANALYSIS")
    print("Standard MBL vs Chaos Diagnostic")
    print("=" * 80)
    
    all_results = []
    
    for pkl_path, name in zip(pkl_paths, names):
        print(f"\n{'='*40}")
        print(f"Analyzing: {name}")
        print(f"{'='*40}")
        
        # Build Hamiltonian
        H, meta = build_hamiltonian_from_pkl(pkl_path)
        print(f"  Terms: {meta['n_terms']}, N_Majoranas: {meta['n_majoranas']}")
        print(f"  Hilbert space dimension: {H.shape[0]}")
        
        # Compute PR spectrum
        print("  Computing eigendecomposition...")
        pr_data = compute_pr_spectrum(H)
        
        # Band analysis
        band_analysis = analyze_pr_by_energy(
            pr_data['eigenvalues'], 
            pr_data['pr_values']
        )
        
        # Statistics
        mean_pr = np.mean(pr_data['normalized_pr'])
        std_pr = np.std(pr_data['normalized_pr'])
        
        print(f"\n  PR Statistics:")
        print(f"    Mean normalized PR: {mean_pr:.4f}")
        print(f"    Std normalized PR: {std_pr:.4f}")
        print(f"    Min PR: {np.min(pr_data['pr_values']):.1f}")
        print(f"    Max PR: {np.max(pr_data['pr_values']):.1f}")
        
        print(f"\n  Energy Band Analysis:")
        print(f"    PR variation across bands: {band_analysis['pr_variation']:.4f}")
        print(f"    Diagnosis: {band_analysis['diagnosis']}")
        
        # GOE comparison
        goe_pr = pr_data['dim'] / 3  # GOE prediction
        print(f"\n  GOE Comparison:")
        print(f"    Expected PR (GOE): {goe_pr:.1f}")
        print(f"    Observed mean PR: {np.mean(pr_data['pr_values']):.1f}")
        print(f"    Ratio to GOE: {np.mean(pr_data['pr_values']) / goe_pr:.3f}")
        
        result = {
            'name': name,
            'meta': meta,
            'mean_normalized_pr': mean_pr,
            'std_normalized_pr': std_pr,
            'mean_pr': np.mean(pr_data['pr_values']),
            'goe_ratio': np.mean(pr_data['pr_values']) / goe_pr,
            'band_analysis': band_analysis,
            'eigenvalues': pr_data['eigenvalues'],
            'pr_values': pr_data['pr_values'],
            'normalized_pr': pr_data['normalized_pr']
        }
        all_results.append(result)
    
    # Comparison plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    colors = ['blue', 'red', 'green', 'orange']
    
    # Plot 1: PR vs Energy
    ax = axes[0, 0]
    for i, r in enumerate(all_results):
        E = r['eigenvalues']
        PR = r['normalized_pr']
        ax.scatter(E, PR, alpha=0.3, s=1, c=colors[i % len(colors)], label=r['name'])
    ax.set_xlabel('Energy E')
    ax.set_ylabel('Normalized PR')
    ax.set_title('Participation Ratio vs Energy')
    ax.legend()
    
    # Plot 2: PR histogram
    ax = axes[0, 1]
    for i, r in enumerate(all_results):
        ax.hist(r['normalized_pr'], bins=50, alpha=0.5, 
               label=f"{r['name']} (mean={r['mean_normalized_pr']:.3f})",
               color=colors[i % len(colors)])
    ax.set_xlabel('Normalized PR')
    ax.set_ylabel('Count')
    ax.set_title('PR Distribution')
    ax.legend()
    
    # Plot 3: Band-averaged PR
    ax = axes[1, 0]
    for i, r in enumerate(all_results):
        bands = r['band_analysis']['bands']
        E_means = [b['E_mean'] for b in bands]
        pr_means = [b['pr_mean'] for b in bands]
        pr_stds = [b['pr_std'] for b in bands]
        ax.errorbar(E_means, pr_means, yerr=pr_stds, 
                   label=r['name'], marker='o', capsize=3,
                   color=colors[i % len(colors)])
    ax.set_xlabel('Energy Band')
    ax.set_ylabel('Mean PR in Band')
    ax.set_title('PR by Energy Band (ETH: should be flat)')
    ax.legend()
    
    # Plot 4: Summary comparison
    ax = axes[1, 1]
    names = [r['name'] for r in all_results]
    goe_ratios = [r['goe_ratio'] for r in all_results]
    x_pos = np.arange(len(names))
    bars = ax.bar(x_pos, goe_ratios, color=colors[:len(names)])
    ax.axhline(y=1.0, color='black', linestyle='--', label='GOE expectation')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(names)
    ax.set_ylabel('Observed PR / GOE PR')
    ax.set_title('Ergodicity: PR Ratio to GOE Prediction')
    ax.legend()
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'pr_spectrum_comparison.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Visualization saved to: {plot_path}")
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY: MBL vs CHAOS CLASSIFICATION")
    print("=" * 80)
    
    print(f"\n{'Hamiltonian':<20} {'Mean PR/dim':<12} {'GOE ratio':<12} {'Band Var':<12} {'Diagnosis':<20}")
    print("-" * 80)
    for r in all_results:
        print(f"{r['name']:<20} {r['mean_normalized_pr']:<12.4f} {r['goe_ratio']:<12.3f} "
              f"{r['band_analysis']['pr_variation']:<12.4f} {r['band_analysis']['diagnosis']:<20}")
    
    # Save results
    results_path = os.path.join(output_dir, 'pr_spectrum_analysis.pkl')
    with open(results_path, 'wb') as f:
        pickle.dump(all_results, f)
    print(f"\n  Results saved to: {results_path}")
    
    return all_results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="PR Spectrum Analysis")
    parser.add_argument("pkl_files", nargs='+', help="Paths to Hamiltonian pickles")
    parser.add_argument("--names", nargs='+', help="Names for each Hamiltonian")
    parser.add_argument("--output", type=str, default="pr_analysis",
                        help="Output directory")
    args = parser.parse_args()
    
    names = args.names if args.names else [f"H{i+1}" for i in range(len(args.pkl_files))]
    
    compare_pr_spectra(args.pkl_files, names, args.output)
