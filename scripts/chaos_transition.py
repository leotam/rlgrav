#!/usr/bin/env python
"""
Chaos Transition Characterization Script

Maps the phase transition from integrable (Poisson) to chaotic (GOE)
as a function of term count M for fixed N.
Produces the "S-curve" plot that is central to the paper.
"""

import os
import sys
import argparse
import numpy as np
import pickle
import json
from pathlib import Path
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def collect_best_hamiltonians_by_terms(
    training_dir: str = "training_runs"
) -> Dict[int, Dict]:
    """
    Collect best Hamiltonians from all runs, organized by term count.
    
    Returns:
        Dict mapping term_count -> best_hamiltonian_data
    """
    results = {}
    
    for run_dir in Path(training_dir).iterdir():
        if not run_dir.is_dir():
            continue
            
        pkl_path = run_dir / "rl_best_hamiltonian.pkl"
        if not pkl_path.exists():
            continue
        
        try:
            with open(pkl_path, 'rb') as f:
                data = pickle.load(f)
            
            n_terms = len(data.get('terms', []))
            info = data.get('info', {})
            gap_ratio = info.get('gap_ratio', 0.0)
            
            # Keep best gap ratio for each term count
            if n_terms not in results or gap_ratio > results[n_terms].get('gap_ratio', 0):
                results[n_terms] = {
                    'run': run_dir.name,
                    'n_terms': n_terms,
                    'gap_ratio': gap_ratio,
                    'pr_fraction': info.get('pr_fraction', 0.0),
                    'rigidity_ratio': info.get('rigidity_ratio', 1.0),
                    'coverage': info.get('coverage', 0.0),
                    'episode': data.get('episode', 0),
                    'terms': data.get('terms', []),
                    'couplings': data.get('couplings', [])
                }
        except Exception as e:
            print(f"Error loading {pkl_path}: {e}")
            continue
    
    return results


def generate_transition_plot(
    results: Dict[int, Dict],
    n_majoranas: int = 24,
    output_dir: str = "phase_transition_results"
) -> str:
    """
    Generate the S-curve phase transition plot.
    
    Returns:
        Path to saved plot
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Sort by term count
    term_counts = sorted(results.keys())
    gap_ratios = [results[m]['gap_ratio'] for m in term_counts]
    pr_fractions = [results[m]['pr_fraction'] for m in term_counts]
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # === Plot 1: Gap Ratio vs Term Count (S-Curve) ===
    ax1.plot(term_counts, gap_ratios, 'bo-', markersize=10, linewidth=2, label='RL Best')
    ax1.axhline(y=0.386, color='red', linestyle='--', linewidth=2, label='Poisson (0.386)')
    ax1.axhline(y=0.530, color='green', linestyle='--', linewidth=2, label='GOE (0.530)')
    ax1.axhline(y=0.41, color='orange', linestyle=':', linewidth=1.5, label='Chaos Gate (0.41)')
    
    # Shade regions
    ax1.axhspan(0.0, 0.41, alpha=0.1, color='red', label='Integrable')
    ax1.axhspan(0.50, 0.60, alpha=0.1, color='green', label='Chaotic')
    
    ax1.set_xlabel('Number of Terms $M$', fontsize=12)
    ax1.set_ylabel('Gap Ratio $\\langle r \\rangle$', fontsize=12)
    ax1.set_title(f'Chaos Phase Transition ($N={n_majoranas}$)', fontsize=14)
    ax1.legend(loc='lower right')
    ax1.grid(alpha=0.3)
    ax1.set_ylim(0.35, 0.60)
    
    # === Plot 2: Participation Ratio vs Term Count ===
    ax2.plot(term_counts, pr_fractions, 'go-', markersize=10, linewidth=2, label='PR')
    ax2.axhline(y=0.20, color='orange', linestyle='--', linewidth=2, label='Localization Threshold')
    
    ax2.set_xlabel('Number of Terms $M$', fontsize=12)
    ax2.set_ylabel('Participation Ratio (PR/dim)', fontsize=12)
    ax2.set_title(f'Delocalization vs Term Count ($N={n_majoranas}$)', fontsize=14)
    ax2.legend(loc='lower right')
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, f"phase_transition_N{n_majoranas}.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    
    return plot_path


def generate_summary_table(results: Dict[int, Dict]) -> str:
    """Generate a markdown summary table."""
    lines = [
        "| M (Terms) | Gap Ratio | PR | Rigidity | Run | Status |",
        "|-----------|-----------|-----|----------|-----|--------|"
    ]
    
    for m in sorted(results.keys()):
        r = results[m]
        status = "✅ Chaotic" if r['gap_ratio'] >= 0.50 else "⚠️ Marginal" if r['gap_ratio'] >= 0.41 else "❌ Integrable"
        lines.append(f"| {m} | {r['gap_ratio']:.3f} | {r['pr_fraction']:.3f} | {r['rigidity_ratio']:.2f} | {r['run']} | {status} |")
    
    return "\n".join(lines)


def find_critical_point(results: Dict[int, Dict]) -> Tuple[int, int]:
    """
    Find the critical term count M* where chaos turns on.
    
    Returns:
        (M_below_threshold, M_above_threshold)
    """
    term_counts = sorted(results.keys())
    
    for i, m in enumerate(term_counts):
        if results[m]['gap_ratio'] >= 0.50:
            if i > 0:
                return term_counts[i-1], m
            else:
                return m, m
    
    # No chaotic solution found
    return max(term_counts), None


def main():
    parser = argparse.ArgumentParser(description="Chaos transition analysis")
    parser.add_argument("--training_dir", type=str, default="training_runs",
                        help="Directory containing training runs")
    parser.add_argument("--n_majoranas", type=int, default=24,
                        help="Number of Majoranas")
    parser.add_argument("--output", type=str, default="phase_transition_results",
                        help="Output directory")
    args = parser.parse_args()
    
    print("="*60)
    print("CHAOS TRANSITION CHARACTERIZATION")
    print("="*60)
    
    # Collect results
    print(f"\nScanning {args.training_dir}...")
    results = collect_best_hamiltonians_by_terms(args.training_dir)
    
    if not results:
        print("No results found!")
        return
    
    print(f"Found {len(results)} unique term counts with results")
    
    # Generate plot
    plot_path = generate_transition_plot(results, args.n_majoranas, args.output)
    print(f"\nPhase transition plot saved to: {plot_path}")
    
    # Print summary table
    print("\n" + generate_summary_table(results))
    
    # Find critical point
    m_below, m_above = find_critical_point(results)
    if m_above:
        print(f"\n🎯 Critical Point: Chaos turns on between M={m_below} and M={m_above}")
    else:
        print(f"\n⚠️ No chaotic solution found yet (max M tested: {m_below})")
    
    # Save summary
    summary = {
        "n_majoranas": args.n_majoranas,
        "results_by_terms": {str(k): v for k, v in results.items()},
        "critical_point": {"below": m_below, "above": m_above}
    }
    
    summary_path = os.path.join(args.output, "transition_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    main()
