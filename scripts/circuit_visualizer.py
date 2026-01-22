#!/usr/bin/env python
"""
Circuit Visualizer for Sycamore Mapping

Generates visual circuit diagrams showing how discovered Hamiltonians
map to the Sycamore 5x5 grid.
"""

import os
import sys
import argparse
import pickle
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rl.hardware import SYCAMORE_5x5, estimate_hardware_cost_2d


def visualize_sycamore_grid(
    terms: List[Tuple[int, int, int, int]],
    n_majoranas: int = 24,
    output_path: Optional[str] = None,
    title: str = "SYK Hamiltonian on Sycamore Grid"
) -> plt.Figure:
    """
    Visualize which qubits and connections are used on the Sycamore grid.
    
    Args:
        terms: List of (i,j,k,l) Majorana index tuples
        n_majoranas: Number of Majoranas
        output_path: Optional path to save figure
        title: Figure title
        
    Returns:
        matplotlib Figure
    """
    n_qubits = n_majoranas // 2
    grid = SYCAMORE_5x5
    
    # Get qubit positions
    qubit_positions = grid['qubit_positions']
    connectivity = grid['connectivity']
    
    # Count Majorana usage per qubit
    qubit_usage = {i: 0 for i in range(n_qubits)}
    for term in terms:
        for maj_idx in term:
            qubit_idx = maj_idx // 2
            if qubit_idx < n_qubits:
                qubit_usage[qubit_idx] += 1
    
    # Count edge usage (which connections are used)
    edge_usage = {}
    for term in terms:
        qubits_in_term = sorted(set(m // 2 for m in term if m // 2 < n_qubits))
        for i in range(len(qubits_in_term)):
            for j in range(i+1, len(qubits_in_term)):
                edge = (qubits_in_term[i], qubits_in_term[j])
                edge_usage[edge] = edge_usage.get(edge, 0) + 1
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Draw grid edges (all possible connections)
    for (q1, q2) in connectivity:
        if q1 < n_qubits and q2 < n_qubits:
            if q1 in qubit_positions and q2 in qubit_positions:
                x1, y1 = qubit_positions[q1]
                x2, y2 = qubit_positions[q2]
                ax.plot([x1, x2], [y1, y2], 'lightgray', linewidth=2, zorder=1)
    
    # Draw used edges (colored by usage intensity)
    max_edge_usage = max(edge_usage.values()) if edge_usage else 1
    for (q1, q2), count in edge_usage.items():
        if q1 in qubit_positions and q2 in qubit_positions:
            x1, y1 = qubit_positions[q1]
            x2, y2 = qubit_positions[q2]
            intensity = count / max_edge_usage
            color = plt.cm.Reds(0.3 + 0.7 * intensity)
            linewidth = 2 + 4 * intensity
            ax.plot([x1, x2], [y1, y2], color=color, linewidth=linewidth, zorder=2)
    
    # Draw qubits (colored by usage)
    max_usage = max(qubit_usage.values()) if qubit_usage else 1
    for qubit_idx, usage in qubit_usage.items():
        if qubit_idx in qubit_positions:
            x, y = qubit_positions[qubit_idx]
            
            if usage == 0:
                color = 'white'
                edgecolor = 'lightgray'
            else:
                intensity = usage / max_usage
                color = plt.cm.Blues(0.3 + 0.7 * intensity)
                edgecolor = 'black'
            
            circle = plt.Circle((x, y), 0.3, color=color, ec=edgecolor, 
                               linewidth=2, zorder=3)
            ax.add_patch(circle)
            
            # Label with qubit index
            ax.text(x, y, str(qubit_idx), ha='center', va='center', 
                   fontsize=10, fontweight='bold', zorder=4)
    
    # Set axis properties
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(-0.5, 5.5)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Add legend
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=plt.cm.Blues(0.3), 
               markersize=15, label='Low usage'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=plt.cm.Blues(1.0), 
               markersize=15, label='High usage'),
        Line2D([0], [0], color=plt.cm.Reds(0.3), linewidth=2, label='Weak connection'),
        Line2D([0], [0], color=plt.cm.Reds(1.0), linewidth=4, label='Strong connection'),
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=10)
    
    # Add stats
    used_qubits = sum(1 for u in qubit_usage.values() if u > 0)
    stats_text = f"Terms: {len(terms)}\nQubits: {used_qubits}/{n_qubits}\nConnections: {len(edge_usage)}"
    ax.text(0.95, 0.05, stats_text, transform=ax.transAxes, fontsize=11,
           verticalalignment='bottom', horizontalalignment='right',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to: {output_path}")
    
    return fig


def generate_circuit_report(
    pkl_path: str,
    output_dir: str = "circuit_visualizations"
) -> Dict:
    """
    Generate a complete circuit report for a Hamiltonian.
    
    Args:
        pkl_path: Path to Hamiltonian pickle
        output_dir: Directory for outputs
        
    Returns:
        Dict with circuit metrics
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Load Hamiltonian
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    terms = data.get('terms', [])
    n_majoranas = data.get('n_majoranas', 24)
    info = data.get('info', {})
    
    print(f"Loaded: {len(terms)} terms, N={n_majoranas}")
    
    # Compute hardware metrics
    hw_metrics = estimate_hardware_cost_2d(terms, n_majoranas, SYCAMORE_5x5)
    
    # Generate visualization
    basename = Path(pkl_path).stem
    title = f"SYK Hamiltonian: {len(terms)} terms, N={n_majoranas}"
    if 'gap_ratio' in info:
        title += f", r={info['gap_ratio']:.3f}"
    
    viz_path = os.path.join(output_dir, f"{basename}_grid.png")
    visualize_sycamore_grid(terms, n_majoranas, viz_path, title)
    
    # Collect report
    report = {
        "hamiltonian_path": pkl_path,
        "n_terms": len(terms),
        "n_majoranas": n_majoranas,
        "hardware_metrics": {
            "circuit_depth": hw_metrics.get('depth', 0),
            "physical_qubits": hw_metrics.get('physical_qubits_used', 0),
            "fidelity": hw_metrics.get('fidelity', 0),
            "swap_count": hw_metrics.get('depth', 0) // 2,  # Estimate
        },
        "chaos_metrics": {
            "gap_ratio": info.get('gap_ratio', 0),
            "pr_fraction": info.get('pr_fraction', 0),
            "coverage": info.get('coverage', 0),
        },
        "visualization_path": viz_path
    }
    
    # Print report
    print("\n" + "="*60)
    print("CIRCUIT REPORT")
    print("="*60)
    print(f"Terms: {report['n_terms']}")
    print(f"Majoranas: {report['n_majoranas']}")
    print(f"\nHardware Metrics:")
    print(f"  Circuit Depth: {report['hardware_metrics']['circuit_depth']}")
    print(f"  Physical Qubits: {report['hardware_metrics']['physical_qubits']}")
    print(f"  Fidelity: {report['hardware_metrics']['fidelity']:.4f}")
    print(f"\nChaos Metrics:")
    print(f"  Gap Ratio: {report['chaos_metrics']['gap_ratio']:.4f}")
    print(f"  PR: {report['chaos_metrics']['pr_fraction']:.4f}")
    print(f"  Coverage: {report['chaos_metrics']['coverage']:.1%}")
    print(f"\nVisualization: {viz_path}")
    
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Circuit visualizer for Sycamore")
    parser.add_argument("pkl", type=str, help="Path to Hamiltonian pickle")
    parser.add_argument("--output", type=str, default="circuit_visualizations", 
                        help="Output directory")
    args = parser.parse_args()
    
    generate_circuit_report(args.pkl, args.output)
