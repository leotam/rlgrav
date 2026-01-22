#!/usr/bin/env python
"""
Scientific Checkpoint Logging Utility

Saves Hamiltonians with full provenance chain, 7-pillar metrics,
and hardware cost for Nature-grade reproducibility.
"""

import os
import json
import pickle
import datetime
from typing import Dict, List, Tuple, Optional
from pathlib import Path


def generate_latex_row(metrics: Dict, ham_data: Dict) -> str:
    """Generate a LaTeX table row for the paper."""
    n_maj = ham_data.get('n_majoranas', 24)
    n_terms = len(ham_data.get('terms', []))
    gap_ratio = metrics.get('gap_ratio', 0.0)
    pr = metrics.get('pr_fraction', 0.0)
    rigidity = metrics.get('rigidity_ratio', 1.0)
    depth = metrics.get('depth', 0)
    
    # Determine chaos status
    if gap_ratio >= 0.53:
        status = r"\cmark"  # Check mark
    elif gap_ratio >= 0.45:
        status = r"$\sim$"  # Partial
    else:
        status = r"\xmark"  # X mark
    
    return f"{n_maj} & {n_terms} & {gap_ratio:.3f} & {pr:.3f} & {rigidity:.2f} & {depth} & {status} \\\\"


def save_scientific_checkpoint(
    hamiltonian: Dict,
    metrics: Dict,
    run_metadata: Dict,
    output_dir: str = "scientific_checkpoints"
) -> str:
    """
    Save a Hamiltonian with full scientific provenance.
    
    Args:
        hamiltonian: Dict with 'terms' and 'couplings'
        metrics: Dict with 7-pillar chaos metrics
        run_metadata: Dict with run_id, episode, seed, etc.
        output_dir: Directory for checkpoints
        
    Returns:
        Path to saved checkpoint
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate unique ID
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = run_metadata.get('run_id', 'unknown')
    episode = run_metadata.get('episode', 0)
    gap_ratio = metrics.get('gap_ratio', 0.0)
    
    checkpoint_id = f"{run_id}_ep{episode}_r{gap_ratio:.3f}_{timestamp}"
    
    # Build checkpoint
    checkpoint = {
        "checkpoint_id": checkpoint_id,
        "timestamp": timestamp,
        
        # Hamiltonian data
        "hamiltonian": {
            "terms": list(hamiltonian.get('terms', [])),
            "couplings": list(hamiltonian.get('couplings', [])),
            "n_majoranas": hamiltonian.get('n_majoranas', 24),
            "n_terms": len(hamiltonian.get('terms', []))
        },
        
        # 7-Pillar Chaos Metrics
        "metrics": {
            "gap_ratio": metrics.get('gap_ratio', 0.0),
            "gap_ratio_std": metrics.get('gap_ratio_std', 0.0),
            "pr_fraction": metrics.get('pr_fraction', 0.0),
            "rigidity_ratio": metrics.get('rigidity_ratio', 1.0),
            "sff_slope": metrics.get('sff_slope', 0.0),
            "sff_r2": metrics.get('sff_r2', 0.0),
            "level_repulsion": metrics.get('level_repulsion', False),
            "coverage": metrics.get('coverage', 0.0)
        },
        
        # Hardware Cost
        "hardware_cost": {
            "circuit_depth": metrics.get('depth', 0),
            "swap_count": metrics.get('swap_count', 0),
            "physical_qubits": metrics.get('physical_qubits_used', 0),
            "fidelity": metrics.get('fidelity', 0.0),
            "effective_fidelity": metrics.get('effective_fidelity', 0.0)
        },
        
        # Provenance Chain
        "provenance": {
            "run_id": run_metadata.get('run_id', 'unknown'),
            "episode": run_metadata.get('episode', 0),
            "step": run_metadata.get('step', 0),
            "worker_id": run_metadata.get('worker_id', 0),
            "seed": run_metadata.get('seed', None),
            "lr_schedule": run_metadata.get('lr_schedule', 'unknown'),
            "min_terms": run_metadata.get('min_terms', 12),
            "state_entropy_active": run_metadata.get('state_entropy_active', False),
            "unique_topologies_seen": run_metadata.get('unique_topologies_seen', 0)
        },
        
        # Pre-formatted LaTeX
        "latex_table_row": generate_latex_row(metrics, hamiltonian)
    }
    
    # Save as JSON (human-readable)
    json_path = os.path.join(output_dir, f"{checkpoint_id}.json")
    with open(json_path, 'w') as f:
        json.dump(checkpoint, f, indent=2, default=str)
    
    # Save as pickle (for programmatic access)
    pkl_path = os.path.join(output_dir, f"{checkpoint_id}.pkl")
    with open(pkl_path, 'wb') as f:
        pickle.dump(checkpoint, f)
    
    print(f"📊 Scientific checkpoint saved: {checkpoint_id}")
    return json_path


def load_scientific_checkpoint(path: str) -> Dict:
    """Load a scientific checkpoint."""
    if path.endswith('.json'):
        with open(path, 'r') as f:
            return json.load(f)
    else:
        with open(path, 'rb') as f:
            return pickle.load(f)


def generate_latex_table(checkpoint_dir: str) -> str:
    """Generate a complete LaTeX table from all checkpoints."""
    rows = []
    
    for f in sorted(Path(checkpoint_dir).glob("*.json")):
        try:
            with open(f, 'r') as fp:
                cp = json.load(fp)
            rows.append(cp.get('latex_table_row', ''))
        except:
            continue
    
    header = r"""
\begin{table}[h]
\centering
\caption{Sparse SYK Hamiltonians discovered by RL agent}
\begin{tabular}{ccccccc}
\toprule
$N$ & $M$ & $\langle r \rangle$ & PR & $\Delta_3/\Delta_3^P$ & Depth & Chaotic \\
\midrule
"""
    
    footer = r"""
\bottomrule
\end{tabular}
\label{tab:hamiltonians}
\end{table}
"""
    
    return header + "\n".join(rows) + footer


# === CLI ===
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Scientific checkpoint utility")
    parser.add_argument("--generate-table", type=str, 
                        help="Generate LaTeX table from checkpoint directory")
    parser.add_argument("--list", type=str,
                        help="List checkpoints in directory")
    args = parser.parse_args()
    
    if args.generate_table:
        print(generate_latex_table(args.generate_table))
    
    if args.list:
        for f in sorted(Path(args.list).glob("*.json")):
            cp = load_scientific_checkpoint(str(f))
            metrics = cp.get('metrics', {})
            print(f"{f.stem}: r={metrics.get('gap_ratio',0):.3f}, "
                  f"PR={metrics.get('pr_fraction',0):.3f}, "
                  f"terms={cp.get('hamiltonian',{}).get('n_terms',0)}")
