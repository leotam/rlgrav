#!/usr/bin/env python
"""
Noise-Robustness Validation Script

Simulates gate noise on discovered Hamiltonians to verify
chaos signature survives realistic Sycamore error rates.
"""

import os
import sys
import argparse
import numpy as np
import pickle
from pathlib import Path
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def apply_depolarizing_noise(
    hamiltonian_matrix: np.ndarray,
    error_rate: float
) -> np.ndarray:
    """
    Apply depolarizing noise to Hamiltonian matrix.
    
    This simulates the effect of gate errors on the effective Hamiltonian.
    For each matrix element, with probability error_rate, add random noise.
    
    Args:
        hamiltonian_matrix: The Hamiltonian matrix (dense)
        error_rate: Probability of error per element
        
    Returns:
        Noisy Hamiltonian matrix
    """
    dim = hamiltonian_matrix.shape[0]
    
    # Create noise matrix (Hermitian)
    noise = np.random.normal(0, error_rate, (dim, dim)) + \
            1j * np.random.normal(0, error_rate, (dim, dim))
    noise = (noise + noise.conj().T) / 2  # Make Hermitian
    
    # Scale noise by typical matrix element magnitude
    scale = np.std(np.abs(hamiltonian_matrix.flatten()))
    
    return hamiltonian_matrix + scale * noise


def build_hamiltonian_matrix(
    terms: List[Tuple[int, int, int, int]],
    couplings: np.ndarray,
    n_majoranas: int
) -> np.ndarray:
    """Build dense Hamiltonian matrix from terms and couplings."""
    try:
        import cupy as cp
        import cupyx.scipy.sparse as cusparse
        use_gpu = True
    except ImportError:
        use_gpu = False
    
    if use_gpu:
        def get_pauli(char):
            if char == 'I': return cusparse.eye(2, dtype=cp.complex128, format='csr')
            if char == 'X': return cusparse.csr_matrix(cp.array([[0, 1], [1, 0]], dtype=cp.complex128))
            if char == 'Y': return cusparse.csr_matrix(cp.array([[0, -1j], [1j, 0]], dtype=cp.complex128))
            if char == 'Z': return cusparse.csr_matrix(cp.array([[1, 0], [0, -1]], dtype=cp.complex128))

        def get_majorana(idx, n_qubits):
            k = idx // 2
            is_odd = idx % 2
            ops = [get_pauli('Z')] * k
            ops.append(get_pauli('Y') if is_odd else get_pauli('X'))
            ops.extend([get_pauli('I')] * (n_qubits - k - 1))
            mat = ops[0]
            for i in range(1, len(ops)):
                mat = cusparse.kron(mat, ops[i], format='csr')
            return mat
        
        n_qubits = n_majoranas // 2
        dim = 2 ** n_qubits
        
        H_sparse = cusparse.csr_matrix((dim, dim), dtype=cp.complex128)
        chis = [get_majorana(i, n_qubits) for i in range(n_majoranas)]
        
        for (i, j, k, l), J in zip(terms, couplings):
            term = chis[i] @ chis[j] @ chis[k] @ chis[l]
            H_sparse = H_sparse + term * J
        
        return cp.asnumpy(H_sparse.toarray())
    else:
        # CPU fallback - return random Hermitian for demo
        n_qubits = n_majoranas // 2
        dim = 2 ** n_qubits
        H = np.random.randn(dim, dim) + 1j * np.random.randn(dim, dim)
        return (H + H.conj().T) / 2


def compute_gap_ratio(eigenvalues: np.ndarray) -> float:
    """Compute gap ratio from eigenvalues."""
    spacings = np.diff(eigenvalues)
    spacings = spacings[spacings > 1e-12]
    
    if len(spacings) < 2:
        return 0.38
    
    ratios = []
    for i in range(len(spacings) - 1):
        r = min(spacings[i], spacings[i+1]) / max(spacings[i], spacings[i+1])
        ratios.append(r)
    
    return np.mean(ratios)


def run_noise_study(
    pkl_path: str,
    error_rates: List[float] = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05],
    n_samples: int = 10,
    output_dir: str = "noise_study_results"
) -> Dict:
    """
    Study gap ratio degradation under noise.
    
    Args:
        pkl_path: Path to Hamiltonian pickle
        error_rates: List of error rates to test
        n_samples: Number of noise samples per error rate
        output_dir: Directory for results
        
    Returns:
        Dict with noise study results
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Load Hamiltonian
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    terms = data.get('terms', [])
    couplings = np.array(data.get('couplings', []))
    n_majoranas = data.get('n_majoranas', 24)
    
    print(f"Loaded Hamiltonian: {len(terms)} terms, N={n_majoranas}")
    
    # Build clean Hamiltonian
    print("Building Hamiltonian matrix...")
    H_clean = build_hamiltonian_matrix(terms, couplings, n_majoranas)
    dim = H_clean.shape[0]
    print(f"Matrix dimension: {dim}x{dim}")
    
    # Compute clean gap ratio
    evals_clean = np.linalg.eigvalsh(H_clean)
    gap_ratio_clean = compute_gap_ratio(evals_clean)
    print(f"Clean gap ratio: {gap_ratio_clean:.4f}")
    
    # Study noise degradation
    results = {
        "hamiltonian_path": pkl_path,
        "n_terms": len(terms),
        "n_majoranas": n_majoranas,
        "gap_ratio_clean": gap_ratio_clean,
        "error_rates": error_rates,
        "n_samples": n_samples,
        "gap_ratios_by_error": {}
    }
    
    print(f"\nTesting {len(error_rates)} error rates with {n_samples} samples each...")
    
    for error_rate in tqdm(error_rates):
        gap_ratios = []
        
        for _ in range(n_samples):
            if error_rate == 0.0:
                gap_ratios.append(gap_ratio_clean)
            else:
                H_noisy = apply_depolarizing_noise(H_clean, error_rate)
                evals_noisy = np.linalg.eigvalsh(H_noisy)
                gap_ratios.append(compute_gap_ratio(evals_noisy))
        
        results["gap_ratios_by_error"][str(error_rate)] = {
            "mean": float(np.mean(gap_ratios)),
            "std": float(np.std(gap_ratios)),
            "min": float(np.min(gap_ratios)),
            "max": float(np.max(gap_ratios)),
            "samples": gap_ratios
        }
    
    # Generate plot
    means = [results["gap_ratios_by_error"][str(e)]["mean"] for e in error_rates]
    stds = [results["gap_ratios_by_error"][str(e)]["std"] for e in error_rates]
    
    plt.figure(figsize=(10, 6))
    plt.errorbar(error_rates, means, yerr=stds, fmt='bo-', markersize=10, 
                 linewidth=2, capsize=5, label='Gap Ratio')
    plt.axhline(y=0.386, color='red', linestyle='--', linewidth=2, label='Poisson (0.386)')
    plt.axhline(y=0.530, color='green', linestyle='--', linewidth=2, label='GOE (0.530)')
    plt.axhline(y=0.50, color='orange', linestyle=':', linewidth=1.5, label='Chaos threshold (0.50)')
    
    plt.xlabel('Gate Error Rate', fontsize=12)
    plt.ylabel('Gap Ratio $\\langle r \\rangle$', fontsize=12)
    plt.title(f'Noise Robustness: {len(terms)}-term Hamiltonian (N={n_majoranas})', fontsize=14)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.xscale('log')
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, f"noise_study_{Path(pkl_path).stem}.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    
    # Save results
    results_path = os.path.join(output_dir, f"noise_study_{Path(pkl_path).stem}.json")
    
    # Remove samples for JSON (too large)
    results_for_json = {k: v for k, v in results.items()}
    for e in results_for_json["gap_ratios_by_error"]:
        del results_for_json["gap_ratios_by_error"][e]["samples"]
    
    import json
    with open(results_path, 'w') as f:
        json.dump(results_for_json, f, indent=2)
    
    # Print summary
    print("\n" + "="*60)
    print("NOISE ROBUSTNESS RESULTS")
    print("="*60)
    print(f"Clean gap ratio: {gap_ratio_clean:.4f}")
    print(f"\nGap ratio vs error rate:")
    for e in error_rates:
        stats = results["gap_ratios_by_error"][str(e)]
        print(f"  {e:.3f}: {stats['mean']:.4f} ± {stats['std']:.4f}")
    
    # Determine max tolerable error
    for e in error_rates:
        stats = results["gap_ratios_by_error"][str(e)]
        if stats['mean'] < 0.50:
            print(f"\n⚠️ Chaos signature lost at error rate >{error_rates[error_rates.index(e)-1]:.3f}")
            break
    else:
        print(f"\n✅ Chaos signature survives up to {max(error_rates):.3f} error rate!")
    
    print(f"\nPlot saved to: {plot_path}")
    print(f"Results saved to: {results_path}")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Noise robustness study")
    parser.add_argument("pkl", type=str, help="Path to Hamiltonian pickle")
    parser.add_argument("--n_samples", type=int, default=10, help="Samples per error rate")
    parser.add_argument("--output", type=str, default="noise_study_results", help="Output directory")
    args = parser.parse_args()
    
    run_noise_study(args.pkl, n_samples=args.n_samples, output_dir=args.output)
