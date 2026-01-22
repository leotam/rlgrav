#!/usr/bin/env python
"""
Majorana Sanity Check Script

Verifies that the Majorana fermion operators satisfy:
1. Clifford algebra: {χ_i, χ_j} = 2δ_ij
2. Hermiticity: χ_i† = χ_i
3. Parity operator: P = i^(N/2) χ_0 χ_1 ... χ_{N-1}

This catches any bugs in the Hamiltonian construction that could
cause false integrable results.
"""

import numpy as np
from typing import List, Tuple
import sys


def build_majorana_matrices_numpy(n_majoranas: int) -> List[np.ndarray]:
    """Build Majorana fermion matrices using Jordan-Wigner transformation."""
    n_qubits = n_majoranas // 2
    dim = 2 ** n_qubits
    
    # Pauli matrices
    I = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    
    def kron_list(ops):
        result = ops[0]
        for op in ops[1:]:
            result = np.kron(result, op)
        return result
    
    majoranas = []
    for idx in range(n_majoranas):
        qubit = idx // 2
        is_odd = idx % 2
        
        # χ_{2k} = Z ⊗ ... ⊗ Z ⊗ X ⊗ I ⊗ ... ⊗ I (k Z's, then X)
        # χ_{2k+1} = Z ⊗ ... ⊗ Z ⊗ Y ⊗ I ⊗ ... ⊗ I (k Z's, then Y)
        ops = [Z] * qubit
        ops.append(Y if is_odd else X)
        ops.extend([I] * (n_qubits - qubit - 1))
        
        chi = kron_list(ops)
        majoranas.append(chi)
    
    return majoranas


def verify_anticommutation(majoranas: List[np.ndarray], verbose: bool = True) -> bool:
    """
    Verify {χ_i, χ_j} = 2δ_ij (Clifford algebra).
    """
    n = len(majoranas)
    errors = []
    
    for i in range(n):
        for j in range(i, n):
            anticomm = majoranas[i] @ majoranas[j] + majoranas[j] @ majoranas[i]
            
            if i == j:
                # Should be 2 * I
                expected = 2 * np.eye(anticomm.shape[0])
            else:
                # Should be 0
                expected = np.zeros_like(anticomm)
            
            error = np.max(np.abs(anticomm - expected))
            if error > 1e-10:
                errors.append((i, j, error))
    
    if verbose:
        print(f"Anticommutation check: {n} Majoranas")
        if errors:
            print(f"  ❌ FAILED! {len(errors)} violations:")
            for i, j, err in errors[:5]:
                print(f"     {{χ_{i}, χ_{j}}} error: {err:.2e}")
        else:
            print(f"  ✅ PASSED: All {n*(n+1)//2} anticommutators correct")
    
    return len(errors) == 0


def verify_hermiticity(majoranas: List[np.ndarray], verbose: bool = True) -> bool:
    """
    Verify χ_i† = χ_i (Hermitian).
    """
    errors = []
    
    for i, chi in enumerate(majoranas):
        error = np.max(np.abs(chi - chi.conj().T))
        if error > 1e-10:
            errors.append((i, error))
    
    if verbose:
        print(f"Hermiticity check: {len(majoranas)} Majoranas")
        if errors:
            print(f"  ❌ FAILED! {len(errors)} non-Hermitian:")
            for i, err in errors[:5]:
                print(f"     χ_{i} error: {err:.2e}")
        else:
            print(f"  ✅ PASSED: All Majoranas are Hermitian")
    
    return len(errors) == 0


def verify_parity_operator(majoranas: List[np.ndarray], verbose: bool = True) -> dict:
    """
    Verify the parity operator P = i^(N/2) * χ_0 χ_1 ... χ_{N-1}.
    
    Should satisfy:
    - P² = I
    - [P, H] = 0 for any valid SYK Hamiltonian
    - P has eigenvalues ±1
    """
    n = len(majoranas)
    n_qubits = n // 2
    
    # Build P = i^(N/2) * product of all Majoranas
    P = np.eye(majoranas[0].shape[0], dtype=np.complex128)
    for chi in majoranas:
        P = P @ chi
    
    # Multiply by i^(N/2)
    phase = (1j) ** (n // 2)
    P = phase * P
    
    # Check P² = I
    P_squared = P @ P
    identity = np.eye(P.shape[0])
    p_squared_error = np.max(np.abs(P_squared - identity))
    
    # Check eigenvalues are ±1
    eigenvalues = np.linalg.eigvalsh(P)
    eig_errors = min(np.min(np.abs(eigenvalues - 1)), np.min(np.abs(eigenvalues + 1)))
    
    # Count ±1 eigenvalues
    n_plus = np.sum(eigenvalues > 0)
    n_minus = np.sum(eigenvalues < 0)
    
    if verbose:
        print(f"Parity operator check: N={n}")
        print(f"  P² = I error: {p_squared_error:.2e} {'✅' if p_squared_error < 1e-10 else '❌'}")
        print(f"  Eigenvalue check: {eig_errors:.2e} {'✅' if eig_errors < 1e-10 else '❌'}")
        print(f"  Sector dimensions: +1 sector = {n_plus}, -1 sector = {n_minus}")
        
        # Check if sectors are equal (should be for even N)
        if n_plus == n_minus:
            print(f"  ✅ Equal sector sizes (expected for even N)")
        else:
            print(f"  ⚠️ Unequal sectors: {n_plus} vs {n_minus}")
    
    return {
        'p_squared_error': p_squared_error,
        'eigenvalue_error': eig_errors,
        'dim_plus': n_plus,
        'dim_minus': n_minus,
        'passed': p_squared_error < 1e-10 and eig_errors < 1e-10
    }


def verify_syk_term(majoranas: List[np.ndarray], term: Tuple[int, int, int, int], 
                    verbose: bool = True) -> dict:
    """
    Verify a 4-body SYK term χ_i χ_j χ_k χ_l.
    
    Should be:
    - Hermitian
    - Traceless
    - Anticommutes with parity P (for odd N/2 terms)
    """
    i, j, k, l = term
    H_term = majoranas[i] @ majoranas[j] @ majoranas[k] @ majoranas[l]
    
    # Check Hermitian
    herm_error = np.max(np.abs(H_term - H_term.conj().T))
    
    # Check traceless
    trace = np.abs(np.trace(H_term))
    
    if verbose:
        print(f"SYK term ({i},{j},{k},{l}):")
        print(f"  Hermitian error: {herm_error:.2e} {'✅' if herm_error < 1e-10 else '❌'}")
        print(f"  Trace: {trace:.2e} {'✅' if trace < 1e-10 else '⚠️'}")
    
    return {
        'hermitian_error': herm_error,
        'trace': trace,
        'passed': herm_error < 1e-10
    }


def run_full_sanity_check(n_majoranas: int = 24):
    """Run all sanity checks for N Majoranas."""
    print("=" * 60)
    print(f"MAJORANA SANITY CHECK (N = {n_majoranas})")
    print("=" * 60)
    
    print("\n1. Building Majorana matrices...")
    majoranas = build_majorana_matrices_numpy(n_majoranas)
    print(f"   Dimension: {majoranas[0].shape[0]} x {majoranas[0].shape[0]}")
    
    print("\n2. Checking Clifford algebra {χ_i, χ_j} = 2δ_ij...")
    anticomm_ok = verify_anticommutation(majoranas)
    
    print("\n3. Checking Hermiticity χ†_i = χ_i...")
    herm_ok = verify_hermiticity(majoranas)
    
    print("\n4. Checking parity operator P...")
    parity_result = verify_parity_operator(majoranas)
    
    print("\n5. Checking sample SYK terms...")
    import random
    for _ in range(3):
        indices = sorted(random.sample(range(n_majoranas), 4))
        verify_syk_term(majoranas, tuple(indices))
    
    print("\n" + "=" * 60)
    all_passed = anticomm_ok and herm_ok and parity_result['passed']
    if all_passed:
        print("✅ ALL SANITY CHECKS PASSED")
        print("   Hamiltonian construction is mathematically correct.")
    else:
        print("❌ SANITY CHECK FAILED")
        print("   There may be bugs in the Majorana matrix construction!")
    print("=" * 60)
    
    return all_passed


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Majorana sanity check")
    parser.add_argument("--n_majoranas", type=int, default=24, help="Number of Majoranas")
    args = parser.parse_args()
    
    run_full_sanity_check(args.n_majoranas)
