#!/usr/bin/env python
"""
Comprehensive Chaos Verification Suite for Sparse SYK

Implements the 6-pillar verification for extraordinary claims:
1. Full Eigenspectrum Diagonalization
2. Spectrum Unfolding + Level Spacing Distribution (LSD)
3. Spectral Form Factor (SFF) with Slope-Dip-Ramp-Plateau
4. Band-Specific Gap Ratio (low-energy gravity sector)
5. Participation Ratio (eigenstate delocalization)
6. Majorana Coverage Check (no "cold" Majoranas)

Reference: Jafferis et al. found 5-term solution for N=14.
A 4-term N=24 solution is an extraordinary claim requiring proof.
"""

import os
import sys
import pickle
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from scipy.interpolate import UnivariateSpline
from scipy.stats import gaussian_kde

# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent))

# Publication-ready settings
plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'figure.dpi': 150,
    'savefig.dpi': 300
})


def build_syk_hamiltonian(n_majoranas: int, 
                          terms: List[Tuple[int, int, int, int]], 
                          couplings: np.ndarray,
                          use_gpu: bool = True) -> np.ndarray:
    """
    Build the full SYK Hamiltonian matrix using exact Clifford algebra.
    
    H = Σ_ijkl J_ijkl * γ_i γ_j γ_k γ_l
    
    For N Majoranas, the Hilbert space is 2^(N/2) dimensional.
    
    Uses GPU (cupy) when available for numerical consistency with final_audit.py.
    """
    # Try GPU first for consistency with final_audit
    try:
        if use_gpu:
            import cupy as cp
            import cupyx.scipy.sparse as cusparse
            return _build_syk_hamiltonian_gpu(n_majoranas, terms, couplings)
    except ImportError:
        pass
    except Exception as e:
        print(f"GPU Hamiltonian build failed: {e}, falling back to CPU")
    
    # CPU fallback
    return _build_syk_hamiltonian_cpu(n_majoranas, terms, couplings)


def _build_syk_hamiltonian_gpu(n_majoranas: int,
                               terms: List[Tuple[int, int, int, int]],
                               couplings: np.ndarray) -> np.ndarray:
    """GPU implementation matching final_audit.py exactly."""
    import cupy as cp
    import cupyx.scipy.sparse as cusparse
    
    n_qubits = n_majoranas // 2
    dim = 2 ** n_qubits
    
    def get_pauli(char):
        if char == 'I': return cusparse.eye(2, dtype=cp.complex128, format='csr')
        if char == 'X': return cusparse.csr_matrix(cp.array([[0, 1], [1, 0]], dtype=cp.complex128))
        if char == 'Y': return cusparse.csr_matrix(cp.array([[0, -1j], [1j, 0]], dtype=cp.complex128))
        if char == 'Z': return cusparse.csr_matrix(cp.array([[1, 0], [0, -1]], dtype=cp.complex128))

    def get_majorana(idx, nq):
        k = idx // 2
        is_odd = idx % 2
        ops = [get_pauli('Z')] * k
        ops.append(get_pauli('Y') if is_odd else get_pauli('X'))
        ops.extend([get_pauli('I')] * (nq - k - 1))
        mat = ops[0]
        for i in range(1, len(ops)):
            mat = cusparse.kron(mat, ops[i], format='csr')
        return mat
    
    H_sparse = cusparse.csr_matrix((dim, dim), dtype=cp.complex128)
    chis = [get_majorana(i, n_qubits) for i in range(n_majoranas)]
    
    for (i, j, k, l), J in zip(terms, couplings):
        term = chis[i] @ chis[j] @ chis[k] @ chis[l]
        H_sparse = H_sparse + term * J
    
    H_dense = H_sparse.toarray()
    return cp.asnumpy(H_dense)


def _build_syk_hamiltonian_cpu(n_majoranas: int, 
                               terms: List[Tuple[int, int, int, int]], 
                               couplings: np.ndarray) -> np.ndarray:
    """CPU fallback implementation."""
    n_qubits = n_majoranas // 2
    dim = 2 ** n_qubits
    
    # Pauli matrices
    I = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    
    def kron_n(ops):
        result = ops[0]
        for op in ops[1:]:
            result = np.kron(result, op)
        return result
    
    def majorana(idx):
        qubit = idx // 2
        is_y = idx % 2
        ops = []
        for q in range(n_qubits):
            if q < qubit:
                ops.append(Z)
            elif q == qubit:
                ops.append(Y if is_y else X)
            else:
                ops.append(I)
        return kron_n(ops)
    
    # Build Hamiltonian
    H = np.zeros((dim, dim), dtype=np.complex128)
    
    for idx, term in enumerate(terms):
        i, j, k, l = term
        op = majorana(i) @ majorana(j) @ majorana(k) @ majorana(l)
        H += couplings[idx] * op
    
    # Hermitianize
    H = (H + H.conj().T) / 2
    
    return H



def compute_full_spectrum(H: np.ndarray) -> np.ndarray:
    """Full diagonalization - ground truth."""
    eigenvalues = np.linalg.eigvalsh(H)
    return np.sort(eigenvalues)


def unfold_spectrum(eigenvalues: np.ndarray, 
                    smooth_factor: int = 50) -> np.ndarray:
    """
    Unfold the spectrum to normalize local density of states.
    
    The goal: transform eigenvalues so mean spacing = 1.
    Uses a smooth cumulative density function (staircase function).
    
    Args:
        eigenvalues: Sorted eigenvalues
        smooth_factor: Higher = more detail preserved (50 recommended for dim=4096)
    """
    n = len(eigenvalues)
    
    # Staircase function: N(E) = number of states below E
    staircase = np.arange(1, n + 1)
    
    # Fit smooth curve - s controls smoothness, k=5 for quintic spline
    try:
        spline = UnivariateSpline(eigenvalues, staircase, s=n/smooth_factor, k=5)
        unfolded = spline(eigenvalues)
    except:
        # Fallback: polynomial fit
        coeffs = np.polyfit(eigenvalues, staircase, deg=min(15, n//100))
        poly = np.poly1d(coeffs)
        unfolded = poly(eigenvalues)
    
    return unfolded


def compute_level_spacings(unfolded: np.ndarray) -> np.ndarray:
    """Compute normalized level spacings."""
    spacings = np.diff(unfolded)
    # Normalize by mean
    spacings = spacings / np.mean(spacings)
    return spacings


def wigner_surmise(s: np.ndarray) -> np.ndarray:
    """Wigner-Dyson distribution for GOE (β=1)."""
    return (np.pi / 2) * s * np.exp(-np.pi * s**2 / 4)


def poisson_distribution(s: np.ndarray) -> np.ndarray:
    """Poisson distribution for integrable systems."""
    return np.exp(-s)


def compute_gap_ratio(eigenvalues: np.ndarray) -> float:
    """
    Compute the average gap ratio <r>.
    
    r_n = min(s_n, s_{n+1}) / max(s_n, s_{n+1})
    
    GOE: <r> ≈ 0.5307
    Poisson: <r> ≈ 0.386
    """
    spacings = np.diff(eigenvalues)
    
    # Avoid division by zero
    spacings = spacings[spacings > 1e-12]
    
    ratios = []
    for i in range(len(spacings) - 1):
        r = min(spacings[i], spacings[i+1]) / max(spacings[i], spacings[i+1])
        ratios.append(r)
    
    return np.mean(ratios)


def compute_parity_sector_gap_ratio(H: np.ndarray) -> Dict[str, float]:
    """
    Compute gap ratio within each fermion parity sector.
    
    This is the CORRECT metric for comparing to GOE per Jafferis et al.
    Global gap ratio can be artificially inflated by parity mixing.
    
    For N Majoranas with Hilbert space dim = 2^(N/2):
    - Even sector: states with even number of fermions
    - Odd sector: states with odd number of fermions
    
    Returns:
        Dict with r_even, r_odd, r_global, and r_parity (min of sectors)
    """
    dim = H.shape[0]
    n_qubits = int(np.log2(dim))
    
    # Build parity sector indices
    # Parity = (-1)^F where F = number of 1s in binary representation
    even_indices = []
    odd_indices = []
    
    for i in range(dim):
        num_ones = bin(i).count('1')
        if num_ones % 2 == 0:
            even_indices.append(i)
        else:
            odd_indices.append(i)
    
    even_indices = np.array(even_indices)
    odd_indices = np.array(odd_indices)
    
    # Project Hamiltonian to each sector
    H_even = H[np.ix_(even_indices, even_indices)]
    H_odd = H[np.ix_(odd_indices, odd_indices)]
    
    # Diagonalize each sector
    evals_even = np.linalg.eigvalsh(H_even)
    evals_odd = np.linalg.eigvalsh(H_odd)
    evals_full = np.linalg.eigvalsh(H)
    
    # Compute gap ratios
    r_even = compute_gap_ratio(evals_even)
    r_odd = compute_gap_ratio(evals_odd)
    r_global = compute_gap_ratio(evals_full)
    
    # The TRUE chaos metric: minimum of both sectors
    r_parity = min(r_even, r_odd)
    
    return {
        'r_even': r_even,
        'r_odd': r_odd,
        'r_global': r_global,
        'r_parity': r_parity,  # PRIMARY METRIC
        'dim_even': len(even_indices),
        'dim_odd': len(odd_indices),
        'is_chaotic': r_parity >= 0.50,
        'is_marginal': 0.45 <= r_parity < 0.50
    }


def compute_band_gap_ratios(eigenvalues: np.ndarray, 
                            n_bands: int = 5) -> Dict[str, float]:
    """
    Compute gap ratio by energy band.
    
    Low-energy band is critical for JT Gravity dual.
    """
    n = len(eigenvalues)
    band_size = n // n_bands
    
    results = {}
    for i in range(n_bands):
        start = i * band_size
        end = start + band_size if i < n_bands - 1 else n
        band = eigenvalues[start:end]
        gr = compute_gap_ratio(band)
        
        if i == 0:
            results['low_energy'] = gr
        elif i == n_bands - 1:
            results['high_energy'] = gr
        else:
            results[f'band_{i}'] = gr
    
    results['global'] = compute_gap_ratio(eigenvalues)
    
    return results


def compute_sff(eigenvalues: np.ndarray, 
                t_max: float = 50.0, 
                n_points: int = 500) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the Spectral Form Factor (SFF).
    
    SFF(t) = |Σ_n exp(-i E_n t)|^2
    
    Expected structure for chaotic systems:
    - Slope: initial decay
    - Dip: minimum
    - Ramp: linear growth (signature of chaos)
    - Plateau: saturation at dim(H)
    """
    times = np.linspace(0.1, t_max, n_points)
    sff = np.zeros(n_points)
    
    # Normalize eigenvalues
    E = eigenvalues - np.mean(eigenvalues)
    E = E / np.std(E)
    
    for i, t in enumerate(times):
        phases = np.exp(-1j * E * t)
        sff[i] = np.abs(np.sum(phases))**2
    
    return times, sff


def detect_ramp_rigidity(times: np.ndarray, sff: np.ndarray, dim: int) -> Dict[str, float]:
    """
    Validate SFF ramp against RMT prediction.
    
    In log-log space, the ramp should have slope ≈ 1.0 for genuine chaos.
    Returns slope and R² for quality of fit.
    """
    sff_norm = sff / dim**2
    
    # Find dip (minimum in first third of data)
    dip_idx = np.argmin(sff_norm[:len(sff)//3])
    
    # Extract ramp region (dip to ~1/3 of total time)
    ramp_end = dip_idx + len(sff)//3
    t_ramp = times[dip_idx:ramp_end]
    sff_ramp = sff_norm[dip_idx:ramp_end]
    
    # Filter valid points
    valid = sff_ramp > 1e-10
    if np.sum(valid) < 10:
        return {'slope': 0.0, 'r_squared': 0.0, 'valid': False}
    
    # Linear fit in log-log (slope should be ~1 for RMT chaos)
    log_t = np.log(t_ramp[valid])
    log_sff = np.log(sff_ramp[valid])
    
    slope, intercept = np.polyfit(log_t, log_sff, 1)
    r_squared = np.corrcoef(log_t, log_sff)[0, 1]**2
    
    return {
        'slope': float(slope),
        'r_squared': float(r_squared),
        'valid': True,
        'is_rmt': 0.8 < slope < 1.2 and r_squared > 0.8
    }


def compute_spectral_rigidity(unfolded: np.ndarray, L_max: int = 20) -> Dict[str, float]:
    """
    Compute spectral rigidity Δ₃(L) (Dyson-Mehta statistic).
    
    This measures deviations from RMT prediction:
    - RMT (chaos): Δ₃(L) ~ ln(L)/π² for large L
    - Poisson (integrable): Δ₃(L) ~ L/15
    
    Returns whether the system follows RMT scaling.
    """
    n = len(unfolded)
    L_values = np.arange(2, min(L_max + 1, n // 10))
    delta3 = []
    
    for L in L_values:
        # Number fluctuation variance over windows of length L
        n_windows = n - L
        if n_windows < 10:
            continue
            
        fluctuations = []
        for i in range(0, n_windows, max(1, n_windows // 100)):
            # Count levels in window [ξ, ξ+L]
            xi_start = unfolded[i]
            n_in_window = np.sum((unfolded >= xi_start) & (unfolded < xi_start + L))
            fluctuations.append((n_in_window - L)**2)
        
        if len(fluctuations) > 0:
            delta3.append(np.mean(fluctuations))
        else:
            delta3.append(0)
    
    delta3 = np.array(delta3)
    L_values = L_values[:len(delta3)]
    
    if len(L_values) < 5:
        return {'follows_rmt': False, 'ratio_to_poisson': 0.0}
    
    # Compare to RMT and Poisson predictions
    rmt_pred = np.log(L_values) / (np.pi**2)  # RMT: Δ₃ ~ ln(L)/π²
    poisson_pred = L_values / 15.0  # Poisson: Δ₃ ~ L/15
    
    # Compute ratio to Poisson (should be << 1 for RMT)
    ratio = np.mean(delta3 / (poisson_pred + 1e-10))
    
    return {
        'L_values': L_values.tolist(),
        'delta3': delta3.tolist(),
        'ratio_to_poisson': float(ratio),
        'follows_rmt': ratio < 0.3  # Much smaller than Poisson = RMT-like
    }


def compute_participation_ratio(H: np.ndarray) -> Dict[str, float]:
    """
    Compute Participation Ratio (PR) for eigenstates.
    
    PR = 1 / Σ_i |ψ_i|^4
    
    For maximally delocalized state: PR = dim
    For localized state: PR ≈ 1
    
    Chaotic states should have PR ~ O(dim).
    """
    eigenvalues, eigenvectors = np.linalg.eigh(H)
    dim = len(eigenvalues)
    
    prs = []
    for i in range(dim):
        psi = eigenvectors[:, i]
        ipr = np.sum(np.abs(psi)**4)  # Inverse PR
        pr = 1.0 / ipr if ipr > 1e-12 else dim
        prs.append(pr)
    
    return {
        'mean_pr': np.mean(prs),
        'median_pr': np.median(prs),
        'min_pr': np.min(prs),
        'max_pr': np.max(prs),
        'pr_fraction': np.mean(prs) / dim,  # Should be O(1) for chaos
        'dim': dim
    }


def check_parity_sector_chaos(eigenvalues: np.ndarray) -> Dict[str, float]:
    """
    Detect if chaos is hidden by parity-sector mixing.
    
    SYK Hamiltonians are block-diagonal in fermion parity.
    If sectors individually show chaos but global appears Poisson,
    it's an artifact of mixing two independent chaotic spectra.
    """
    dim = len(eigenvalues)
    mid = dim // 2
    
    # Separate by parity (eigenvalues are sorted, so this splits naturally)
    even_evals = eigenvalues[:mid]
    odd_evals = eigenvalues[mid:]
    
    gap_ratio_even = compute_gap_ratio(even_evals)
    gap_ratio_odd = compute_gap_ratio(odd_evals)
    gap_ratio_global = compute_gap_ratio(eigenvalues)
    
    # Parity mixing artifact: sectors individually chaotic, global Poisson
    mixing_artifact = (
        gap_ratio_even > 0.50 and 
        gap_ratio_odd > 0.50 and 
        gap_ratio_global < 0.42
    )
    
    return {
        'even_sector': float(gap_ratio_even),
        'odd_sector': float(gap_ratio_odd),
        'global': float(gap_ratio_global),
        'mixing_artifact_detected': mixing_artifact
    }


def check_majorana_coverage(n_majoranas: int, 
                            terms: List[Tuple[int, int, int, int]]) -> Dict:
    """
    Check if all Majoranas participate in the Hamiltonian.
    
    Red flag: "cold" Majoranas that never appear = effectively smaller N.
    """
    used = set()
    for term in terms:
        used.update(term)
    
    all_majoranas = set(range(n_majoranas))
    unused = all_majoranas - used
    
    # Degree: how many terms involve each Majorana
    degree = {m: 0 for m in range(n_majoranas)}
    for term in terms:
        for m in term:
            degree[m] += 1
    
    avg_degree = 4 * len(terms) / n_majoranas
    
    return {
        'n_majoranas': n_majoranas,
        'n_terms': len(terms),
        'used_majoranas': len(used),
        'unused_majoranas': list(unused),
        'coverage': len(used) / n_majoranas,
        'avg_degree': avg_degree,
        'min_degree': min(degree.values()),
        'max_degree': max(degree.values()),
        'degree_distribution': degree,
        # Critical threshold: need avg_degree > 2 for chaos
        'chaos_viable': avg_degree >= 2.0 and len(unused) == 0
    }


def run_verification_suite(terms: List[Tuple[int, int, int, int]],
                           couplings: np.ndarray,
                           n_majoranas: int = 24,
                           output_dir: str = './verification_results') -> Dict:
    """
    Run the complete 6-pillar verification suite.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("="*70)
    print("COMPREHENSIVE CHAOS VERIFICATION SUITE")
    print(f"N = {n_majoranas} Majoranas, {len(terms)} terms")
    print("="*70)
    
    results = {
        'n_majoranas': n_majoranas,
        'n_terms': len(terms),
        'terms': terms,
        'couplings': couplings.tolist()
    }
    
    # === 1. MAJORANA COVERAGE ===
    print("\n[1/6] Checking Majorana Coverage...")
    coverage = check_majorana_coverage(n_majoranas, terms)
    results['coverage'] = coverage
    
    if coverage['unused_majoranas']:
        print(f"  ⚠️ WARNING: {len(coverage['unused_majoranas'])} cold Majoranas!")
        print(f"     Unused: {coverage['unused_majoranas']}")
        print(f"     This is effectively N={coverage['used_majoranas']*2}, not N={n_majoranas}!")
    else:
        print(f"  ✓ All {n_majoranas} Majoranas participate")
    
    print(f"  Average degree: {coverage['avg_degree']:.2f} (need >2 for chaos)")
    
    # === 2. FULL DIAGONALIZATION ===
    print("\n[2/6] Building Hamiltonian and full diagonalization...")
    H = build_syk_hamiltonian(n_majoranas, terms, couplings)
    eigenvalues = compute_full_spectrum(H)
    dim = len(eigenvalues)
    print(f"  ✓ Computed all {dim} eigenvalues")
    print(f"  Spectrum range: [{eigenvalues[0]:.4f}, {eigenvalues[-1]:.4f}]")
    
    # Check for degeneracies
    spacings_raw = np.diff(eigenvalues)
    n_degen = np.sum(spacings_raw < 1e-10)
    if n_degen > 0:
        print(f"  ⚠️ Found {n_degen} near-degeneracies (may indicate symmetry)")
    
    results['eigenvalues'] = eigenvalues.tolist()
    results['n_degeneracies'] = int(n_degen)
    
    # === 3. UNFOLDED LEVEL SPACING DISTRIBUTION ===
    print("\n[3/6] Computing unfolded Level Spacing Distribution...")
    unfolded = unfold_spectrum(eigenvalues)
    spacings = compute_level_spacings(unfolded)
    
    # Plot LSD
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    
    s_range = np.linspace(0, 4, 100)
    
    # Filter out NaN/inf values
    valid_spacings = spacings[np.isfinite(spacings)]
    if len(valid_spacings) < 10:
        print("  ⚠️ Too few valid spacings for histogram (highly degenerate spectrum)")
        valid_spacings = np.array([0.0, 0.0])  # Placeholder
    
    # Histogram
    axs[0].hist(valid_spacings, bins=50, density=True, alpha=0.7, 
                label='Data', color='steelblue', edgecolor='black')
    axs[0].plot(s_range, wigner_surmise(s_range), 'r-', lw=2, 
                label='GOE (Wigner)')
    axs[0].plot(s_range, poisson_distribution(s_range), 'g--', lw=2, 
                label='Poisson')
    axs[0].set_xlabel('Normalized spacing s')
    axs[0].set_ylabel('P(s)')
    axs[0].set_title('Level Spacing Distribution (Unfolded)')
    axs[0].legend()
    axs[0].set_xlim(0, 4)
    
    # Check for spike at s=0 (integrability red flag)
    spike_fraction = np.mean(spacings < 0.1)
    if spike_fraction > 0.15:
        axs[0].annotate(f'⚠️ Spike at 0: {spike_fraction:.1%}', 
                       xy=(0.1, 0.7), xycoords='axes fraction',
                       fontsize=12, color='red')
    
    # Cumulative distribution
    s_sorted = np.sort(spacings)
    cdf_data = np.arange(1, len(s_sorted)+1) / len(s_sorted)
    axs[1].plot(s_sorted, cdf_data, 'b-', lw=2, label='Data')
    
    # Theoretical CDFs
    cdf_goe = 1 - np.exp(-np.pi * s_range**2 / 4)
    cdf_poisson = 1 - np.exp(-s_range)
    axs[1].plot(s_range, cdf_goe, 'r-', lw=2, label='GOE')
    axs[1].plot(s_range, cdf_poisson, 'g--', lw=2, label='Poisson')
    axs[1].set_xlabel('s')
    axs[1].set_ylabel('CDF(s)')
    axs[1].set_title('Cumulative Distribution')
    axs[1].legend()
    
    plt.tight_layout()
    lsd_path = os.path.join(output_dir, 'level_spacing_distribution.png')
    plt.savefig(lsd_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {lsd_path}")
    
    results['lsd_spike_fraction'] = float(spike_fraction)
    
    # === 4. PARITY-SECTOR GAP RATIO (PRIMARY METRIC per Jafferis et al.) ===
    print("\n[4/7] Computing PARITY-SECTOR gap ratios (PRIMARY metric)...")
    parity_results = compute_parity_sector_gap_ratio(H)
    results['parity_gap_ratios'] = parity_results
    
    print(f"  Global ⟨r⟩: {parity_results['r_global']:.4f}")
    print(f"  Even sector ⟨r⟩: {parity_results['r_even']:.4f}")
    print(f"  Odd sector ⟨r⟩: {parity_results['r_odd']:.4f}")
    print(f"  ★ PRIMARY METRIC min(r_even, r_odd): {parity_results['r_parity']:.4f}")
    
    # Also compute band ratios for gravity sector analysis
    gap_ratios = compute_band_gap_ratios(eigenvalues)
    results['gap_ratios'] = gap_ratios
    
    print(f"  Low-energy band ⟨r⟩: {gap_ratios['low_energy']:.4f} (for gravity sector)")
    
    # Assess using PARITY metric (not global!)
    GOE_TARGET = 0.5307
    POISSON = 0.386
    parity_gr = parity_results['r_parity']
    
    if parity_gr > 0.50:
        print(f"  ✓ PARITY gap ratio indicates TRUE CHAOS (GOE)")
    elif parity_gr > 0.45:
        print(f"  ⚠️ MARGINAL: between Poisson and GOE")
    else:
        print(f"  ❌ PARITY gap ratio indicates INTEGRABILITY (Poisson-like)")
    
    # === 5. SPECTRAL FORM FACTOR ===
    print("\n[5/7] Computing Spectral Form Factor...")
    times, sff = compute_sff(eigenvalues)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.semilogy(times, sff / dim**2, 'b-', lw=1.5, alpha=0.8)
    ax.axhline(y=1.0, color='r', linestyle='--', label=f'Plateau (dim={dim})')
    ax.set_xlabel('Time t')
    ax.set_ylabel('SFF(t) / dim²')
    ax.set_title('Spectral Form Factor')
    
    # Annotate structure
    ax.annotate('Dip', xy=(times[np.argmin(sff[:len(sff)//2])], 
                           np.min(sff[:len(sff)//2])/dim**2),
               fontsize=10, ha='center')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    sff_path = os.path.join(output_dir, 'spectral_form_factor.png')
    plt.savefig(sff_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {sff_path}")
    
    # Check for ramp (linear growth after dip)
    dip_idx = np.argmin(sff[:len(sff)//2])
    post_dip_sff = sff[dip_idx:dip_idx + len(sff)//4]
    
    if len(post_dip_sff) > 10:
        # Linear fit to log(SFF) - should increase
        log_sff = np.log(post_dip_sff + 1)
        slope = np.polyfit(np.arange(len(log_sff)), log_sff, 1)[0]
        results['sff_ramp_slope'] = float(slope)
        if slope > 0:
            print(f"  ✓ Ramp detected (slope={slope:.4f})")
        else:
            print(f"  ⚠️ No clear ramp in SFF")
    
    # === 6. PARTICIPATION RATIO ===
    print("\n[6/6] Computing Participation Ratio...")
    pr_results = compute_participation_ratio(H)
    results['participation_ratio'] = pr_results
    
    print(f"  Mean PR: {pr_results['mean_pr']:.1f} / {pr_results['dim']} = {pr_results['pr_fraction']:.3f}")
    print(f"  Min PR: {pr_results['min_pr']:.1f}, Max PR: {pr_results['max_pr']:.1f}")
    
    if pr_results['pr_fraction'] > 0.3:
        print(f"  ✓ Eigenstates are DELOCALIZED (good for scrambling)")
    elif pr_results['pr_fraction'] > 0.1:
        print(f"  ⚠️ Moderate delocalization")
    else:
        print(f"  ❌ Eigenstates are LOCALIZED (not a scrambler)")
    
    # === 7. SPECTRAL RIGIDITY (7th Pillar) ===
    print("\n[7/7] Computing Spectral Rigidity (Δ₃)...")
    rigidity = compute_spectral_rigidity(unfolded)
    results['spectral_rigidity'] = rigidity
    
    print(f"  Ratio to Poisson: {rigidity['ratio_to_poisson']:.3f}")
    if rigidity['follows_rmt']:
        print(f"  ✓ Follows RMT scaling (ratio << 1)")
    else:
        print(f"  ⚠️ Does not follow RMT scaling")
    
    # === FINAL VERDICT (7 Pillars) ===
    print("\n" + "="*70)
    print("VERIFICATION VERDICT (7 Pillars)")
    print("="*70)
    
    chaos_score = 0
    
    # Criterion 1: Full Majorana coverage
    if coverage['coverage'] == 1.0:
        chaos_score += 1
        print("✓ [1/7] Full Majorana coverage")
    else:
        print(f"✗ [1/7] Incomplete coverage ({coverage['coverage']:.1%})")
    
    # Criterion 2: No degeneracies
    if n_degen < dim * 0.01:
        chaos_score += 1
        print("✓ [2/7] No significant degeneracies")
    else:
        print(f"✗ [2/7] Found {n_degen} degeneracies")
    
    # Criterion 3: No spike at s=0
    if spike_fraction < 0.15:
        chaos_score += 1
        print("✓ [3/7] No integrability spike in LSD")
    else:
        print(f"✗ [3/7] Integrability spike: {spike_fraction:.1%}")
    
    # Criterion 4: PARITY-SECTOR Gap ratio (PRIMARY METRIC)
    if parity_gr > 0.50:
        chaos_score += 1
        print(f"✓ [4/7] PARITY ⟨r⟩={parity_gr:.4f} (TRUE GOE)")
    elif parity_gr > 0.45:
        print(f"⚠️ [4/7] PARITY ⟨r⟩={parity_gr:.4f} (MARGINAL)")
    else:
        print(f"✗ [4/7] PARITY ⟨r⟩={parity_gr:.4f} (not GOE)")
    
    # Criterion 5: Low-energy gap ratio
    if gap_ratios['low_energy'] > 0.48:
        chaos_score += 1
        print(f"✓ [5/7] Low-energy <r>={gap_ratios['low_energy']:.4f} (gravity OK)")
    else:
        print(f"✗ [5/7] Low-energy <r>={gap_ratios['low_energy']:.4f} (gravity broken)")
    
    # Criterion 6: Participation ratio
    if pr_results['pr_fraction'] > 0.2:
        chaos_score += 1
        print(f"✓ [6/7] PR fraction={pr_results['pr_fraction']:.3f} (scrambling)")
    else:
        print(f"✗ [6/7] PR fraction={pr_results['pr_fraction']:.3f} (localized)")
    
    # Criterion 7: Spectral rigidity (RMT)
    if rigidity['follows_rmt']:
        chaos_score += 1
        print(f"✓ [7/7] Spectral rigidity follows RMT")
    else:
        print(f"✗ [7/7] Spectral rigidity ratio={rigidity['ratio_to_poisson']:.2f}")
    
    # Also check SFF ramp (informative but not scored separately)
    ramp_info = detect_ramp_rigidity(times, sff, dim)
    results['sff_ramp'] = ramp_info
    if ramp_info['valid'] and ramp_info['is_rmt']:
        print(f"  (SFF ramp slope={ramp_info['slope']:.2f}, R²={ramp_info['r_squared']:.2f} ✓)")
    elif ramp_info['valid']:
        print(f"  (SFF ramp slope={ramp_info['slope']:.2f} - not ideal)")
    
    results['chaos_score'] = chaos_score
    results['verdict'] = 'CHAOTIC' if chaos_score >= 6 else ('MARGINAL' if chaos_score >= 4 else 'INTEGRABLE')
    
    print(f"\nFINAL SCORE: {chaos_score}/7")
    print(f"VERDICT: {results['verdict']}")
    
    if chaos_score >= 6:
        print("\n🔥 EXTRAORDINARY CLAIM SUPPORTED!")
        print("   This sparse Hamiltonian exhibits genuine chaos signatures.")
    elif chaos_score >= 4:
        print("\n⚠️ EVIDENCE IS MARGINAL")
        print("   More investigation needed before publication claims.")
    else:
        print("\n❌ CLAIM NOT SUPPORTED")
        print("   This Hamiltonian does not exhibit robust chaos.")
    
    # Save results
    results_path = os.path.join(output_dir, 'verification_results.pkl')
    with open(results_path, 'wb') as f:
        pickle.dump(results, f)
    
    summary_path = os.path.join(output_dir, 'verification_summary.txt')
    with open(summary_path, 'w') as f:
        f.write(f"Chaos Verification for {len(terms)}-term N={n_majoranas} SYK\n")
        f.write("="*50 + "\n\n")
        f.write(f"Chaos Score: {chaos_score}/7\n")
        f.write(f"Verdict: {results['verdict']}\n\n")
        f.write(f"PARITY Gap Ratio (PRIMARY): {parity_gr:.4f}\n")
        f.write(f"  Even sector: {parity_results['r_even']:.4f}\n")
        f.write(f"  Odd sector: {parity_results['r_odd']:.4f}\n")
        f.write(f"Low-Energy Gap Ratio: {gap_ratios['low_energy']:.4f}\n")
        f.write(f"Participation Ratio: {pr_results['pr_fraction']:.3f}\n")
        f.write(f"Majorana Coverage: {coverage['coverage']:.1%}\n")
    
    print(f"\n✓ Results saved to: {output_dir}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Chaos Verification Suite (7 Pillars)")
    parser.add_argument("--pkl", type=str, required=True, 
                        help="Path to best Hamiltonian pickle")
    parser.add_argument("--output", type=str, default="./verification_results",
                        help="Output directory")
    parser.add_argument("--n_majoranas", type=int, default=24,
                        help="Number of Majoranas")
    parser.add_argument("--smooth-factor", type=int, default=50,
                        help="Unfolding smooth factor (higher=more detail, 50 recommended)")
    args = parser.parse_args()
    
    # Load Hamiltonian
    with open(args.pkl, 'rb') as f:
        data = pickle.load(f)
    
    terms = data.get('terms', [])
    couplings = np.array(data.get('couplings', np.ones(len(terms))))
    
    print(f"Loaded Hamiltonian: {len(terms)} terms")
    print(f"Terms: {terms}")
    
    run_verification_suite(
        terms=terms,
        couplings=couplings,
        n_majoranas=args.n_majoranas,
        output_dir=args.output
    )
