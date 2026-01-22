import time, os
import numpy as np
import multiprocessing as mp
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline

def compute_gap_ratio_exact(eigenvalues):
    """
    Compute gap ratio exactly matching verify_chaos.py logic.
    Does NOT use np.unique(), just filters small spacings.
    """
    spacings = np.diff(eigenvalues)
    # Filter out degeneracies (same threshold as verify_chaos.py)
    spacings = spacings[spacings > 1e-12]
    
    if len(spacings) < 2:
        return 0.38, 0.0
    
    ratios = []
    for i in range(len(spacings) - 1):
        r = min(spacings[i], spacings[i+1]) / max(spacings[i], spacings[i+1])
        ratios.append(r)
    
    if not ratios:
        return 0.38, 0.0
        
    return np.mean(ratios), np.std(ratios)

def _unfold_spectrum_robust(eigenvalues, smooth_factor=50):
    """
    Robust spectrum unfolding matching verify_chaos.py.
    """
    n = len(eigenvalues)
    staircase = np.arange(1, n + 1)
    
    # Try spline fit first
    try:
        spline = UnivariateSpline(eigenvalues, staircase, s=n/smooth_factor, k=5)
        unfolded = spline(eigenvalues)
        return unfolded
    except:
        pass
        
    # Fallback: polynomial fit
    try:
        coeffs = np.polyfit(eigenvalues, staircase, deg=min(15, n//100))
        poly = np.poly1d(coeffs)
        unfolded = poly(eigenvalues)
        return unfolded
    except:
        # Emergency fallback: linear
        return (eigenvalues - eigenvalues[0]) / (eigenvalues[-1] - eigenvalues[0]) * n

def _compute_rigidity_exact(eigenvalues):
    """
    Compute spectral rigidity (Delta3) properly unfolding first.
    """
    try:
        # Unfold full spectrum
        unfolded = _unfold_spectrum_robust(eigenvalues)
        
        # Use middle 50%
        n = len(unfolded)
        start = n // 4
        end = 3 * n // 4
        levels = unfolded[start:end]
        
        L = int(np.sqrt(len(levels)))
        if L < 5: return 1.0
        
        # Compute Delta3 logic manually to avoid external dependencies
        n_levels = len(levels)
        n_windows = max(1, n_levels - L)
        
        delta3_values = []
        # Sample windows
        step = max(1, n_windows // 20)
        for i in range(0, n_windows, step):
            window = levels[i:i+L]
            # Rescale window to have density 1/L -> no, unfolded has density 1
            # We want to check rigidity on length L.
            # Delta3 = (1/L) * min_integral(N(E) - A*E - B)^2
            
            x = np.arange(L)
            y = window - window[0] # Shift to 0
            
            # Linear fit A*x + B
            A, B = np.polyfit(x, y, 1)
            fit = A * x + B
            
            delta3 = np.mean((y - fit)**2)
            delta3_values.append(delta3)
            
        actual_delta3 = np.mean(delta3_values) if delta3_values else 1.0
        
        # Poisson: Delta3 = L/15
        poisson_delta3 = L / 15.0
        
        return actual_delta3 / poisson_delta3
        
    except Exception:
        return 1.0

# ==============================================================================
# TIER 2: FAST GPU - Eigenvalues only (10-20x faster than eigenvectors)
# ==============================================================================
def run_spectral_job_fast(terms, couplings, n_majoranas, gpu_id=0):
    """
    FAST eigenvalue-only computation for gap ratio.
    
    Use this for Tier 2 verification when coverage == 100%.
    ~10-20x faster than full eigenvector decomposition.
    
    Returns:
        Dict with gap_ratio and is_chaotic (no PR/rigidity)
    """
    try:
        import cupy as cp
        import cupyx.scipy.sparse as cusparse
        
        def get_pauli_gpu_local(char):
            if char == 'I': return cusparse.eye(2, dtype=cp.complex128, format='csr')
            if char == 'X': return cusparse.csr_matrix(cp.array([[0, 1], [1, 0]], dtype=cp.complex128))
            if char == 'Y': return cusparse.csr_matrix(cp.array([[0, -1j], [1j, 0]], dtype=cp.complex128))
            if char == 'Z': return cusparse.csr_matrix(cp.array([[1, 0], [0, -1]], dtype=cp.complex128))

        def get_majorana_gpu_local(idx, n_qubits):
            k = idx // 2
            is_odd = idx % 2
            ops = [get_pauli_gpu_local('Z')] * k
            ops.append(get_pauli_gpu_local('Y') if is_odd else get_pauli_gpu_local('X'))
            ops.extend([get_pauli_gpu_local('I')] * (n_qubits - k - 1))
            mat = ops[0]
            for i in range(1, len(ops)):
                mat = cusparse.kron(mat, ops[i], format='csr')
            return mat
        
        with cp.cuda.Device(gpu_id):
            cp.get_default_memory_pool().free_all_blocks()
            
            n_qubits = n_majoranas // 2
            dim = 2 ** n_qubits
            
            # Build Hamiltonian
            H_sparse = cusparse.csr_matrix((dim, dim), dtype=cp.complex128)
            chis_gpu = [get_majorana_gpu_local(i, n_qubits) for i in range(n_majoranas)]
            
            for (i, j, k, l), J in zip(terms, couplings):
                term = chis_gpu[i] @ chis_gpu[j] @ chis_gpu[k] @ chis_gpu[l]
                H_sparse = H_sparse + term * J
            
            H_dense = H_sparse.toarray()
            del H_sparse, chis_gpu
            
            # FAST: Eigenvalues ONLY (no eigenvectors!)
            evals = cp.linalg.eigvalsh(H_dense)
            del H_dense
            
            evals_cpu = cp.asnumpy(evals).real
            r_mean, _ = compute_gap_ratio_exact(evals_cpu)
            
            return {
                'gap_ratio': r_mean,
                'is_chaotic': r_mean >= 0.50
            }
            
    except Exception as e:
        print(f"GPU Fast Eval Error: {e}")
        return {
            'gap_ratio': 0.38,
            'is_chaotic': False
        }

# ==============================================================================
# TIER 3: FULL AUDIT - Eigenvectors + PR + Rigidity (expensive, use sparingly!)
# ==============================================================================
def run_spectral_job_full(terms, couplings, n_majoranas, gpu_id=0):
    """
    FULL spectral analysis with eigenvectors for PR and rigidity.
    
    ONLY call this when:
    1. Coverage == 100%, AND
    2. Gap ratio > 0.45 (from fast check)
    
    Returns:
        Dict with gap_ratio, rigidity_ratio, pr_fraction, is_chaotic
    """
    try:
        import cupy as cp
        import cupyx.scipy.sparse as cusparse
        
        def get_pauli_gpu_local(char):
            if char == 'I': return cusparse.eye(2, dtype=cp.complex128, format='csr')
            if char == 'X': return cusparse.csr_matrix(cp.array([[0, 1], [1, 0]], dtype=cp.complex128))
            if char == 'Y': return cusparse.csr_matrix(cp.array([[0, -1j], [1j, 0]], dtype=cp.complex128))
            if char == 'Z': return cusparse.csr_matrix(cp.array([[1, 0], [0, -1]], dtype=cp.complex128))

        def get_majorana_gpu_local(idx, n_qubits):
            k = idx // 2
            is_odd = idx % 2
            ops = [get_pauli_gpu_local('Z')] * k
            ops.append(get_pauli_gpu_local('Y') if is_odd else get_pauli_gpu_local('X'))
            ops.extend([get_pauli_gpu_local('I')] * (n_qubits - k - 1))
            mat = ops[0]
            for i in range(1, len(ops)):
                mat = cusparse.kron(mat, ops[i], format='csr')
            return mat
        
        with cp.cuda.Device(gpu_id):
            cp.get_default_memory_pool().free_all_blocks()
            
            n_qubits = n_majoranas // 2
            dim = 2 ** n_qubits
            
            # Build Hamiltonian
            H_sparse = cusparse.csr_matrix((dim, dim), dtype=cp.complex128)
            chis_gpu = [get_majorana_gpu_local(i, n_qubits) for i in range(n_majoranas)]
            
            for (i, j, k, l), J in zip(terms, couplings):
                term = chis_gpu[i] @ chis_gpu[j] @ chis_gpu[k] @ chis_gpu[l]
                H_sparse = H_sparse + term * J
            
            H_dense = H_sparse.toarray()
            del H_sparse, chis_gpu
            
            # FULL: Eigenvectors needed for PR
            evals, evecs = cp.linalg.eigh(H_dense)
            del H_dense
            
            evals_cpu = cp.asnumpy(evals).real
            r_mean, _ = compute_gap_ratio_exact(evals_cpu)
            
            # PARTICIPATION RATIO (expensive!)
            evecs_cpu = cp.asnumpy(evecs)
            pr_values = []
            indices = range(0, dim, max(1, dim//500))
            for i in indices:
                psi = np.abs(evecs_cpu[:, i])**2
                ipr = np.sum(psi**2)
                pr = 1.0 / (ipr + 1e-12)
                pr_values.append(pr)
            
            mean_pr = np.mean(pr_values)
            pr_fraction = mean_pr / dim
            
            del evecs, evecs_cpu
            
            # SPECTRAL RIGIDITY
            rigidity_ratio = _compute_rigidity_exact(evals_cpu)
            
            return {
                'gap_ratio': r_mean,
                'rigidity_ratio': rigidity_ratio,
                'pr_fraction': pr_fraction,
                'is_chaotic': r_mean >= 0.50
            }
            
    except Exception as e:
        print(f"GPU Full Audit Error: {e}")
        return {
            'gap_ratio': 0.38,
            'rigidity_ratio': 1.0,
            'pr_fraction': 0.01,
            'is_chaotic': False
        }


# ==============================================================================
# PARITY-SECTOR AWARE: Computes gap ratio in BOTH parity sectors
# ==============================================================================
def run_spectral_job_parity(terms, couplings, n_majoranas, gpu_id=0):
    """
    PARITY-SECTOR AWARE gap ratio computation.
    
    Computes gap ratio separately in even and odd fermion parity sectors,
    then returns min(r_even, r_odd) as the "true" chaos metric.
    
    This is the CORRECT metric for comparing to GOE - global gap ratio
    can be artificially inflated by parity mixing.
    
    Returns:
        Dict with gap_ratio_parity (min of sectors), r_even, r_odd, is_chaotic
    """
    try:
        import cupy as cp
        import cupyx.scipy.sparse as cusparse
        
        def get_pauli_gpu_local(char):
            if char == 'I': return cusparse.eye(2, dtype=cp.complex128, format='csr')
            if char == 'X': return cusparse.csr_matrix(cp.array([[0, 1], [1, 0]], dtype=cp.complex128))
            if char == 'Y': return cusparse.csr_matrix(cp.array([[0, -1j], [1j, 0]], dtype=cp.complex128))
            if char == 'Z': return cusparse.csr_matrix(cp.array([[1, 0], [0, -1]], dtype=cp.complex128))

        def get_majorana_gpu_local(idx, n_qubits):
            k = idx // 2
            is_odd = idx % 2
            ops = [get_pauli_gpu_local('Z')] * k
            ops.append(get_pauli_gpu_local('Y') if is_odd else get_pauli_gpu_local('X'))
            ops.extend([get_pauli_gpu_local('I')] * (n_qubits - k - 1))
            mat = ops[0]
            for i in range(1, len(ops)):
                mat = cusparse.kron(mat, ops[i], format='csr')
            return mat
        
        with cp.cuda.Device(gpu_id):
            cp.get_default_memory_pool().free_all_blocks()
            
            n_qubits = n_majoranas // 2
            dim = 2 ** n_qubits
            
            # Build Hamiltonian
            H_sparse = cusparse.csr_matrix((dim, dim), dtype=cp.complex128)
            chis_gpu = [get_majorana_gpu_local(i, n_qubits) for i in range(n_majoranas)]
            
            for (i, j, k, l), J in zip(terms, couplings):
                term = chis_gpu[i] @ chis_gpu[j] @ chis_gpu[k] @ chis_gpu[l]
                H_sparse = H_sparse + term * J
            
            H_dense = H_sparse.toarray()
            del H_sparse, chis_gpu
            
            H_cpu = cp.asnumpy(H_dense)
            del H_dense
            
            # Build parity projection indices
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
            
            # Project to parity sectors
            H_even = H_cpu[np.ix_(even_indices, even_indices)]
            H_odd = H_cpu[np.ix_(odd_indices, odd_indices)]
            del H_cpu
            
            # Compute eigenvalues in each sector (back on GPU for speed)
            H_even_gpu = cp.array(H_even)
            H_odd_gpu = cp.array(H_odd)
            del H_even, H_odd
            
            evals_even = cp.linalg.eigvalsh(H_even_gpu)
            evals_odd = cp.linalg.eigvalsh(H_odd_gpu)
            del H_even_gpu, H_odd_gpu
            
            evals_even_cpu = cp.asnumpy(evals_even).real
            evals_odd_cpu = cp.asnumpy(evals_odd).real
            
            # Compute gap ratio in each sector
            r_even, _ = compute_gap_ratio_exact(evals_even_cpu)
            r_odd, _ = compute_gap_ratio_exact(evals_odd_cpu)
            
            # The TRUE chaos metric: minimum of both sectors
            r_parity = min(r_even, r_odd)
            
            return {
                'gap_ratio': r_parity,  # Use parity-aware as primary
                'gap_ratio_parity': r_parity,
                'r_even': r_even,
                'r_odd': r_odd,
                'is_chaotic': r_parity >= 0.50
            }
            
    except Exception as e:
        print(f"GPU Parity Eval Error: {e}")
        return {
            'gap_ratio': 0.38,
            'gap_ratio_parity': 0.38,
            'r_even': 0.38,
            'r_odd': 0.38,
            'is_chaotic': False
        }


# Legacy alias for backward compatibility
def run_spectral_job_for_rl(terms, couplings, n_majoranas, gpu_id=0):
    """DEPRECATED: Use run_spectral_job_fast or run_spectral_job_full instead."""
    return run_spectral_job_fast(terms, couplings, n_majoranas, gpu_id)

# Legacy worker (kept for compatibility)
def run_spectral_job(params):
    pass