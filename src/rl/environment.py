"""
RL Environment for Hardware-Aware SYK Hamiltonian Optimization

Objective: Find sparse SYK Hamiltonians that are:
1. Chaotic (gap_ratio >= 0.53)
2. Hardware-compatible (high fidelity)
3. Minimize physical Sycamore qubits needed
"""

import numpy as np
from typing import List, Tuple, Dict, Optional

from src.rl.hardware import (
    generate_sycamore_compatible_terms,
    estimate_hardware_cost_2d,
    find_minimum_grid_size,
    find_compact_placement,
    compute_qubit_connectivity,
    get_qubit_coverage,
    SYCAMORE_5x5,
    SycamoreGrid
)


class HardwareSYKEnvironment:
    """
    RL Environment for finding hardware-compatible chaotic Hamiltonians
    that minimize physical Sycamore qubits.
    
    State: Features describing current Hamiltonian
    Action: Add/remove/swap a term
    Reward: Chaos score + hardware feasibility + qubit minimization bonus
    """
    
    def __init__(self, 
                 n_majoranas: int = 24,
                 target_fidelity: float = 0.30,  # Lowered for N=24: 0.999^depth * 0.97^qubits
                 target_gap_ratio: float = 0.53,
                 max_depth: int = 40,
                 max_physical_qubits: int = 25,
                 min_terms: int = 18,  # Increased from 12: prevent localized islands
                 grid: SycamoreGrid = SYCAMORE_5x5,
                 gpu_evaluator_fn=None):
        """
        Initialize environment.
        
        Args:
            n_majoranas: Number of Majorana fermions
            target_fidelity: Minimum hardware fidelity target
            target_gap_ratio: Minimum gap ratio for chaos (GOE ~ 0.53)
            max_depth: Maximum acceptable circuit depth
            max_physical_qubits: Target maximum physical qubits (for reward)
            grid: Sycamore grid to use for cost estimation
            gpu_evaluator_fn: Optional function for GPU chaos evaluation
        """
        self.n_maj = n_majoranas
        self.n_qubits = n_majoranas // 2  # Logical qubits
        self.target_fidelity = target_fidelity
        self.target_gap_ratio = target_gap_ratio
        self.max_depth = max_depth
        self.max_physical_qubits = max_physical_qubits
        self.grid = grid
        self.gpu_evaluator_fn = gpu_evaluator_fn
        self.min_terms = min_terms  # NEW: Minimum terms constraint
        
        # Generate hardware-compatible terms using 2D topology
        self.all_possible_terms = generate_sycamore_compatible_terms(
            n_majoranas, grid, max_distance=2
        )
        
        # Current state
        self.selected_terms: List[Tuple[int, int, int, int]] = []
        self.current_couplings: np.ndarray = np.array([])
        
        # Tracking
        self.history: List[Dict] = []
        self.step_count = 0
        
    def reset(self, n_initial_terms: int = 4, initial_hamiltonian_terms: List = None) -> np.ndarray:
        """
        Reset environment. Supports warm start with specific terms.
        
        Args:
            n_initial_terms: Number of random terms if starting from scratch
            initial_hamiltonian_terms: List of specific terms to initialize with (Warm Start)
        """
        if initial_hamiltonian_terms is not None and len(initial_hamiltonian_terms) > 0:
            # Warm start from Provided Hamiltonian
            self.selected_terms = list(initial_hamiltonian_terms)
            # Re-initialize couplings (or could carry over, but fresh optimization is usually good)
            self.current_couplings = np.random.normal(0, 1.0, size=len(self.selected_terms))
        elif len(self.all_possible_terms) == 0:
            self.selected_terms = []
            self.current_couplings = np.array([])
        else:
            # Cold start
            indices = np.random.choice(
                len(self.all_possible_terms), 
                size=min(n_initial_terms, len(self.all_possible_terms)), 
                replace=False
            )
            self.selected_terms = [self.all_possible_terms[i] for i in indices]
            self.current_couplings = np.random.normal(0, 1.0, size=len(self.selected_terms))
        
        self.step_count = 0
        self.history = []
        
        return self._get_state()
    
    def _get_state(self) -> np.ndarray:
        """
        State representation for RL agent.
        Returns feature vector describing current Hamiltonian.
        
        Features:
        0: Number of terms (normalized)
        1-2: Term locality statistics
        3-4: Coupling statistics
        5: Qubit coverage
        6: Connectivity
        7: Physical qubits used (normalized) - NEW
        8: Estimated fidelity - NEW
        9: Padding
        """
        if len(self.selected_terms) == 0:
            return np.zeros(10)
        
        features = []
        
        # 1. Number of terms (normalized)
        features.append(len(self.selected_terms) / 30.0)
        
        # 2. Average term locality (how spread out are indices?)
        localities = [l - i for (i, j, k, l) in self.selected_terms]
        features.append(np.mean(localities) / self.n_maj)
        features.append(np.std(localities) / self.n_maj if len(localities) > 1 else 0)
        
        # 3. Coupling statistics (normalized to prevent unbounded values)
        # Clip couplings to [-2, 2] for stability
        clipped_couplings = np.clip(self.current_couplings, -2.0, 2.0)
        features.append(np.mean(np.abs(clipped_couplings)) / 2.0)  # Normalize to [0, 1]
        features.append(np.std(clipped_couplings) / 2.0 if len(clipped_couplings) > 1 else 0)
        
        # 4. Qubit coverage
        features.append(get_qubit_coverage(self.selected_terms, self.n_qubits))
        
        # 5. Connectivity
        features.append(compute_qubit_connectivity(self.selected_terms, self.n_qubits))
        
        # 6. Physical qubits used (normalized by max) - NEW
        hw_metrics = estimate_hardware_cost_2d(
            self.selected_terms, self.n_maj, self.grid
        )
        physical_used = hw_metrics.get('physical_qubits_used', self.n_qubits)
        features.append(physical_used / self.max_physical_qubits)
        
        # 7. Estimated fidelity - NEW
        features.append(hw_metrics.get('fidelity', 0.0))
        
        # Pad to fixed size
        while len(features) < 10:
            features.append(0.0)
        
        return np.array(features[:10])
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute action and return (next_state, reward, done, info).
        
        Actions:
        - 0xx: Add term at index xx
        - 1xx: Remove term at index xx
        - 2xx: Swap term at index xx
        - 3xx: Mutate coupling at index xx
        """
        action_type = action // 100
        action_param = action % 100
        
        # Execute action
        if action_type == 0 and len(self.selected_terms) < 30:
            # Add term with ACTION FILTER for Majorana coverage
            used_majoranas = set()
            for t in self.selected_terms:
                used_majoranas.update(t)
            unused_majoranas = set(range(self.n_maj)) - used_majoranas
            
            if unused_majoranas:
                # CONNECTIVITY PHASE: Only show terms that bridge to unused Majoranas
                available = [t for t in self.all_possible_terms 
                             if t not in self.selected_terms 
                             and any(m in unused_majoranas for m in t)]
            else:
                # Full coverage achieved: all terms available
                available = [t for t in self.all_possible_terms if t not in self.selected_terms]
            
            if available:
                new_term = available[action_param % len(available)]
                self.selected_terms.append(new_term)
                self.current_couplings = np.append(
                    self.current_couplings, 
                    np.random.normal(0, 1.0)
                )
        
        elif action_type == 1 and len(self.selected_terms) > self.min_terms:
            # Remove term (but never below min_terms)
            idx = action_param % len(self.selected_terms)
            self.selected_terms.pop(idx)
            self.current_couplings = np.delete(self.current_couplings, idx)
        
        elif action_type == 2 and len(self.selected_terms) > 0:
            # Swap term
            idx = action_param % len(self.selected_terms)
            available = [t for t in self.all_possible_terms if t not in self.selected_terms]
            if available:
                new_term = available[action_param % len(available)]
                self.selected_terms[idx] = new_term
        
        elif action_type == 3 and len(self.selected_terms) > 0:
            # Mutate coupling
            idx = action_param % len(self.current_couplings)
            self.current_couplings[idx] += np.random.normal(0, 0.1)
        
        self.step_count += 1
        
        # Calculate reward
        reward, info = self._compute_reward()
        
        # Episode termination: success if all targets met
        # CRITICAL: Use effective_fidelity (includes decoherence+readout)
        done = (
            info.get('effective_fidelity', 0) >= self.target_fidelity and 
            info.get('gap_ratio', 0) >= self.target_gap_ratio and
            info.get('physical_qubits_used', 100) <= self.max_physical_qubits
        )
        
        # Track history
        self.history.append(info)
        
        return self._get_state(), reward, done, info
    
    def _compute_reward(self) -> Tuple[float, Dict]:
        """
        Compute reward: balance chaos, hardware feasibility, and qubit count.
        Returns effective_fidelity (with decoherence+readout) in info.
        """
        if len(self.selected_terms) == 0:
            return -1.0, {'error': 'no_terms'}
        
        # Hardware cost using 2D topology
        hw_metrics = estimate_hardware_cost_2d(
            self.selected_terms, self.n_maj, self.grid
        )
        
        # Chaos score (heuristic or GPU)
        chaos_metrics = self._estimate_chaos()
        
        # Combined reward (also computes effective_fidelity)
        reward, effective_fidelity = self._compute_combined_reward(hw_metrics, chaos_metrics)
        
        # Include effective_fidelity in info for done condition
        return reward, {
            **hw_metrics, 
            **chaos_metrics, 
            'effective_fidelity': effective_fidelity
        }
    
    def _estimate_chaos(self) -> Dict[str, float]:
        """
        3-TIER CHAOS ESTIMATION (Optimized for Speed):
        
        Tier 1: Coverage < 100% → Cheap heuristics (milliseconds)
        Tier 2: Coverage == 100% → Fast GPU eigenvalues (seconds)
        Tier 3: Gap ratio > 0.45 → Full PR/Rigidity audit (tens of seconds)
        
        This replaces the previous approach that computed full eigenvectors
        on every step, which was causing 8-12 min/episode.
        """
        # === Compute Majorana Coverage ===
        used_majoranas = set()
        for t in self.selected_terms:
            used_majoranas.update(t)
        coverage = len(used_majoranas) / self.n_maj
        sparsity = self._compute_sparsity()
        
        # =====================================================================
        # TIER 1: Coverage < 100% → NO DIAGONALIZATION (milliseconds)
        # =====================================================================
        if coverage < 1.0:
            estimated_r = 0.38 + (0.10 * coverage)
            return {
                'gap_ratio': estimated_r,
                'sparsity': sparsity,
                'coverage': coverage,
                'rigidity_ratio': 1.0,
                'pr_fraction': 0.01,
                'is_valid': False
            }
        
        # =====================================================================
        # TIER 2: Coverage == 100% → PARITY-SECTOR GPU (the CORRECT metric!)
        # =====================================================================
        if self.gpu_evaluator_fn is not None:
            try:
                # Import the PARITY-AWARE function
                from src.experiments.gpu_gap import run_spectral_job_parity, run_spectral_job_full
                
                # PARITY-SECTOR: Compute gap ratio in BOTH sectors, take min
                parity_result = run_spectral_job_parity(
                    self.selected_terms,
                    self.current_couplings,
                    self.n_maj,
                    gpu_id=0
                )
                gap_ratio = parity_result.get('gap_ratio', 0.38)  # This is min(r_even, r_odd)
                r_even = parity_result.get('r_even', 0.38)
                r_odd = parity_result.get('r_odd', 0.38)
                
                # =====================================================================
                # TIER 3: Parity gap ratio > 0.45 → FULL AUDIT (PR + Rigidity)
                # =====================================================================
                if gap_ratio > 0.45:
                    # Only now do we pay the eigenvector tax
                    full_result = run_spectral_job_full(
                        self.selected_terms,
                        self.current_couplings,
                        self.n_maj,
                        gpu_id=0
                    )
                    return {
                        'gap_ratio': gap_ratio,  # Use parity-aware metric!
                        'gap_ratio_parity': gap_ratio,
                        'r_even': r_even,
                        'r_odd': r_odd,
                        'sparsity': sparsity,
                        'coverage': 1.0,
                        'rigidity_ratio': full_result.get('rigidity_ratio', 1.0),
                        'pr_fraction': full_result.get('pr_fraction', 0.01),
                        'is_valid': True,
                        'gpu_verified': True,
                        'full_audit': True
                    }
                else:
                    # Not chaotic enough yet - skip expensive PR/Rigidity
                    return {
                        'gap_ratio': gap_ratio,  # Parity-aware metric
                        'gap_ratio_parity': gap_ratio,
                        'r_even': r_even,
                        'r_odd': r_odd,
                        'sparsity': sparsity,
                        'coverage': 1.0,
                        'rigidity_ratio': 1.0,  # Assume integrable
                        'pr_fraction': 0.01,    # Assume localized
                        'is_valid': True,
                        'gpu_verified': True,
                        'full_audit': False
                    }
                    
            except Exception as e:
                pass  # Fall back to conservative default
        
        # Fallback if no GPU: conservative estimate
        return {
            'gap_ratio': 0.48,
            'sparsity': sparsity,
            'coverage': 1.0,
            'rigidity_ratio': 1.0,
            'pr_fraction': 0.01,
            'is_valid': True
        }
    
    def _compute_sparsity(self) -> float:
        """Compute sparsity ratio: n_terms / max_possible_terms."""
        max_terms = len(self.all_possible_terms)
        if max_terms == 0:
            return 0.0
        return len(self.selected_terms) / max_terms
    
    def _compute_combined_reward(self, 
                                  hw_metrics: Dict, 
                                  chaos_metrics: Dict) -> Tuple[float, float]:
        """
        8-Pillar Reward Function with Anti-Localization:
        - Majorana coverage gating
        - Chaos score with GOE target
        - Spectral rigidity bonus (Δ₃)
        - PR penalty (anti-localization)
        - Degree variance penalty (uniform connectivity)
        - Soft fidelity ramp
        
        Returns:
            (reward, effective_fidelity) tuple
        """
        fidelity = hw_metrics.get('fidelity', 0)
        depth = hw_metrics.get('depth', 0)
        gap_ratio = chaos_metrics.get('gap_ratio', 0)
        sparsity = chaos_metrics.get('sparsity', 0)
        rigidity_ratio = chaos_metrics.get('rigidity_ratio', 1.0)
        pr_fraction = chaos_metrics.get('pr_fraction', 0.01)
        physical_qubits = hw_metrics.get('physical_qubits_used', self.n_qubits)
        
        # === 0. Majorana Coverage Calculation ===
        used_majoranas = set()
        for t in self.selected_terms:
            used_majoranas.update(t)
        coverage_fraction = len(used_majoranas) / self.n_maj
        
        # === 1. Effective Fidelity (Decoherence + Readout) ===
        decoherence_factor = 0.999 ** depth
        readout_fidelity = 0.97 ** physical_qubits
        effective_fidelity = fidelity * decoherence_factor * readout_fidelity
        
        # === 1.5 CHAOS FACTOR: Gate hardware bonuses on physics success ===
        # Ramps from 0 (at Poisson 0.38) to 1 (at 0.41)
        # If chaos not achieved, hardware bonuses are suppressed
        CHAOS_GATE_THRESHOLD = 0.41
        chaos_factor = np.clip((gap_ratio - 0.38) / (CHAOS_GATE_THRESHOLD - 0.38), 0.0, 1.0)
        
        # === 2. Chaos Score (Gap Ratio) ===
        if gap_ratio >= self.target_gap_ratio:
            chaos_score = 2.0 + (gap_ratio - self.target_gap_ratio) * 15.0
        else:
            chaos_score = (gap_ratio - 0.38) / (self.target_gap_ratio - 0.38) * 2.0 - 2.0
        
        # === 3. Coverage Score ===
        coverage_score = 0.5 * coverage_fraction
        
        # === 4. Spectral Rigidity Bonus ===
        if coverage_fraction >= 1.0 and rigidity_ratio < 0.3:
            rigidity_bonus = 15.0 * (1.0 - rigidity_ratio)
        elif coverage_fraction >= 1.0 and rigidity_ratio < 0.5:
            rigidity_bonus = 5.0 * (0.5 - rigidity_ratio)
        else:
            rigidity_bonus = 0.0
        
        # === 5. ANTI-LOCALIZATION: PR Penalty ===
        # Penalize pr_fraction < 0.2 (localized islands)
        if coverage_fraction >= 1.0 and pr_fraction < 0.2:
            pr_penalty = 15.0 * (0.2 - pr_fraction)  # Up to -3 penalty
        else:
            pr_penalty = 0.0
        
        # === 6. ANTI-LOCALIZATION: Degree Variance Penalty ===
        # Penalize non-uniform connectivity (some Majoranas have high degree, others low)
        degree_counts = {}
        for t in self.selected_terms:
            for m in t:
                degree_counts[m] = degree_counts.get(m, 0) + 1
        if degree_counts:
            degrees = list(degree_counts.values())
            degree_variance = np.var(degrees)
            # Target: uniform distribution (variance~0), penalize high variance
            degree_penalty = min(2.0, degree_variance * 0.5)
        else:
            degree_penalty = 0.0
        
        # === 7. Qubit Bonus (100% coverage only) ===
        if coverage_fraction >= 1.0:
            chaos_progress = np.clip((gap_ratio - 0.38) / (0.53 - 0.38), 0, 1)
            base_qubit_bonus = (self.max_physical_qubits - physical_qubits) / self.max_physical_qubits
            
            if physical_qubits <= 4:    tier = 2.0
            elif physical_qubits <= 9:  tier = 1.25
            elif physical_qubits <= 16: tier = 0.5
            else:                       tier = 0.0
            
            qubit_score = (base_qubit_bonus + tier) * (0.2 + 0.8 * chaos_progress)
        else:
            qubit_score = 0.0
        
        # === 8. Fidelity RAMP (soft) ===
        fidelity_penalty = max(0, (self.target_fidelity - effective_fidelity) * 5.0)
        depth_penalty = max(0, (depth - self.max_depth) / self.max_depth) if depth > self.max_depth else 0
        
        # === 9. Final Combination (with CHAOS-GATED hardware bonuses) ===
        # qubit_score is gated by chaos_factor: no hardware bonus without physics
        gated_qubit_score = qubit_score * chaos_factor
        
        reward = (3.0 * chaos_score) + \
                 coverage_score + \
                 rigidity_bonus + \
                 (1.0 * gated_qubit_score) - \
                 pr_penalty - \
                 degree_penalty - \
                 (2.0 * fidelity_penalty) - \
                 depth_penalty
        
        # Success bonus (all pillars pass including PR > 0.2)
        if (coverage_fraction >= 1.0 and
            effective_fidelity >= self.target_fidelity and 
            gap_ratio >= self.target_gap_ratio and 
            rigidity_ratio < 0.3 and
            pr_fraction >= 0.2 and
            depth <= self.max_depth):
            reward += 20.0
        
        return reward, effective_fidelity
    
    def get_hamiltonian_data(self) -> Dict:
        """
        Export current Hamiltonian configuration.
        """
        hw_metrics = estimate_hardware_cost_2d(
            self.selected_terms, self.n_maj, self.grid
        )
        
        return {
            'terms': list(self.selected_terms),
            'couplings': self.current_couplings.copy(),
            'n_majoranas': self.n_maj,
            'n_logical_qubits': self.n_qubits,
            'n_physical_qubits': hw_metrics.get('physical_qubits_used', 0),
            'grid_size': self.grid.rows * self.grid.cols,
            'fidelity': hw_metrics.get('fidelity', 0),
            'depth': hw_metrics.get('depth', 0)
        }
    
    def get_minimum_grid_for_current(self) -> Dict:
        """
        Find the minimum Sycamore grid size for the current Hamiltonian.
        """
        return find_minimum_grid_size(
            self.selected_terms, 
            self.n_maj, 
            target_fidelity=self.target_fidelity
        )
    
    @property
    def term_space_size(self) -> int:
        """Number of possible terms in the action space."""
        return len(self.all_possible_terms)
