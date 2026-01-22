"""
Versioned RL Environments for Sparse SYK

Each environment version uses a different reward function:
- V1: Original ungated qubit bonus
- V2: Chaos-gated qubit bonus (current production)

Import the version you want:
    from src.rl.environments import HardwareSYKEnvironmentV1, HardwareSYKEnvironmentV2
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from .hardware import (
    SycamoreGrid, 
    SYCAMORE_5x5,
    estimate_hardware_cost_2d
)

# Import base environment
from .environment import HardwareSYKEnvironment


class HardwareSYKEnvironmentV1(HardwareSYKEnvironment):
    """
    V1 Reward: Ungated qubit bonus.
    
    Qubit tier bonuses (4.0, 3.0, 2.0, 1.0) are NOT gated by chaos progress.
    This can lead to agents finding tiny integrable Hamiltonians.
    """
    
    REWARD_VERSION = "v1"
    
    def _compute_combined_reward(self, 
                                  hw_metrics: Dict, 
                                  chaos_metrics: Dict) -> Tuple[float, float]:
        """V1 reward: ungated qubit bonus."""
        fidelity = hw_metrics.get('fidelity', 0)
        depth = hw_metrics.get('depth', 0)
        gap_ratio = chaos_metrics.get('gap_ratio', 0)
        sparsity = chaos_metrics.get('sparsity', 0)
        physical_qubits = hw_metrics.get('physical_qubits_used', self.n_qubits)
        
        # Effective fidelity
        decoherence_factor = 0.999 ** depth
        readout_fidelity = 0.97 ** physical_qubits
        effective_fidelity = fidelity * decoherence_factor * readout_fidelity
        
        # Constraint penalties
        fidelity_penalty = max(0, (self.target_fidelity - effective_fidelity) * 5)
        depth_penalty = max(0, (depth - self.max_depth) / self.max_depth) if depth > self.max_depth else 0
        
        # Chaos bonus (linear ramp)
        if gap_ratio >= self.target_gap_ratio:
            chaos_bonus = (gap_ratio - self.target_gap_ratio) / 0.07
        else:
            progress = (gap_ratio - 0.38) / (self.target_gap_ratio - 0.38)
            chaos_bonus = progress - 1.0
        
        # Qubit bonus (UNGATED)
        qubit_bonus = (self.max_physical_qubits - physical_qubits) / self.max_physical_qubits
        if physical_qubits <= 4:   qubit_bonus += 4.0
        elif physical_qubits <= 9:  qubit_bonus += 3.0
        elif physical_qubits <= 16: qubit_bonus += 2.0
        elif physical_qubits <= 25: qubit_bonus += 1.0
        
        # Sparsity penalty
        sparsity_penalty = 1.0 if sparsity < 0.05 else (0.5 if sparsity < 0.10 else 0)
        
        # Combination
        reward = (1.5 * chaos_bonus + 0.8 * qubit_bonus - 
                  fidelity_penalty - depth_penalty - sparsity_penalty)
        
        if (effective_fidelity >= self.target_fidelity and 
            gap_ratio >= self.target_gap_ratio and depth <= self.max_depth):
            reward += 5.0
        
        return reward, effective_fidelity


class HardwareSYKEnvironmentV2(HardwareSYKEnvironment):
    """
    V2 Reward: Chaos-gated qubit bonus.
    
    Qubit minimization rewards are scaled by chaos_progress:
    - At gap_ratio=0.38: only 20% of qubit bonus
    - At gap_ratio=0.53+: full 100% of qubit bonus
    
    This prevents agents from "cheating" with tiny integrable Hamiltonians.
    """
    
    REWARD_VERSION = "v2"
    
    def _compute_combined_reward(self, 
                                  hw_metrics: Dict, 
                                  chaos_metrics: Dict) -> Tuple[float, float]:
        """V2 reward: chaos-gated qubit bonus."""
        fidelity = hw_metrics.get('fidelity', 0)
        depth = hw_metrics.get('depth', 0)
        gap_ratio = chaos_metrics.get('gap_ratio', 0)
        physical_qubits = hw_metrics.get('physical_qubits_used', self.n_qubits)
        
        # Effective fidelity
        decoherence_factor = 0.999 ** depth
        readout_fidelity = 0.97 ** physical_qubits
        effective_fidelity = fidelity * decoherence_factor * readout_fidelity
        
        # Chaos score (steeper gradient)
        if gap_ratio >= self.target_gap_ratio:
            chaos_score = 2.0 + (gap_ratio - self.target_gap_ratio) * 20.0
        else:
            chaos_score = (gap_ratio - 0.38) / (self.target_gap_ratio - 0.38) * 2.0 - 2.0
        
        # CHAOS-GATED qubit bonus
        chaos_progress = np.clip((gap_ratio - 0.38) / (0.53 - 0.38), 0, 1)
        base_qubit_bonus = (self.max_physical_qubits - physical_qubits) / self.max_physical_qubits
        
        if physical_qubits <= 4:    tier = 4.0
        elif physical_qubits <= 9:  tier = 2.5
        elif physical_qubits <= 16: tier = 1.0
        else:                       tier = 0.0
        
        # Gate by chaos progress: 20% at 0.38, 100% at 0.53
        qubit_score = (base_qubit_bonus + tier) * (0.2 + 0.8 * chaos_progress)
        
        # Penalties
        fidelity_penalty = max(0, (self.target_fidelity - effective_fidelity) * 10)
        depth_penalty = max(0, (depth - self.max_depth) / self.max_depth) if depth > self.max_depth else 0
        
        # Chaos-prioritized combination
        reward = 2.5 * chaos_score + 0.6 * qubit_score - fidelity_penalty - depth_penalty
        
        if (effective_fidelity >= self.target_fidelity and 
            gap_ratio >= self.target_gap_ratio and depth <= self.max_depth):
            reward += 10.0
        
        return reward, effective_fidelity


# Default to latest version
HardwareSYKEnvironmentLatest = HardwareSYKEnvironmentV2

# Version registry
ENVIRONMENT_VERSIONS = {
    'v1': HardwareSYKEnvironmentV1,
    'v2': HardwareSYKEnvironmentV2,
}


def get_environment(version: str = 'v2', **kwargs):
    """Factory function to get versioned environment."""
    if version not in ENVIRONMENT_VERSIONS:
        raise ValueError(f"Unknown version: {version}. Available: {list(ENVIRONMENT_VERSIONS.keys())}")
    return ENVIRONMENT_VERSIONS[version](**kwargs)
