"""
Vectorized SYK Environment for Parallel RL Training

Manages N parallel environments with synchronized stepping and
batch GPU evaluation for maximum hardware utilization.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional, Callable

from src.rl.environment import HardwareSYKEnvironment


class VectorizedSYKEnvironment:
    """
    Vectorized wrapper for N parallel SYK environments.
    
    Enables batch processing: all envs step together, candidates
    at 100% coverage are batched for GPU evaluation.
    
    Usage:
        vec_env = VectorizedSYKEnvironment(n_envs=8, n_majoranas=24)
        states = vec_env.reset()  # [n_envs, state_dim]
        
        for step in range(max_steps):
            actions = agent.select_actions(states)
            states, rewards, dones, infos = vec_env.step(actions)
    """
    
    def __init__(self,
                 n_envs: int = 8,
                 n_majoranas: int = 24,
                 target_fidelity: float = 0.30,
                 target_gap_ratio: float = 0.53,
                 min_terms: int = 12,
                 gpu_evaluator_fn: Optional[Callable] = None,
                 **env_kwargs):
        """
        Initialize vectorized environment.
        
        Args:
            n_envs: Number of parallel environments
            n_majoranas: Majorana count per environment
            target_fidelity: Hardware fidelity target
            target_gap_ratio: Chaos threshold (GOE ~0.53)
            min_terms: Minimum terms for chaos
            gpu_evaluator_fn: Optional GPU evaluator for batch calls
            **env_kwargs: Additional args for HardwareSYKEnvironment
        """
        self.n_envs = n_envs
        self.n_majoranas = n_majoranas
        self.gpu_evaluator_fn = gpu_evaluator_fn
        
        # Create N independent environments
        # CRITICAL: Pass GPU evaluator to each env so they get accurate metrics
        # at 100% coverage (gap_ratio, pr_fraction, rigidity_ratio)
        self.envs = [
            HardwareSYKEnvironment(
                n_majoranas=n_majoranas,
                target_fidelity=target_fidelity,
                target_gap_ratio=target_gap_ratio,
                min_terms=min_terms,
                gpu_evaluator_fn=gpu_evaluator_fn,  # ENABLED: Real metrics at 100% coverage
                **env_kwargs
            )
            for _ in range(n_envs)
        ]
        
        # State dimension from first env
        self.state_dim = 10  # Fixed in HardwareSYKEnvironment
        
        # Track step counts for GPU audit scheduling
        self.global_step = 0
        self.gpu_audit_frequency = 50
        
        # === STATE ENTROPY: Track unique topologies ===
        # A topology is the frozenset of term tuples (ignoring couplings)
        # This encourages exploration of different Hamiltonian structures
        self.visited_topologies = set()  # Set of frozensets
        self.novel_state_bonus = 0.5  # Reward for visiting new 100%-coverage topology
        self.state_entropy_active = True  # Can be disabled for ablation
        
    def reset(self, n_initial_terms: int = 5, initial_hamiltonian_terms: List = None) -> np.ndarray:
        """
        Reset all environments. Support warm start.
        
        Returns:
            states: Array of shape [n_envs, state_dim]
        """
        states = np.zeros((self.n_envs, self.state_dim))
        
        for i, env in enumerate(self.envs):
            states[i] = env.reset(
                n_initial_terms=n_initial_terms,
                initial_hamiltonian_terms=initial_hamiltonian_terms
            )
        
        self.global_step = 0
        return states
    
    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict]]:
        """
        Step all environments with batch GPU evaluation.
        
        Args:
            actions: Array of shape [n_envs] with action for each env
            
        Returns:
            states: Array [n_envs, state_dim]
            rewards: Array [n_envs]
            dones: Array [n_envs] (bool)
            infos: List of info dicts
        """
        states = np.zeros((self.n_envs, self.state_dim))
        rewards = np.zeros(self.n_envs)
        dones = np.zeros(self.n_envs, dtype=bool)
        infos = []
        
        # === Phase 1: Step all environments ===
        for i, (env, action) in enumerate(zip(self.envs, actions)):
            state, reward, done, info = env.step(int(action))
            states[i] = state
            rewards[i] = reward
            dones[i] = done
            infos.append(info)
        
        self.global_step += 1
        
        # === Phase 1.5: STATE ENTROPY - Reward novel topologies ===
        if self.state_entropy_active:
            for i, (env, info) in enumerate(zip(self.envs, infos)):
                coverage = info.get('coverage', 0)
                if coverage >= 1.0:
                    # Compute topology hash (frozenset of term tuples)
                    topology = frozenset(env.selected_terms)
                    
                    if topology not in self.visited_topologies:
                        # Novel 100%-coverage topology discovered!
                        self.visited_topologies.add(topology)
                        rewards[i] += self.novel_state_bonus
                        infos[i]['novel_topology'] = True
                        infos[i]['unique_topologies_seen'] = len(self.visited_topologies)
                        
                        # Log discovery (sparse logging)
                        if len(self.visited_topologies) % 10 == 0:
                            print(f"🔍 State Entropy: {len(self.visited_topologies)} unique topologies explored")
        
        # === Phase 2: Batch GPU audit for 100% coverage candidates ===
        if self.gpu_evaluator_fn is not None and self.global_step % self.gpu_audit_frequency == 0:
            rewards, infos = self._batch_gpu_audit(rewards, infos)
        
        return states, rewards, dones, infos
    
    def _batch_gpu_audit(self, rewards: np.ndarray, infos: List[Dict]) -> Tuple[np.ndarray, List[Dict]]:
        """
        Run GPU audit on environments with 100% coverage.
        
        Updates rewards and infos with actual gap ratios.
        """
        # Find candidates with 100% coverage
        candidates = []
        candidate_indices = []
        
        for i, (env, info) in enumerate(zip(self.envs, infos)):
            coverage = info.get('coverage', 0)
            if coverage >= 1.0:
                candidates.append({
                    'terms': list(env.selected_terms),
                    'couplings': env.current_couplings.copy()
                })
                candidate_indices.append(i)
        
        if not candidates:
            return rewards, infos
        
        # Batch GPU evaluation
        try:
            gap_ratios = self._batch_evaluate(candidates)
            
            # Update infos and potentially rewards
            for idx, gap_ratio in zip(candidate_indices, gap_ratios):
                if np.isfinite(gap_ratio):
                    infos[idx]['gap_ratio'] = gap_ratio
                    infos[idx]['gpu_verified'] = True
                    
                    # Log high-fidelity candidates
                    if gap_ratio > 0.50:
                        self._log_candidate(idx, gap_ratio, infos[idx])
                        
        except Exception as e:
            # GPU evaluation failed, keep heuristic values
            pass
        
        return rewards, infos
    
    def _batch_evaluate(self, candidates: List[Dict]) -> List[float]:
        """
        Evaluate batch of Hamiltonians on GPU.
        
        For now, this calls gpu_evaluator_fn sequentially.
        TODO: Implement true parallel diagonalization.
        """
        gap_ratios = []
        
        for candidate in candidates:
            try:
                gap_ratio = self.gpu_evaluator_fn(
                    candidate['terms'],
                    candidate['couplings'],
                    self.n_majoranas
                )
                gap_ratios.append(gap_ratio if np.isfinite(gap_ratio) else 0.38)
            except:
                gap_ratios.append(0.38)
        
        return gap_ratios
    
    def _log_candidate(self, env_idx: int, gap_ratio: float, info: Dict):
        """Log high-fidelity candidate for later analysis."""
        import datetime
        timestamp = datetime.datetime.now().isoformat()
        
        env = self.envs[env_idx]
        print(f"\n🎯 HIGH-FIDELITY CANDIDATE at {timestamp}")
        print(f"   Env {env_idx}: gap_ratio={gap_ratio:.4f}, "
              f"terms={len(env.selected_terms)}, "
              f"fidelity={info.get('fidelity', 0):.3f}")
    
    def get_best_hamiltonians(self) -> List[Dict]:
        """Get current Hamiltonian from each environment."""
        return [env.get_hamiltonian_data() for env in self.envs]
    
    @property
    def term_space_size(self) -> int:
        """Number of possible terms (same for all envs)."""
        return self.envs[0].term_space_size if self.envs else 0


# === Tests ===
def test_vectorized_env():
    """Test suite for VectorizedSYKEnvironment."""
    print("Testing VectorizedSYKEnvironment...")
    
    # Test 1: Initialization
    vec_env = VectorizedSYKEnvironment(n_envs=4, n_majoranas=24)
    assert len(vec_env.envs) == 4, "Wrong env count"
    print("  ✓ Initialization")
    
    # Test 2: Reset
    states = vec_env.reset()
    assert states.shape == (4, 10), f"Wrong state shape: {states.shape}"
    print("  ✓ Reset")
    
    # Test 3: Step
    actions = np.array([0, 1, 2, 3])
    states, rewards, dones, infos = vec_env.step(actions)
    assert states.shape == (4, 10), "Wrong state shape after step"
    assert len(rewards) == 4, "Wrong reward count"
    assert len(dones) == 4, "Wrong done count"
    assert len(infos) == 4, "Wrong info count"
    print("  ✓ Step")
    
    # Test 4: Multiple steps
    for _ in range(10):
        actions = np.random.randint(0, 100, size=4)
        states, rewards, dones, infos = vec_env.step(actions)
    assert states.shape == (4, 10), "State shape changed after multiple steps"
    print("  ✓ Multiple steps")
    
    print("All VectorizedSYKEnvironment tests passed! ✓")


if __name__ == "__main__":
    test_vectorized_env()
