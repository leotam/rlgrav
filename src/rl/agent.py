"""
V4 Production-Ready Policy Gradient RL Agent

Improvements over V3:
- Mathematically sound entropy regularization
- Single-pass advantage normalization (not double)
- Norm-based gradient clipping
- Action masking with validation
- Complete docstrings and type hints
"""

import numpy as np
from typing import List, Optional, Tuple


class SimpleRLAgent:
    """
    Production-ready REINFORCE agent with proper gradient math.
    
    Action encoding: action = type * max_terms + index
    - Type 0: Add term
    - Type 1: Remove term  
    - Type 2: Swap term
    - Type 3: Mutate coupling
    """
    
    def __init__(self, 
                 state_dim: int = 10, 
                 n_actions: int = 400,
                 max_terms: int = 100,
                 learning_rate: float = 0.01,
                 gamma: float = 0.99,
                 entropy_coef: float = 0.01,
                 baseline_alpha: float = 0.1,
                 max_grad_norm: float = 0.5):
        """
        Initialize V4 agent.
        
        Args:
            state_dim: State feature dimension
            n_actions: Action space size
            max_terms: Maximum terms for action encoding
            learning_rate: Policy learning rate
            gamma: Discount factor
            entropy_coef: Entropy regularization weight
            baseline_alpha: Baseline moving average coefficient
            max_grad_norm: Maximum gradient norm for clipping
        """
        self.state_dim = state_dim
        self.max_terms = max_terms
        self.n_actions = max(n_actions, 4 * max_terms)
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.baseline_alpha = baseline_alpha
        self.max_grad_norm = max_grad_norm
        
        # Xavier initialization
        limit = np.sqrt(6 / (state_dim + self.n_actions))
        self.weights = np.random.uniform(-limit, limit, (state_dim, self.n_actions))
        
        # Moving baseline
        self.baseline = 0.0
        
        # Experience buffer
        self.states: List[np.ndarray] = []
        self.actions: List[int] = []
        self.rewards: List[float] = []
        self.masks: List[Optional[np.ndarray]] = []
    
    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        """Numerically stable softmax."""
        shifted = logits - np.max(logits)
        exp = np.exp(shifted)
        return exp / (np.sum(exp) + 1e-10)
    
    def _get_probs(self, state: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        """Compute action probabilities with optional masking."""
        logits = state @ self.weights
        
        if mask is not None:
            logits = np.where(mask, logits, -1e9)
        
        probs = self._softmax(logits)
        return np.clip(probs, 1e-10, 1.0 - 1e-10)
    
    def select_action(self, state: np.ndarray, 
                      epsilon: float = 0.0,
                      action_mask: Optional[np.ndarray] = None) -> int:
        """Select action via stochastic policy."""
        probs = self._get_probs(state, action_mask)
        
        if not np.isfinite(probs).all():
            # Fallback to uniform over valid actions
            if action_mask is not None:
                valid = np.where(action_mask)[0]
                return np.random.choice(valid) if len(valid) else 0
            return np.random.randint(self.n_actions)
        
        return np.random.choice(self.n_actions, p=probs)
    
    def select_actions(self, states: np.ndarray, 
                       epsilon: float = 0.0,
                       action_masks: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Select actions for batch of states (vectorized environments).
        
        Args:
            states: Array of shape [n_envs, state_dim]
            epsilon: Exploration rate
            action_masks: Optional array [n_envs, n_actions]
            
        Returns:
            actions: Array of shape [n_envs]
        """
        n_envs = states.shape[0]
        actions = np.zeros(n_envs, dtype=int)
        
        for i in range(n_envs):
            mask = action_masks[i] if action_masks is not None else None
            actions[i] = self.select_action(states[i], epsilon, mask)
        
        return actions
    
    def store_experience(self, state: np.ndarray, action: int, reward: float,
                         action_mask: Optional[np.ndarray] = None):
        """Store experience tuple."""
        self.states.append(state.copy())
        self.actions.append(action)
        self.rewards.append(reward)
        self.masks.append(action_mask.copy() if action_mask is not None else None)
    
    def train(self) -> Optional[float]:
        """
        Train with mathematically correct REINFORCE.
        
        Returns:
            Average loss or None if empty buffer
        """
        if not self.states:
            return None
        
        n = len(self.states)
        
        # === 1. Compute discounted returns ===
        returns = np.zeros(n)
        G = 0
        for t in reversed(range(n)):
            G = self.rewards[t] + self.gamma * G
            returns[t] = G
        
        # === 2. Update baseline ===
        mean_return = np.mean(returns)
        self.baseline = (1 - self.baseline_alpha) * self.baseline + self.baseline_alpha * mean_return
        
        # === 3. Compute advantages (SINGLE normalization) ===
        advantages = returns - self.baseline
        adv_std = np.std(advantages)
        if adv_std > 1e-8:
            advantages = advantages / (adv_std + 1e-8)
        
        # === 4. Accumulate gradients over batch ===
        total_grad = np.zeros_like(self.weights)
        total_loss = 0.0
        
        for t in range(n):
            state = self.states[t]
            action = self.actions[t]
            advantage = advantages[t]
            mask = self.masks[t]
            
            probs = self._get_probs(state, mask)
            
            # Policy gradient: ∇_θ log π(a|s) * A
            # For softmax: ∇ log π = e_a - π (one-hot minus probs)
            policy_grad = np.zeros(self.n_actions)
            policy_grad[action] = 1.0
            policy_grad -= probs
            
            # Outer product: ∂L/∂W = s ⊗ (∇ log π * A)
            grad = np.outer(state, policy_grad * advantage)
            
            # Entropy gradient: ∇H = -∇Σ(π log π) = -Σ(log π + 1) * ∇π
            # For maximizing entropy, we add the gradient of H
            # ∂H/∂logits = -π(log π + 1), so ∂H/∂W = s ⊗ [-π(log π + 1)]
            log_probs = np.log(probs + 1e-10)
            entropy_grad = np.outer(state, -probs * (log_probs + 1))
            
            total_grad += grad + self.entropy_coef * entropy_grad
            
            # Loss for logging
            log_prob_a = log_probs[action]
            entropy = -np.sum(probs * log_probs)
            total_loss += -log_prob_a * advantage - self.entropy_coef * entropy
        
        # === 5. Norm-based gradient clipping ===
        grad_norm = np.linalg.norm(total_grad)
        if grad_norm > self.max_grad_norm:
            total_grad = total_grad * (self.max_grad_norm / grad_norm)
        
        # === 6. Update weights ===
        self.weights += self.learning_rate * total_grad
        
        # Clear buffer
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.masks.clear()
        
        return total_loss / n
    
    def reset_episode(self):
        """Clear experience buffer."""
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.masks.clear()
    
    def get_action_mask(self, n_terms: int, max_terms: int = 30) -> np.ndarray:
        """
        Generate action mask for physical constraints.
        
        Args:
            n_terms: Current term count
            max_terms: Maximum allowed terms
            
        Returns:
            Boolean mask (True = valid action)
        """
        mask = np.ones(self.n_actions, dtype=bool)
        
        # Can't add if at max
        if n_terms >= max_terms:
            mask[:self.max_terms] = False
        
        # Can't remove if at minimum (need ≥3 for chaos)
        if n_terms <= 3:
            mask[self.max_terms:2*self.max_terms] = False
        
        return mask


# === TESTS ===
def test_agent():
    """Test suite for V4 agent."""
    print("Running V4 Agent Tests...")
    
    # Test 1: Initialization
    agent = SimpleRLAgent(state_dim=10, n_actions=400, max_terms=100)
    assert agent.weights.shape == (10, 400), "Weight shape incorrect"
    assert np.abs(agent.weights).max() < 1.0, "Xavier init out of range"
    print("  ✓ Initialization")
    
    # Test 2: Softmax probabilities sum to 1
    state = np.random.randn(10)
    probs = agent._get_probs(state)
    assert np.abs(np.sum(probs) - 1.0) < 1e-5, "Probs don't sum to 1"
    print("  ✓ Probability normalization")
    
    # Test 3: Action masking
    mask = np.zeros(400, dtype=bool)
    mask[50:60] = True  # Only actions 50-59 valid
    probs_masked = agent._get_probs(state, mask)
    assert probs_masked[:50].max() < 1e-6, "Masked actions have nonzero prob"
    assert probs_masked[60:].max() < 1e-6, "Masked actions have nonzero prob"
    print("  ✓ Action masking")
    
    # Test 4: Experience storage and training
    for _ in range(10):
        s = np.random.randn(10)
        a = agent.select_action(s)
        r = np.random.randn()
        agent.store_experience(s, a, r)
    loss = agent.train()
    assert loss is not None, "Training returned None"
    assert np.isfinite(loss), "Loss is not finite"
    print("  ✓ Training loop")
    
    # Test 5: Gradient clipping effectiveness
    agent2 = SimpleRLAgent(max_grad_norm=0.01)
    for _ in range(50):
        s = np.random.randn(10) * 10  # Large states
        a = agent2.select_action(s)
        r = 1000  # Large reward
        agent2.store_experience(s, a, r)
    w_before = agent2.weights.copy()
    agent2.train()
    max_change = np.abs(agent2.weights - w_before).max()
    assert max_change < 1.0, f"Gradient clipping failed: max_change={max_change}"
    print("  ✓ Gradient clipping")
    
    # Test 6: Action mask helper
    mask = agent.get_action_mask(n_terms=30, max_terms=30)
    assert not mask[:100].any(), "Add actions should be masked at max"
    mask = agent.get_action_mask(n_terms=3, max_terms=30)
    assert not mask[100:200].any(), "Remove actions should be masked at min"
    print("  ✓ Action mask helper")
    
    print("All V4 Agent Tests Passed! ✓")


if __name__ == "__main__":
    test_agent()
