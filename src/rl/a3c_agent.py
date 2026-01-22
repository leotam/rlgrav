"""
A3C (Asynchronous Advantage Actor-Critic) Agent for SYK Optimization

Key differences from SimpleRLAgent:
1. Actor-Critic architecture (policy + value heads)
2. Advantage estimation: A(s,a) = R - V(s)
3. Designed for async updates from multiple workers
"""

import numpy as np
from typing import List, Optional, Tuple
import threading


class A3CAgent:
    """
    Actor-Critic agent for A3C training.
    
    Architecture:
    - Shared backbone: state → hidden features
    - Policy head: hidden → action probabilities
    - Value head: hidden → state value V(s)
    """
    
    def __init__(self,
                 state_dim: int = 10,
                 hidden_dim: int = 64,
                 n_actions: int = 400,
                 max_terms: int = 100,
                 learning_rate: float = 0.001,
                 gamma: float = 0.99,
                 entropy_coef: float = 0.01,
                 value_coef: float = 0.5,
                 max_grad_norm: float = 0.5):
        """
        Initialize A3C agent.
        
        Args:
            state_dim: State feature dimension
            hidden_dim: Hidden layer dimension
            n_actions: Action space size
            max_terms: Maximum terms for action encoding
            learning_rate: Learning rate
            gamma: Discount factor
            entropy_coef: Entropy regularization weight
            value_coef: Value loss weight
            max_grad_norm: Max gradient norm for clipping
        """
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.n_actions = max(n_actions, 4 * max_terms)
        self.max_terms = max_terms
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        
        # === Network weights ===
        # Backbone: state → hidden
        limit1 = np.sqrt(6 / (state_dim + hidden_dim))
        self.W1 = np.random.uniform(-limit1, limit1, (state_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        
        # Policy head: hidden → actions
        limit2 = np.sqrt(6 / (hidden_dim + self.n_actions))
        self.W_policy = np.random.uniform(-limit2, limit2, (hidden_dim, self.n_actions))
        self.b_policy = np.zeros(self.n_actions)
        
        # Value head: hidden → scalar
        limit3 = np.sqrt(6 / (hidden_dim + 1))
        self.W_value = np.random.uniform(-limit3, limit3, (hidden_dim, 1))
        self.b_value = np.zeros(1)
        
        # Thread lock for async updates
        self.lock = threading.Lock()
        
        # Experience buffer (per-worker)
        self.states: List[np.ndarray] = []
        self.actions: List[int] = []
        self.rewards: List[float] = []
        self.values: List[float] = []
    
    def _relu(self, x: np.ndarray) -> np.ndarray:
        """ReLU activation."""
        return np.maximum(0, x)
    
    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        """Numerically stable softmax."""
        shifted = logits - np.max(logits)
        exp = np.exp(shifted)
        return exp / (np.sum(exp) + 1e-10)
    
    def forward(self, state: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Forward pass: compute policy and value.
        
        Returns:
            probs: Action probabilities
            value: State value V(s)
        """
        # Backbone
        hidden = self._relu(state @ self.W1 + self.b1)
        
        # Policy head
        logits = hidden @ self.W_policy + self.b_policy
        probs = self._softmax(logits)
        probs = np.clip(probs, 1e-10, 1.0 - 1e-10)
        
        # Value head
        value = float((hidden @ self.W_value + self.b_value)[0])
        
        return probs, value
    
    def select_action(self, state: np.ndarray, 
                      epsilon: float = 0.0,
                      action_mask: Optional[np.ndarray] = None) -> Tuple[int, float]:
        """
        Select action and return value estimate.
        
        Returns:
            action: Selected action
            value: V(s) estimate
        """
        probs, value = self.forward(state)
        
        # Apply mask if provided
        if action_mask is not None:
            probs = np.where(action_mask, probs, 1e-10)
        
        # Ensure probabilities are valid and sum to 1
        probs = np.clip(probs, 1e-10, 1.0)
        probs = probs / probs.sum()  # Renormalize
        
        if not np.isfinite(probs).all() or np.abs(probs.sum() - 1.0) > 1e-5:
            # Fallback to uniform
            if action_mask is not None:
                valid = np.where(action_mask)[0]
                return (np.random.choice(valid) if len(valid) else 0, value)
            return np.random.randint(self.n_actions), value
        
        action = np.random.choice(self.n_actions, p=probs)
        return action, value
    
    def store_experience(self, state: np.ndarray, action: int, 
                         reward: float, value: float):
        """Store experience tuple with value estimate."""
        self.states.append(state.copy())
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
    
    def compute_advantages(self, bootstrap_value: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute returns and advantages using GAE.
        
        Args:
            bootstrap_value: V(s_terminal) for incomplete episodes
            
        Returns:
            returns: Discounted returns
            advantages: A(s,a) = R - V(s)
        """
        n = len(self.rewards)
        returns = np.zeros(n)
        advantages = np.zeros(n)
        
        # Compute returns (backward pass)
        R = bootstrap_value
        for t in reversed(range(n)):
            R = self.rewards[t] + self.gamma * R
            returns[t] = R
            advantages[t] = R - self.values[t]
        
        # Normalize advantages
        adv_std = np.std(advantages)
        if adv_std > 1e-8:
            advantages = (advantages - np.mean(advantages)) / adv_std
        
        return returns, advantages
    
    def compute_gradients(self) -> Tuple[dict, float]:
        """
        Compute gradients for policy and value losses.
        
        Returns:
            gradients: Dict of gradient arrays
            total_loss: Combined loss value
        """
        if not self.states:
            return {}, 0.0
        
        returns, advantages = self.compute_advantages()
        n = len(self.states)
        
        # Initialize gradients
        grads = {
            'W1': np.zeros_like(self.W1),
            'b1': np.zeros_like(self.b1),
            'W_policy': np.zeros_like(self.W_policy),
            'b_policy': np.zeros_like(self.b_policy),
            'W_value': np.zeros_like(self.W_value),
            'b_value': np.zeros_like(self.b_value),
        }
        
        total_loss = 0.0
        
        for t in range(n):
            state = self.states[t]
            action = self.actions[t]
            advantage = advantages[t]
            target_value = returns[t]
            
            # Forward pass
            hidden = self._relu(state @ self.W1 + self.b1)
            probs, value = self.forward(state)
            
            # === Policy gradient ===
            policy_grad = np.zeros(self.n_actions)
            policy_grad[action] = 1.0
            policy_grad -= probs
            
            # dL/dW_policy = hidden^T @ (policy_grad * advantage)
            grads['W_policy'] += np.outer(hidden, policy_grad * advantage)
            grads['b_policy'] += policy_grad * advantage
            
            # === Value gradient ===
            value_error = value - target_value
            grads['W_value'] += self.value_coef * np.outer(hidden, value_error)
            grads['b_value'] += self.value_coef * value_error
            
            # === Entropy gradient (maximize entropy) ===
            log_probs = np.log(probs + 1e-10)
            entropy_grad = -probs * (log_probs + 1)
            grads['W_policy'] += self.entropy_coef * np.outer(hidden, entropy_grad)
            grads['b_policy'] += self.entropy_coef * entropy_grad
            
            # === Backbone gradient (chain rule) ===
            # d_hidden from policy and value heads
            d_hidden = (policy_grad * advantage) @ self.W_policy.T
            d_hidden += self.value_coef * value_error * self.W_value.flatten()
            d_hidden += self.entropy_coef * entropy_grad @ self.W_policy.T
            
            # ReLU derivative
            d_hidden = d_hidden * (hidden > 0)
            
            grads['W1'] += np.outer(state, d_hidden)
            grads['b1'] += d_hidden
            
            # Loss for logging
            log_prob_a = log_probs[action]
            entropy = -np.sum(probs * log_probs)
            total_loss += -log_prob_a * advantage + self.value_coef * value_error**2 - self.entropy_coef * entropy
        
        return grads, total_loss / n
    
    def apply_gradients(self, gradients: dict):
        """Apply gradients with thread safety."""
        # Gradient clipping
        total_norm = sum(np.linalg.norm(g)**2 for g in gradients.values())**0.5
        clip_coef = self.max_grad_norm / (total_norm + 1e-6)
        if clip_coef < 1:
            gradients = {k: v * clip_coef for k, v in gradients.items()}
        
        with self.lock:
            self.W1 += self.learning_rate * gradients['W1']
            self.b1 += self.learning_rate * gradients['b1']
            self.W_policy += self.learning_rate * gradients['W_policy']
            self.b_policy += self.learning_rate * gradients['b_policy']
            self.W_value += self.learning_rate * gradients['W_value']
            self.b_value += self.learning_rate * gradients['b_value']
    
    def train(self) -> float:
        """Compute and apply gradients, return loss."""
        grads, loss = self.compute_gradients()
        if grads:
            self.apply_gradients(grads)
        self.clear_buffer()
        return loss
    
    def clear_buffer(self):
        """Clear experience buffer."""
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.values.clear()
    
    def get_weights(self) -> dict:
        """Get copy of all weights."""
        with self.lock:
            return {
                'W1': self.W1.copy(),
                'b1': self.b1.copy(),
                'W_policy': self.W_policy.copy(),
                'b_policy': self.b_policy.copy(),
                'W_value': self.W_value.copy(),
                'b_value': self.b_value.copy(),
            }
    
    def set_weights(self, weights: dict):
        """Set weights from dict."""
        with self.lock:
            self.W1 = weights['W1'].copy()
            self.b1 = weights['b1'].copy()
            self.W_policy = weights['W_policy'].copy()
            self.b_policy = weights['b_policy'].copy()
            self.W_value = weights['W_value'].copy()
            self.b_value = weights['b_value'].copy()


# === Tests ===
def test_a3c_agent():
    """Test suite for A3C agent."""
    print("Testing A3C Agent...")
    
    # Test 1: Initialization
    agent = A3CAgent(state_dim=10, n_actions=400, max_terms=100)
    assert agent.W1.shape == (10, 64), "Wrong W1 shape"
    assert agent.W_policy.shape == (64, 400), "Wrong policy weight shape"
    assert agent.W_value.shape == (64, 1), "Wrong value weight shape"
    print("  ✓ Initialization")
    
    # Test 2: Forward pass
    state = np.random.randn(10)
    probs, value = agent.forward(state)
    assert np.abs(probs.sum() - 1.0) < 1e-5, "Probs don't sum to 1"
    assert np.isfinite(value), "Value not finite"
    print("  ✓ Forward pass")
    
    # Test 3: Action selection
    action, value = agent.select_action(state)
    assert 0 <= action < 400, "Action out of range"
    print("  ✓ Action selection")
    
    # Test 4: Experience storage and training
    for _ in range(10):
        s = np.random.randn(10)
        a, v = agent.select_action(s)
        r = np.random.randn()
        agent.store_experience(s, a, r, v)
    
    loss = agent.train()
    assert np.isfinite(loss), "Loss not finite"
    print("  ✓ Training")
    
    # Test 5: Weight get/set
    weights = agent.get_weights()
    agent2 = A3CAgent(state_dim=10, n_actions=400)
    agent2.set_weights(weights)
    assert np.allclose(agent.W1, agent2.W1), "Weight copy failed"
    print("  ✓ Weight get/set")
    
    print("All A3C Agent tests passed! ✓")


if __name__ == "__main__":
    test_a3c_agent()
