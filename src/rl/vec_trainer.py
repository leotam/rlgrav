"""
Vectorized RL Training Loop for Hardware-Aware SYK Optimization

Trains an RL agent using N parallel environments for maximum
throughput and GPU utilization.
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from typing import Dict, Optional, Callable

from src.rl.vec_environment import VectorizedSYKEnvironment
from src.rl.agent import SimpleRLAgent


def train_vectorized(
    n_envs: int = 8,
    n_episodes: int = 500,
    max_steps: int = 50,
    n_majoranas: int = 24,
    target_fidelity: float = 0.30,
    target_gap_ratio: float = 0.53,
    min_terms: int = 12,
    save_dir: str = ".",
    gpu_evaluator_fn: Optional[Callable] = None,
    verbose: bool = True,
    lr_schedule: str = "constant",
    base_lr: float = 0.01,
    initial_hamiltonian_terms: Optional[list] = None
) -> Dict:
    """
    Vectorized training loop with N parallel environments.
    
    Args:
        n_envs: Number of parallel environments
        n_episodes: Number of training episodes
        max_steps: Maximum steps per episode
        n_majoranas: Number of Majorana fermions
        target_fidelity: Hardware fidelity target
        target_gap_ratio: Chaos threshold (GOE ~0.53)
        min_terms: Minimum terms for chaos
        save_dir: Directory to save results
        gpu_evaluator_fn: GPU evaluator for batch auditing
        verbose: Print progress
        lr_schedule: Learning rate schedule
        base_lr: Base learning rate
        
    Returns:
        Dictionary with best Hamiltonian found
    """
    if verbose:
        print("=" * 60)
        print("VECTORIZED HARDWARE-AWARE SYK RL OPTIMIZER")
        print("=" * 60)
        print(f"N_Envs: {n_envs}")
        print(f"N_Majoranas: {n_majoranas}")
        print(f"Target Fidelity: {target_fidelity}")
        print(f"Target Gap Ratio: {target_gap_ratio}")
    
    # Initialize vectorized environment
    vec_env = VectorizedSYKEnvironment(
        n_envs=n_envs,
        n_majoranas=n_majoranas,
        target_fidelity=target_fidelity,
        target_gap_ratio=target_gap_ratio,
        min_terms=min_terms,
        gpu_evaluator_fn=gpu_evaluator_fn
    )
    
    if verbose:
        print(f"Term space: {vec_env.term_space_size} possible 4-body terms")
        print(f"LR Schedule: {lr_schedule} (base_lr={base_lr})")
    
    # Initialize agent
    max_terms = min(vec_env.term_space_size, 250)
    agent = SimpleRLAgent(
        state_dim=10,
        n_actions=4 * max_terms,
        max_terms=max_terms,
        learning_rate=base_lr
    )
    
    # Learning rate schedule
    def get_lr(episode: int) -> float:
        progress = episode / n_episodes
        if lr_schedule == "constant":
            return base_lr
        elif lr_schedule == "warmup_decay":
            warmup_frac = 0.1
            if progress < warmup_frac:
                return base_lr * (progress / warmup_frac)
            else:
                decay_progress = (progress - warmup_frac) / (1 - warmup_frac)
                return base_lr * (0.1 + 0.9 * (1 - decay_progress))
        elif lr_schedule == "cosine":
            import math
            cycle_length = 0.2
            cycle_progress = (progress % cycle_length) / cycle_length
            return base_lr * 0.5 * (1 + math.cos(math.pi * cycle_progress))
        return base_lr
    
    # Tracking
    episode_rewards = []
    best_hamiltonian = None
    best_reward = -np.inf
    
    if verbose:
        print(f"\nTraining for {n_episodes} episodes with {n_envs} parallel envs...")
        pbar = tqdm(range(n_episodes), desc="Training")
    else:
        pbar = range(n_episodes)
    
    for episode in pbar:
        # Update learning rate
        current_lr = get_lr(episode)
        agent.learning_rate = current_lr
        
        # Reset all environments
        states = vec_env.reset(
            n_initial_terms=min_terms,
            initial_hamiltonian_terms=initial_hamiltonian_terms
        )
        
        # Vectorized episode
        episode_total_rewards = np.zeros(n_envs)
        epsilon = max(0.01, 0.5 * (1 - episode / n_episodes))
        done_mask = np.zeros(n_envs, dtype=bool)
        
        for step in range(max_steps):
            # Select actions for all envs
            actions = agent.select_actions(states, epsilon)
            
            # Step all envs
            next_states, rewards, dones, infos = vec_env.step(actions)
            
            # Store experience from all active envs
            for i in range(n_envs):
                if not done_mask[i]:
                    agent.store_experience(states[i], actions[i], rewards[i])
                    episode_total_rewards[i] += rewards[i]
            
            # Update done mask
            done_mask = done_mask | dones
            states = next_states
            
            # Early exit if all envs done
            if done_mask.all():
                break
        
        # Train agent on combined experience from all envs
        agent.train()
        
        # Track mean reward across envs
        mean_episode_reward = np.mean(episode_total_rewards)
        episode_rewards.append(mean_episode_reward)
        
        # Track best across all envs
        best_env_idx = np.argmax(episode_total_rewards)
        if episode_total_rewards[best_env_idx] > best_reward:
            best_reward = episode_total_rewards[best_env_idx]
            
            # Get Hamiltonian from best env
            env = vec_env.envs[best_env_idx]
            final_info = env.history[-1] if env.history else infos[best_env_idx]
            
            best_hamiltonian = {
                'terms': list(env.selected_terms),
                'couplings': env.current_couplings.copy(),
                'info': final_info,
                'n_majoranas': n_majoranas,
                'episode': episode,
                'env_idx': best_env_idx
            }
            
            # Save immediately
            pkl_path = os.path.join(save_dir, 'rl_best_hamiltonian.pkl')
            with open(pkl_path, 'wb') as f:
                pickle.dump(best_hamiltonian, f)
        
        # Save checkpoints
        if episode > 0 and episode % 50 == 0:
            checkpoint_path = os.path.join(save_dir, f'checkpoint_ep{episode}.pkl')
            with open(checkpoint_path, 'wb') as f:
                pickle.dump(best_hamiltonian, f)
        
        # Update progress bar
        if verbose and hasattr(pbar, 'set_postfix'):
            final_info = infos[best_env_idx] if infos else {}
            pbar.set_postfix({
                'reward': f'{mean_episode_reward:.2f}',
                'best': f'{best_reward:.2f}',
                'terms': len(vec_env.envs[best_env_idx].selected_terms),
                'cov': f"{final_info.get('coverage', 0):.0%}"
            })
    
    # Save final results
    history_path = os.path.join(save_dir, 'rl_training_history.pkl')
    with open(history_path, 'wb') as f:
        pickle.dump({
            'episode_rewards': episode_rewards,
            'best_hamiltonian': best_hamiltonian
        }, f)
    
    if verbose:
        print(f"\nSaved to '{save_dir}/rl_best_hamiltonian.pkl'")
        print(f"Saved history to '{history_path}'")
    
    # Plot training curve
    _plot_training_curve(episode_rewards, os.path.join(save_dir, 'rl_training_curve.png'), verbose)
    
    return {
        'best_hamiltonian': best_hamiltonian,
        'episode_rewards': episode_rewards
    }


def _plot_training_curve(episode_rewards: list, save_path: str, verbose: bool = True):
    """Generate training curve plot."""
    if not episode_rewards:
        return
    
    plt.figure(figsize=(10, 6))
    plt.plot(episode_rewards, alpha=0.3, label='Raw')
    
    # Smoothed curve
    window = min(20, len(episode_rewards) // 5) if len(episode_rewards) > 5 else 1
    if window > 1:
        smoothed = np.convolve(episode_rewards, np.ones(window)/window, mode='valid')
        plt.plot(range(window-1, len(episode_rewards)), smoothed, label=f'Smoothed (w={window})')
    
    plt.xlabel('Episode')
    plt.ylabel('Mean Reward (across envs)')
    plt.title('Vectorized Training Progress')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    
    if verbose:
        print(f"Saved '{save_path}'")


# === Tests ===
def test_vectorized_trainer():
    """Quick integration test."""
    print("Testing vectorized trainer...")
    
    result = train_vectorized(
        n_envs=2,
        n_episodes=5,
        max_steps=10,
        n_majoranas=24,
        verbose=False,
        save_dir='/tmp'
    )
    
    assert 'best_hamiltonian' in result, "Missing best_hamiltonian"
    assert 'episode_rewards' in result, "Missing episode_rewards"
    assert len(result['episode_rewards']) == 5, "Wrong episode count"
    
    print("Vectorized trainer test passed! ✓")


if __name__ == "__main__":
    test_vectorized_trainer()
