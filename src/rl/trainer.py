"""
RL Training Loop for Hardware-Aware SYK Optimization

Trains an RL agent to find SYK Hamiltonians that are both
chaotic (high gap ratio) and hardware-compatible (high fidelity).
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from typing import Dict, Optional, Callable

from src.rl.environment import HardwareSYKEnvironment
from src.rl.agent import SimpleRLAgent


def train_rl_optimizer(
    n_episodes: int = 100,
    max_steps: int = 50,
    n_majoranas: int = 24,
    target_fidelity: float = 0.90,
    target_gap_ratio: float = 0.53,
    save_dir: str = ".",
    gpu_evaluator_fn: Optional[Callable] = None,
    verbose: bool = True,
    lr_schedule: str = "constant",
    base_lr: float = 0.01
) -> Dict:
    """
    Main training loop for RL optimizer.
    
    Args:
        n_episodes: Number of training episodes
        max_steps: Maximum steps per episode
        n_majoranas: Number of Majorana fermions
        target_fidelity: Hardware fidelity target
        target_gap_ratio: Chaos threshold (GOE ~0.53)
        save_dir: Directory to save results
        gpu_evaluator_fn: Optional GPU chaos evaluator
        verbose: Print progress
        
    Returns:
        Dictionary with best Hamiltonian found
    """
    if verbose:
        print("=" * 60)
        print("HARDWARE-AWARE SYK RL OPTIMIZER")
        print("=" * 60)
        print(f"N_Majoranas: {n_majoranas}")
        print(f"Target Fidelity: {target_fidelity}")
        print(f"Target Gap Ratio: {target_gap_ratio}")
    
    # Initialize environment
    env = HardwareSYKEnvironment(
        n_majoranas=n_majoranas,
        target_fidelity=target_fidelity,
        target_gap_ratio=target_gap_ratio,
        gpu_evaluator_fn=gpu_evaluator_fn
    )
    
    if verbose:
        print(f"Term space: {env.term_space_size} possible 4-body terms")
    
    # Initialize agent with proper action space for term count
    max_terms = min(env.term_space_size, 250)  # Cap for reasonable weight matrix size
    agent = SimpleRLAgent(
        state_dim=10, 
        n_actions=4 * max_terms,  # 4 action types × max_terms
        max_terms=max_terms,
        learning_rate=base_lr
    )
    
    # LR schedule setup
    if verbose and lr_schedule != "constant":
        print(f"LR Schedule: {lr_schedule} (base_lr={base_lr})")
    
    def get_lr(episode: int) -> float:
        """Compute learning rate based on schedule."""
        progress = episode / n_episodes
        if lr_schedule == "constant":
            return base_lr
        elif lr_schedule == "warmup_decay":
            # Warmup for 10% of training, then decay
            warmup_frac = 0.1
            if progress < warmup_frac:
                return base_lr * (progress / warmup_frac)
            else:
                # Decay to 10% of base LR
                decay_progress = (progress - warmup_frac) / (1 - warmup_frac)
                return base_lr * (0.1 + 0.9 * (1 - decay_progress))
        elif lr_schedule == "cosine":
            # Cosine annealing with warm restarts every 20% of training
            import math
            cycle_length = 0.2
            cycle_progress = (progress % cycle_length) / cycle_length
            return base_lr * 0.5 * (1 + math.cos(math.pi * cycle_progress))
        else:
            return base_lr
    
    # Tracking
    episode_rewards = []
    episode_fidelities = []  # Track fidelity per episode
    best_hamiltonian = None
    best_reward = -np.inf
    
    if verbose:
        print(f"\nTraining for {n_episodes} episodes...")
        pbar = tqdm(range(n_episodes), desc="Training")
    else:
        pbar = range(n_episodes)
    
    for episode in pbar:
        # Update learning rate based on schedule
        current_lr = get_lr(episode)
        agent.learning_rate = current_lr
        
        state = env.reset(n_initial_terms=5)
        episode_reward = 0
        epsilon = max(0.01, 0.5 * (1 - episode / n_episodes))
        
        for step in range(max_steps):
            action = agent.select_action(state, epsilon=epsilon)
            next_state, reward, done, info = env.step(action)
            agent.store_experience(state, action, reward)
            episode_reward += reward
            state = next_state
            
            if done:
                break
        
        # Train agent
        agent.train()
        episode_rewards.append(episode_reward)
        
        # Track fidelity
        final_info = env.history[-1] if env.history else info
        episode_fidelities.append(final_info.get('fidelity', 0))
        
        # Track best and SAVE IMMEDIATELY on improvement
        if episode_reward > best_reward:
            best_reward = episode_reward
            best_hamiltonian = {
                'terms': list(env.selected_terms),
                'couplings': env.current_couplings.copy(),
                'info': final_info,
                'n_majoranas': n_majoranas,
                'episode': episode
            }
            
            # IMMEDIATE CHECKPOINT SAVE on best improvement
            os.makedirs(save_dir, exist_ok=True)
            checkpoint_path = os.path.join(save_dir, 'rl_best_hamiltonian.pkl')
            with open(checkpoint_path, 'wb') as f:
                pickle.dump(best_hamiltonian, f)
        
        # Periodic checkpoint every 50 episodes
        if episode > 0 and episode % 50 == 0:
            os.makedirs(save_dir, exist_ok=True)
            periodic_path = os.path.join(save_dir, f'checkpoint_ep{episode}.pkl')
            if best_hamiltonian is not None:
                with open(periodic_path, 'wb') as f:
                    pickle.dump({
                        'best_hamiltonian': best_hamiltonian,
                        'episode': episode,
                        'best_reward': best_reward
                    }, f)
        
        # Update progress
        if verbose and hasattr(pbar, 'set_postfix'):
            pbar.set_postfix({
                'reward': f'{episode_reward:.2f}',
                'best': f'{best_reward:.2f}',
                'terms': len(env.selected_terms),
                'fidelity': f"{final_info.get('fidelity', 0):.3f}"
            })
    
    if verbose:
        if hasattr(pbar, 'close'):
            pbar.close()
    
        # Final report
        print("\n" + "=" * 60)
        print("TRAINING COMPLETE")
        print("=" * 60)
        print(f"\nBest Hamiltonian Found:")
        print(f"  Reward: {best_reward:.3f}")
        print(f"  Terms: {len(best_hamiltonian['terms'])}")
        print(f"  Fidelity: {best_hamiltonian['info'].get('fidelity', 0):.4f}")
        print(f"  Gap Ratio: {best_hamiltonian['info'].get('gap_ratio', 0):.4f}")
        print(f"  Depth: {best_hamiltonian['info'].get('depth', 0)}")
    
    # Save results
    os.makedirs(save_dir, exist_ok=True)
    
    pkl_path = os.path.join(save_dir, 'rl_best_hamiltonian.pkl')
    with open(pkl_path, 'wb') as f:
        pickle.dump(best_hamiltonian, f)
    
    # Save full history for analysis
    history_path = os.path.join(save_dir, 'rl_training_history.pkl')
    with open(history_path, 'wb') as f:
        pickle.dump({
            'rewards': episode_rewards,
            'fidelities': episode_fidelities,
            'best_hamiltonian': best_hamiltonian
        }, f)
    
    if verbose:
        print(f"\nSaved to '{pkl_path}'")
        print(f"Saved history to '{history_path}'")
    
    # Plot training curve
    fig_path = os.path.join(save_dir, 'rl_training_curve.png')
    _plot_training_curve(episode_rewards, fig_path, verbose)
    
    # Plot fidelity history
    fidelity_fig_path = os.path.join(save_dir, 'rl_fidelity_curve.png')
    _plot_fidelity_curve(episode_fidelities, fidelity_fig_path, verbose)
    
    return best_hamiltonian


def _plot_training_curve(episode_rewards: list, save_path: str, verbose: bool = True):
    """Generate training curve plot."""
    plt.figure(figsize=(10, 6))
    
    window = min(10, len(episode_rewards) // 5 + 1)
    if len(episode_rewards) > window:
        smoothed = np.convolve(
            episode_rewards, 
            np.ones(window) / window, 
            mode='valid'
        )
    else:
        smoothed = episode_rewards
    
    plt.plot(episode_rewards, alpha=0.3, color='blue', label='Raw')
    
    if len(smoothed) > 0:
        plt.plot(
            range(window - 1, window - 1 + len(smoothed)), 
            smoothed,
            color='blue', 
            linewidth=2, 
            label='Smoothed'
        )
    
    plt.axhline(0, color='red', linestyle='--', alpha=0.5, label='Baseline')
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Reward', fontsize=12)
    plt.title('RL Training Progress', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    
    if verbose:
        print(f"Saved '{save_path}'")


def _plot_fidelity_curve(fidelities: list, save_path: str, verbose: bool = True):
    """Generate fidelity vs training step plot."""
    plt.figure(figsize=(10, 6))
    
    window = min(20, len(fidelities) // 5 + 1)
    if len(fidelities) > window:
        smoothed = np.convolve(
            fidelities,
            np.ones(window) / window,
            mode='valid'
        )
    else:
        smoothed = fidelities
    
    plt.plot(fidelities, alpha=0.3, color='#1976D2', label='Raw Fidelity')
    
    if len(smoothed) > 0:
        plt.plot(
            range(window - 1, window - 1 + len(smoothed)),
            smoothed,
            color='#1976D2',
            linewidth=2,
            label='Smoothed (20-ep)'
        )
    
    # Target line
    plt.axhline(0.90, color='#388E3C', linestyle='--', linewidth=2, 
                alpha=0.8, label='Target (0.90)')
    
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Hardware Fidelity', fontsize=12)
    plt.title('Fidelity vs. Training Step', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right')
    plt.grid(alpha=0.3)
    plt.ylim(0.5, 1.0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    
    if verbose:
        print(f"Saved '{save_path}'")


def evaluate_hamiltonian(hamiltonian: Dict, gpu_evaluator_fn: Callable = None) -> Dict:
    """
    Evaluate a trained Hamiltonian with accurate GPU chaos metrics.
    
    Args:
        hamiltonian: Dictionary with 'terms', 'couplings', 'n_majoranas'
        gpu_evaluator_fn: Function to compute accurate gap ratio
        
    Returns:
        Updated metrics dictionary
    """
    from src.rl.hardware import estimate_hardware_cost
    
    terms = hamiltonian['terms']
    couplings = hamiltonian['couplings']
    n_maj = hamiltonian['n_majoranas']
    n_qubits = n_maj // 2
    
    # Hardware metrics
    hw_metrics = estimate_hardware_cost(terms, n_qubits)
    
    # GPU chaos evaluation
    if gpu_evaluator_fn is not None:
        gap_ratio = gpu_evaluator_fn(terms, couplings, n_maj)
    else:
        gap_ratio = hamiltonian.get('info', {}).get('gap_ratio', None)
    
    return {
        **hw_metrics,
        'gap_ratio': gap_ratio,
        'n_terms': len(terms)
    }
