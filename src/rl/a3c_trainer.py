"""
A3C Trainer for Hardware-Aware SYK Optimization

Uses multiple worker processes with async gradient updates
to the global shared model. Each worker explores independently
and pushes discoveries immediately.
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from typing import Dict, Optional, Callable, List
import multiprocessing as mp
from multiprocessing import Process, Queue, Value
import time

from src.rl.environment import HardwareSYKEnvironment
from src.rl.a3c_agent import A3CAgent


def worker_process(
    worker_id: int,
    global_weights: dict,
    weight_lock: mp.Lock,
    result_queue: Queue,
    done_flag: Value,
    n_episodes: int,
    max_steps: int,
    n_majoranas: int,
    target_fidelity: float,
    target_gap_ratio: float,
    min_terms: int,
    lr_schedule: str,
    base_lr: float,
    gpu_evaluator_fn: Optional[Callable] = None
):
    """
    Independent worker process for A3C.
    
    Each worker:
    1. Copies global weights
    2. Runs episodes locally
    3. Computes gradients
    4. Pushes updates to global model
    """
    # Create local environment and agent
    env = HardwareSYKEnvironment(
        n_majoranas=n_majoranas,
        target_fidelity=target_fidelity,
        target_gap_ratio=target_gap_ratio,
        min_terms=min_terms,
        gpu_evaluator_fn=gpu_evaluator_fn
    )
    
    local_agent = A3CAgent(
        state_dim=10,
        n_actions=4 * min(env.term_space_size, 250),
        max_terms=min(env.term_space_size, 250),
        learning_rate=base_lr
    )
    
    best_reward = -np.inf
    best_hamiltonian = None
    episode_count = 0
    
    while not done_flag.value and episode_count < n_episodes:
        # Sync from global model
        with weight_lock:
            local_agent.set_weights(global_weights.copy())
        
        # Update learning rate
        progress = episode_count / n_episodes
        if lr_schedule == "warmup_decay":
            warmup_frac = 0.1
            if progress < warmup_frac:
                lr = base_lr * (progress / warmup_frac)
            else:
                decay_progress = (progress - warmup_frac) / (1 - warmup_frac)
                lr = base_lr * (0.1 + 0.9 * (1 - decay_progress))
        elif lr_schedule == "cosine":
            import math
            cycle_length = 0.2
            cycle_progress = (progress % cycle_length) / cycle_length
            lr = base_lr * 0.5 * (1 + math.cos(math.pi * cycle_progress))
        else:
            lr = base_lr
        local_agent.learning_rate = lr
        
        # Run episode
        state = env.reset(n_initial_terms=min_terms)
        episode_reward = 0
        epsilon = max(0.01, 0.5 * (1 - episode_count / n_episodes))
        
        for step in range(max_steps):
            action, value = local_agent.select_action(state, epsilon)
            next_state, reward, done, info = env.step(action)
            local_agent.store_experience(state, action, reward, value)
            episode_reward += reward
            state = next_state
            
            if done:
                break
        
        # Compute and apply gradients (to local, then push to global)
        grads, loss = local_agent.compute_gradients()
        
        if grads:
            # Push gradients to global model
            with weight_lock:
                # Get current global weights
                for key in grads:
                    global_weights[key] += local_agent.learning_rate * grads[key]
        
        local_agent.clear_buffer()
        
        # Track best
        if episode_reward > best_reward:
            best_reward = episode_reward
            final_info = env.history[-1] if env.history else info
            best_hamiltonian = {
                'terms': list(env.selected_terms),
                'couplings': env.current_couplings.copy(),
                'info': final_info,
                'n_majoranas': n_majoranas,
                'episode': episode_count,
                'worker_id': worker_id
            }
        
        # Report progress periodically
        if episode_count % 10 == 0:
            result_queue.put({
                'worker_id': worker_id,
                'episode': episode_count,
                'reward': episode_reward,
                'best_reward': best_reward,
                'coverage': info.get('coverage', 0),
                'terms': len(env.selected_terms)
            })
        
        episode_count += 1
    
    # Final report
    result_queue.put({
        'worker_id': worker_id,
        'final': True,
        'best_reward': best_reward,
        'best_hamiltonian': best_hamiltonian,
        'total_episodes': episode_count
    })


def train_a3c(
    n_workers: int = 8,
    n_episodes_per_worker: int = 100,
    max_steps: int = 50,
    n_majoranas: int = 24,
    target_fidelity: float = 0.30,
    target_gap_ratio: float = 0.53,
    min_terms: int = 12,
    save_dir: str = ".",
    gpu_evaluator_fn: Optional[Callable] = None,
    verbose: bool = True,
    lr_schedule: str = "constant",
    base_lr: float = 0.001
) -> Dict:
    """
    A3C training with async workers.
    
    Args:
        n_workers: Number of parallel worker processes
        n_episodes_per_worker: Episodes each worker runs
        max_steps: Max steps per episode
        n_majoranas: Majorana fermion count
        target_fidelity: Hardware fidelity target
        target_gap_ratio: Chaos threshold
        min_terms: Minimum terms for chaos
        save_dir: Directory to save results
        gpu_evaluator_fn: Optional GPU evaluator (not used in workers for safety)
        verbose: Print progress
        lr_schedule: Learning rate schedule
        base_lr: Base learning rate
        
    Returns:
        Dict with best Hamiltonian found
    """
    if verbose:
        print("=" * 60)
        print("A3C HARDWARE-AWARE SYK RL OPTIMIZER")
        print("=" * 60)
        print(f"N_Workers: {n_workers}")
        print(f"Episodes/Worker: {n_episodes_per_worker}")
        print(f"N_Majoranas: {n_majoranas}")
        print(f"LR Schedule: {lr_schedule} (base_lr={base_lr})")
    
    # Create shared global model
    # Using Manager for shared dict (simple but not fastest)
    manager = mp.Manager()
    
    # Initialize global agent for weights
    temp_env = HardwareSYKEnvironment(
        n_majoranas=n_majoranas,
        target_fidelity=target_fidelity,
        target_gap_ratio=target_gap_ratio,
        min_terms=min_terms
    )
    global_agent = A3CAgent(
        state_dim=10,
        n_actions=4 * min(temp_env.term_space_size, 250),
        max_terms=min(temp_env.term_space_size, 250),
        learning_rate=base_lr
    )
    
    global_weights = manager.dict(global_agent.get_weights())
    weight_lock = mp.Lock()
    result_queue = mp.Queue()
    done_flag = mp.Value('b', False)
    
    if verbose:
        print(f"\nStarting {n_workers} workers...")
    
    # Start workers
    workers = []
    for i in range(n_workers):
        p = Process(
            target=worker_process,
            args=(
                i, global_weights, weight_lock, result_queue, done_flag,
                n_episodes_per_worker, max_steps, n_majoranas,
                target_fidelity, target_gap_ratio, min_terms,
                lr_schedule, base_lr, None  # No GPU in workers
            )
        )
        p.start()
        workers.append(p)
    
    # Monitor progress
    best_hamiltonian = None
    best_reward = -np.inf
    episode_rewards = []
    workers_done = 0
    
    total_episodes = n_workers * n_episodes_per_worker
    if verbose:
        pbar = tqdm(total=total_episodes, desc="Training")
    
    while workers_done < n_workers:
        try:
            result = result_queue.get(timeout=1.0)
            
            if result.get('final'):
                workers_done += 1
                worker_best = result.get('best_hamiltonian')
                if worker_best and result['best_reward'] > best_reward:
                    best_reward = result['best_reward']
                    best_hamiltonian = worker_best
                    
                    # Save immediately
                    pkl_path = os.path.join(save_dir, 'rl_best_hamiltonian.pkl')
                    with open(pkl_path, 'wb') as f:
                        pickle.dump(best_hamiltonian, f)
                    
                    if verbose:
                        print(f"\n🎯 New best from worker {result['worker_id']}: {best_reward:.2f}")
            else:
                episode_rewards.append(result['reward'])
                if verbose:
                    pbar.update(10)
                    pbar.set_postfix({
                        'w': result['worker_id'],
                        'rew': f"{result['reward']:.2f}",
                        'best': f"{result['best_reward']:.2f}",
                        'cov': f"{result['coverage']:.0%}"
                    })
                    
        except:
            pass  # Queue timeout, continue
    
    # Wait for all workers
    for p in workers:
        p.join(timeout=5)
        if p.is_alive():
            p.terminate()
    
    if verbose:
        pbar.close()
    
    # Save results
    history_path = os.path.join(save_dir, 'rl_training_history.pkl')
    with open(history_path, 'wb') as f:
        pickle.dump({
            'episode_rewards': episode_rewards,
            'best_hamiltonian': best_hamiltonian
        }, f)
    
    if verbose:
        print(f"\nSaved to '{save_dir}/rl_best_hamiltonian.pkl'")
        print(f"Best reward: {best_reward:.2f}")
    
    # Plot
    _plot_training_curve(episode_rewards, os.path.join(save_dir, 'rl_training_curve.png'), verbose)
    
    return {
        'best_hamiltonian': best_hamiltonian,
        'episode_rewards': episode_rewards,
        'best_reward': best_reward
    }


def _plot_training_curve(episode_rewards: list, save_path: str, verbose: bool = True):
    """Generate training curve plot."""
    if not episode_rewards:
        return
    
    plt.figure(figsize=(10, 6))
    plt.plot(episode_rewards, alpha=0.3, label='Raw')
    
    window = min(20, len(episode_rewards) // 5) if len(episode_rewards) > 5 else 1
    if window > 1:
        smoothed = np.convolve(episode_rewards, np.ones(window)/window, mode='valid')
        plt.plot(range(window-1, len(episode_rewards)), smoothed, label=f'Smoothed (w={window})')
    
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title('A3C Training Progress')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    
    if verbose:
        print(f"Saved '{save_path}'")


# === Tests ===
def test_a3c_trainer():
    """Quick integration test (minimal workers/episodes)."""
    print("Testing A3C Trainer...")
    
    result = train_a3c(
        n_workers=2,
        n_episodes_per_worker=5,
        max_steps=10,
        n_majoranas=24,
        verbose=False,
        save_dir='/tmp'
    )
    
    assert 'best_hamiltonian' in result, "Missing best_hamiltonian"
    assert 'episode_rewards' in result, "Missing episode_rewards"
    
    print("A3C Trainer test passed! ✓")


if __name__ == "__main__":
    test_a3c_trainer()
