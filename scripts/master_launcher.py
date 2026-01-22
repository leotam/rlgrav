#!/usr/bin/env python
"""
Master Launcher for Systematic Ablation Study

Runs a grid of experiments varying N, M, and RL strategy.
Logs research questions and ensures reproducibility.
"""

import os
import sys
import argparse
import subprocess
import time
import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict

# =============================================================================
# PUBLICATION-GRADE EXPERIMENTAL MATRIX (11 RUNS)
# =============================================================================
# Tier 1: Controls - Prove the code works
# Tier 2: Threshold - Map the chaos phase transition
# Tier 3: Ablation - Prove RL/State Entropy is necessary
# =============================================================================

EXPERIMENT_GRID = [
    # =========================================================================
    # TIER 1: CONTROLS (Prove the code works)
    # =========================================================================
    {
        "name": "control_N14_M5",
        "tier": 1,
        "n_majoranas": 14,
        "min_terms": 5,
        "lr_schedule": "warmup_decay",
        "state_entropy": True,
        "research_question": "CONTROL: Can RL find chaos in small N=14 system? (Should be easy)"
    },
    {
        "name": "control_N24_M24_dense",
        "tier": 1,
        "n_majoranas": 24,
        "min_terms": 24,
        "lr_schedule": "constant",
        "state_entropy": False,
        "research_question": "CONTROL: Does dense M=24 guarantee GOE? (Negative control for sparsity)"
    },
    
    # =========================================================================
    # TIER 2: THRESHOLD SWEEP (Map the chaos transition)
    # =========================================================================
    {
        "name": "threshold_N24_M12",
        "tier": 2,
        "n_majoranas": 24,
        "min_terms": 12,
        "lr_schedule": "warmup_decay",
        "state_entropy": True,
        "research_question": "THRESHOLD: Is M=12 sub-threshold for N=24 chaos?"
    },
    {
        "name": "threshold_N24_M16",
        "tier": 2,
        "n_majoranas": 24,
        "min_terms": 16,
        "lr_schedule": "warmup_decay",
        "state_entropy": True,
        "research_question": "THRESHOLD: Is M=16 the early transition point?"
    },
    {
        "name": "threshold_N24_M18",
        "tier": 2,
        "n_majoranas": 24,
        "min_terms": 18,
        "lr_schedule": "warmup_decay",
        "state_entropy": True,
        "research_question": "THRESHOLD: Is M=18 reliably chaotic?"
    },
    {
        "name": "threshold_N24_M20",
        "tier": 2,
        "n_majoranas": 24,
        "min_terms": 20,
        "lr_schedule": "warmup_decay",
        "state_entropy": True,
        "research_question": "THRESHOLD: Confirm chaos persists at M=20"
    },
    
    # =========================================================================
    # TIER 3: ABLATION (Prove State Entropy is necessary)
    # =========================================================================
    {
        "name": "ablation_M18_state_entropy",
        "tier": 3,
        "n_majoranas": 24,
        "min_terms": 18,
        "lr_schedule": "warmup_decay",
        "state_entropy": True,
        "research_question": "ABLATION: Our method (State Entropy) - expected best"
    },
    {
        "name": "ablation_M18_policy_entropy",
        "tier": 3,
        "n_majoranas": 24,
        "min_terms": 18,
        "lr_schedule": "warmup_decay",
        "state_entropy": False,
        "policy_entropy_only": True,
        "research_question": "ABLATION: Policy entropy only - standard RL baseline"
    },
    {
        "name": "ablation_M18_vanilla",
        "tier": 3,
        "n_majoranas": 24,
        "min_terms": 18,
        "lr_schedule": "constant",
        "state_entropy": False,
        "policy_entropy_only": False,
        "research_question": "ABLATION: Vanilla A3C (no entropy bonuses)"
    },
    
    # =========================================================================
    # TIER 2 EXTENSION: Middle ground exploration
    # =========================================================================
    {
        "name": "threshold_N24_M14",
        "tier": 2,
        "n_majoranas": 24,
        "min_terms": 14,
        "lr_schedule": "warmup_decay",
        "state_entropy": True,
        "research_question": "THRESHOLD: Is M=14 the minimum for N=24 chaos?"
    }
]


def generate_run_command(
    config: Dict,
    gpu_id: int,
    n_envs: int = 8,
    n_episodes: int = 500,
    base_dir: str = "ablation_runs"
) -> str:
    """Generate the command to run an experiment."""
    
    run_dir = os.path.join(base_dir, config['name'])
    os.makedirs(run_dir, exist_ok=True)
    
    cmd = [
        f"CUDA_VISIBLE_DEVICES={gpu_id}",
        "nohup python run_experiment.py rl_train_vec",
        f"--n_envs {n_envs}",
        f"--n_episodes {n_episodes}",
        f"--n_majoranas {config['n_majoranas']}",
        f"--min_terms {config['min_terms']}",
        f"--lr_schedule {config['lr_schedule']}",
        "--use_gpu",
        f"--save_dir ./{run_dir}",
        f"> {run_dir}/train.log 2>&1 &"
    ]
    
    return " ".join(cmd)


def log_experiment_start(config: Dict, output_dir: str):
    """Log experiment metadata at start."""
    
    metadata = {
        "name": config['name'],
        "research_question": config['research_question'],
        "config": config,
        "start_time": datetime.now().isoformat(),
        "status": "running"
    }
    
    metadata_path = os.path.join(output_dir, config['name'], "experiment_metadata.json")
    os.makedirs(os.path.dirname(metadata_path), exist_ok=True)
    
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    return metadata_path


def check_gpu_availability() -> List[int]:
    """Check which GPUs are available (low utilization)."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True
        )
        
        available = []
        for line in result.stdout.strip().split('\n'):
            parts = line.split(',')
            if len(parts) == 2:
                gpu_id = int(parts[0].strip())
                util = int(parts[1].strip())
                if util < 50:  # Consider available if <50% utilized
                    available.append(gpu_id)
        
        return available
    except:
        return [0]  # Fallback to GPU 0


def main():
    parser = argparse.ArgumentParser(description="Master launcher for ablation study")
    parser.add_argument("--list", action="store_true", help="List all experiments")
    parser.add_argument("--run", type=str, nargs='+', help="Run specific experiments by name")
    parser.add_argument("--run-all", action="store_true", help="Run all experiments sequentially")
    parser.add_argument("--gpu", type=int, default=None, help="Specific GPU to use")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running")
    parser.add_argument("--output", type=str, default="ablation_runs", help="Output directory")
    parser.add_argument("--n_episodes", type=int, default=300, help="Episodes per experiment")
    args = parser.parse_args()
    
    print("="*60)
    print("MASTER LAUNCHER - Systematic Ablation Study")
    print("="*60)
    
    if args.list:
        print("\nAvailable experiments:")
        for i, config in enumerate(EXPERIMENT_GRID):
            print(f"\n{i+1}. {config['name']}")
            print(f"   N={config['n_majoranas']}, M≥{config['min_terms']}")
            print(f"   Q: {config['research_question']}")
        return
    
    # Determine which experiments to run
    if args.run:
        experiments = [c for c in EXPERIMENT_GRID if c['name'] in args.run]
    elif args.run_all:
        experiments = EXPERIMENT_GRID
    else:
        print("Use --list to see experiments, --run <name> to run, or --run-all")
        return
    
    # Get available GPUs
    if args.gpu is not None:
        available_gpus = [args.gpu]
    else:
        available_gpus = check_gpu_availability()
    
    print(f"\nAvailable GPUs: {available_gpus}")
    print(f"Experiments to run: {[e['name'] for e in experiments]}")
    
    if not available_gpus:
        print("No GPUs available!")
        return
    
    # Launch experiments
    for i, config in enumerate(experiments):
        gpu_id = available_gpus[i % len(available_gpus)]
        
        print(f"\n{'='*40}")
        print(f"Launching: {config['name']}")
        print(f"GPU: {gpu_id}")
        print(f"Question: {config['research_question']}")
        print(f"{'='*40}")
        
        cmd = generate_run_command(config, gpu_id, n_episodes=args.n_episodes, base_dir=args.output)
        
        if args.dry_run:
            print(f"[DRY RUN] Would execute:\n{cmd}")
        else:
            # Log metadata
            log_experiment_start(config, args.output)
            
            # Launch
            os.system(cmd)
            print(f"Launched! Log: {args.output}/{config['name']}/train.log")
            
            # Small delay between launches
            time.sleep(5)
    
    print("\n" + "="*60)
    print("All experiments launched!")
    print(f"Monitor with: tail -f {args.output}/*/train.log")
    print("="*60)


if __name__ == "__main__":
    main()
