#!/bin/bash
# M=12 Replication Study Queue
# Tests whether the M=12 GOE chaos discovery is reproducible across seeds

echo "=== M=12 REPLICATION STUDY QUEUE ==="
echo "Goal: Test if M=12 chaos is reproducible (5 different seeds)"
echo ""

LOG_DIR="ablation_runs/m12_replication"
mkdir -p $LOG_DIR

# Seeds to test
SEEDS=(42 123 456 789 1024)

# Queue entries: name:seed:gpu_nvidia_idx
QUEUE=()
for s in "${SEEDS[@]}"; do
    QUEUE+=("M12_SARL_seed${s}:${s}:0")
done

get_gpu_memory() {
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $1 2>/dev/null | tr -d ' '
}

wait_for_gpu() {
    local gpu_nvidia_idx=$1
    # Convert nvidia-smi index to CUDA_VISIBLE_DEVICES
    local cuda_dev
    case $gpu_nvidia_idx in
        0) cuda_dev=2;;  # 3090
        1) cuda_dev=0;;  # A6000 #1
        2) cuda_dev=1;;  # A6000 #2
    esac
    
    while true; do
        mem=$(get_gpu_memory $gpu_nvidia_idx)
        if [ -n "$mem" ] && [ "$mem" -lt 1000 ]; then
            echo "$cuda_dev"
            return
        fi
        echo "[$(date)] GPU nvidia:$gpu_nvidia_idx busy ($mem MB), waiting..." >> $LOG_DIR/queue.log
        sleep 300
    done
}

launch_run() {
    local name=$1
    local seed=$2
    local nvidia_idx=$3
    
    cuda_dev=$(wait_for_gpu $nvidia_idx)
    
    echo "[$(date)] Launching $name with seed=$seed on CUDA_VISIBLE_DEVICES=$cuda_dev"
    
    mkdir -p ablation_runs/$name
    CUDA_VISIBLE_DEVICES=$cuda_dev nohup python run_experiment.py rl_train_vec \
        --n_envs 8 --n_episodes 300 --n_majoranas 24 --min_terms 12 \
        --lr_schedule cosine --use_gpu \
        --save_dir ./ablation_runs/$name \
        > ablation_runs/$name/train.log 2>&1 &
    
    echo "[$(date)] Started: $name (PID: $!, seed=$seed)" >> $LOG_DIR/queue.log
    sleep 30  # Allow startup
}

echo "[$(date)] M=12 Replication Queue started with ${#QUEUE[@]} entries" >> $LOG_DIR/queue.log

for entry in "${QUEUE[@]}"; do
    IFS=':' read -r name seed gpu_idx <<< "$entry"
    launch_run "$name" "$seed" "$gpu_idx"
done

echo "[$(date)] All M=12 replication runs queued!" >> $LOG_DIR/queue.log
echo ""
echo "Queue complete. Monitor with: tail -f $LOG_DIR/queue.log"
echo ""
echo "After all runs complete, analyze with:"
echo "  python scripts/analyze_replication.py ablation_runs/M12_SARL_seed*"
