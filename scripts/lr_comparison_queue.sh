#!/bin/bash
# LR Schedule Comparison Queue
# Tests the "Cosine Effect" hypothesis

echo "=== LR SCHEDULE COMPARISON QUEUE ==="
echo "Hypothesis: Cosine > Warmup > Constant for chaos discovery"
echo ""

LOG_DIR="ablation_runs/lr_comparison"
mkdir -p $LOG_DIR

# Queue entries - will launch when GPUs become available
QUEUE=(
    "M18_warmup_compare:warmup_decay:0"
    "M18_constant_compare:constant:1"
)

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
    local lr_schedule=$2
    local nvidia_idx=$3
    
    cuda_dev=$(wait_for_gpu $nvidia_idx)
    
    echo "[$(date)] Launching $name with LR=$lr_schedule on CUDA_VISIBLE_DEVICES=$cuda_dev"
    
    mkdir -p ablation_runs/$name
    CUDA_VISIBLE_DEVICES=$cuda_dev nohup python run_experiment.py rl_train_vec \
        --n_envs 8 --n_episodes 200 --n_majoranas 24 --min_terms 18 \
        --lr_schedule $lr_schedule --use_gpu \
        --save_dir ./ablation_runs/$name \
        > ablation_runs/$name/train.log 2>&1 &
    
    echo "[$(date)] Started: $name (PID: $!)" >> $LOG_DIR/queue.log
    sleep 30  # Allow startup
}

echo "[$(date)] Queue started with ${#QUEUE[@]} entries" >> $LOG_DIR/queue.log

for entry in "${QUEUE[@]}"; do
    IFS=':' read -r name lr_schedule gpu_idx <<< "$entry"
    launch_run "$name" "$lr_schedule" "$gpu_idx"
done

echo "[$(date)] All LR comparison runs queued!" >> $LOG_DIR/queue.log
echo "Monitor with: tail -f $LOG_DIR/queue.log"
