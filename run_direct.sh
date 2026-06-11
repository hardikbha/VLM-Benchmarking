#!/bin/bash
# Direct run on gpu01 — no PBS queue needed.
# Assigns 1 model per GPU (GPUs 2-5), all 6 datasets sequentially per GPU.

WORKDIR="/home/sachin.chaudhary/saumya_work/VLM-Benchmarking"
cd "$WORKDIR"
mkdir -p logs results

echo "[START] $(date) | Node: $(hostname)"
nvidia-smi --query-gpu=index,utilization.gpu,memory.free --format=csv,noheader
echo "============================================"

source "$WORKDIR/venv/bin/activate"
python -c "import torch; print('[INFO] torch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$WORKDIR:${PYTHONPATH:-}"

DATASETS="funsd cord rvl_cdip tobacco3482 docvqa textvqa"

run_model_on_gpu() {
    local GPU_ID=$1
    local MODEL=$2
    export CUDA_VISIBLE_DEVICES=$GPU_ID
    echo "[GPU $GPU_ID] Starting $MODEL at $(date)"

    for DATASET in $DATASETS; do
        OUT="$WORKDIR/results/${MODEL}_${DATASET}"
        if [ -f "$OUT/adapter_config.json" ]; then
            echo "[GPU $GPU_ID] SKIP $MODEL/$DATASET (already done)"; continue
        fi
        if [ ! -d "$WORKDIR/datasets/data/${DATASET}" ]; then
            echo "[GPU $GPU_ID] SKIP $MODEL/$DATASET (dataset not ready)"; continue
        fi
        mkdir -p "$OUT"
        echo "[GPU $GPU_ID] TRAIN  $MODEL / $DATASET  $(date)"
        python "$WORKDIR/scripts/train.py" \
            --model "$MODEL" --dataset "$DATASET" \
            --output_dir "$OUT" --epochs 3 --batch_size 2 --lr 2e-4 --load_in_4bit \
            >> "$WORKDIR/logs/${MODEL}_${DATASET}.log" 2>&1 || \
            echo "[GPU $GPU_ID] WARN: train failed for $MODEL/$DATASET"
        echo "[GPU $GPU_ID] EVAL   $MODEL / $DATASET  $(date)"
        python "$WORKDIR/scripts/evaluate.py" \
            --model "$MODEL" --dataset "$DATASET" --checkpoint "$OUT" \
            >> "$WORKDIR/logs/${MODEL}_${DATASET}.log" 2>&1 || \
            echo "[GPU $GPU_ID] WARN: eval failed for $MODEL/$DATASET"
        echo "[GPU $GPU_ID] DONE   $MODEL / $DATASET  $(date)"
    done
    echo "[GPU $GPU_ID] All done for $MODEL at $(date)"
}

# 4 models × 4 free GPUs — all running in parallel
run_model_on_gpu 2 qwen2.5-7b   &
run_model_on_gpu 3 llama3.2-11b &
run_model_on_gpu 4 pixtral-12b  &
run_model_on_gpu 5 llava1.5-7b  &

wait

echo "============================================"
echo "[COMPLETE] All 24 experiments done at $(date)"
ls "$WORKDIR/results/"
echo "============================================"
