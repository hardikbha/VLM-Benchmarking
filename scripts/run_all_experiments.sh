#!/bin/bash
# Run all 24 fine-tuning experiments (4 models × 6 datasets)
# Each experiment runs sequentially. For parallel runs, use tmux or a job scheduler.

set -e

MODELS=("qwen2.5-7b" "llama3.2-11b" "pixtral-12b" "llava1.5-7b")
DATASETS=("funsd" "cord" "rvl_cdip" "tobacco3482" "docvqa" "textvqa")
RESULTS_DIR="results"

echo "======================================="
echo " VLM PEFT Benchmark — All Experiments"
echo " Models: ${#MODELS[@]}, Datasets: ${#DATASETS[@]}"
echo " Total runs: $((${#MODELS[@]} * ${#DATASETS[@]}))"
echo "======================================="

mkdir -p "$RESULTS_DIR"

for MODEL in "${MODELS[@]}"; do
    for DATASET in "${DATASETS[@]}"; do
        OUTPUT="${RESULTS_DIR}/${MODEL}_${DATASET}"
        echo ""
        echo "▶ Training: $MODEL on $DATASET → $OUTPUT"

        if [ -f "${OUTPUT}/run_config.json" ]; then
            echo "  [SKIP] Already completed."
            continue
        fi

        python scripts/train.py \
            --model "$MODEL" \
            --dataset "$DATASET" \
            --output_dir "$OUTPUT" \
            --epochs 3 \
            --batch_size 4 \
            --lr 2e-4 \
            --load_in_4bit

        echo "  ✅ Done: $MODEL × $DATASET"
    done
done

echo ""
echo "======================================="
echo " All experiments complete!"
echo " Results saved in: $RESULTS_DIR/"
echo "======================================="
