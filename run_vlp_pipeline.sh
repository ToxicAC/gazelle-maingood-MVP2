#!/bin/bash
# VLP Gaze Training Pipeline
# Usage: bash run_vlp_pipeline.sh [--data_path PATH] [--model NAME] [--skip_stage1] [--skip_export] [--skip_stage2a] [--skip_stage2b] [--skip_stage2c] [--eval_only]

set -e

# ============ Default Config ============
DATA_PATH="/mnt/hdd/Dataset/gaze/gazefollow_extended"
MODEL="gazelle_dinov2_vitb14"
CLIP_MODEL="ViT-B/32"
ALIGN_DIM=256
NUM_SCENE_TOKENS=4
NUM_VIEW_TOKENS=2
NUM_SALIENCY_TOKENS=2
NUM_DATASET_TOKENS=2
GAZE_SIGMA=3.0

# Stage 1
S1_EPOCHS=20
S1_BATCH=64
S1_LR=1e-3
LAMBDA_CLEAN=0.2
LAMBDA_LOCAL=1.0
LAMBDA_ORTH=0.1
LAMBDA_NORM=1e-4

# Stage 2
S2A_EPOCHS=10
S2B_EPOCHS=10
S2C_EPOCHS=3
LR_DECODER=1e-4
LR_DINO=1e-5
LAMBDA_ALIGN=0.1
LAMBDA_REG=0.01
UNFREEZE_BLOCKS=2

# Eval
EVAL_BATCH=128

# ============ Parse Args ============
SKIP_STAGE1=false
SKIP_EXPORT=false
SKIP_STAGE2A=false
SKIP_STAGE2B=false
SKIP_STAGE2C=false
EVAL_ONLY=false
STAGE1_CKPT=""
CLEAN_TEXT_PATH=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --data_path) DATA_PATH="$2"; shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        --skip_stage1) SKIP_STAGE1=true; shift ;;
        --skip_export) SKIP_EXPORT=true; shift ;;
        --skip_stage2a) SKIP_STAGE2A=true; shift ;;
        --skip_stage2b) SKIP_STAGE2B=true; shift ;;
        --skip_stage2c) SKIP_STAGE2C=true; shift ;;
        --eval_only) EVAL_ONLY=true; shift ;;
        --stage1_ckpt) STAGE1_CKPT="$2"; shift 2 ;;
        --clean_text_path) CLEAN_TEXT_PATH="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

TIMESTAMP=$(date +%Y-%m-%d_%H-%M-%S)
EXPERIMENT_DIR="./experiments/vlp_pipeline_${TIMESTAMP}"
mkdir -p "$EXPERIMENT_DIR"

echo "============================================"
echo "  VLP Gaze Training Pipeline"
echo "============================================"
echo "  Data:       $DATA_PATH"
echo "  Model:      $MODEL"
echo "  Experiments: $EXPERIMENT_DIR"
echo "============================================"

# ============ Helper: find latest checkpoint ============
find_best_ckpt() {
    local dir="$1"
    if [ -f "$dir/best.pt" ]; then
        echo "$dir/best.pt"
    else
        echo ""
    fi
}

find_latest_exp() {
    local pattern="$1"
    # Find the most recently created directory matching the pattern
    local latest=$(ls -td ./experiments/${pattern}_*/ 2>/dev/null | head -1)
    echo "$latest"
}

# ============ Stage 1 ============
if [ "$EVAL_ONLY" = false ] && [ "$SKIP_STAGE1" = false ]; then
    echo ""
    echo "============================================"
    echo "  Stage 1: Image-Text Alignment"
    echo "============================================"

    python scripts/train_vlp_stage1.py \
        --data_path "$DATA_PATH" \
        --model "$MODEL" \
        --clip_model "$CLIP_MODEL" \
        --align_dim $ALIGN_DIM \
        --num_scene_tokens $NUM_SCENE_TOKENS \
        --num_view_tokens $NUM_VIEW_TOKENS \
        --num_saliency_tokens $NUM_SALIENCY_TOKENS \
        --num_dataset_tokens $NUM_DATASET_TOKENS \
        --lambda_clean $LAMBDA_CLEAN \
        --lambda_local $LAMBDA_LOCAL \
        --lambda_orth $LAMBDA_ORTH \
        --lambda_norm $LAMBDA_NORM \
        --gaze_sigma $GAZE_SIGMA \
        --lr $S1_LR \
        --max_epochs $S1_EPOCHS \
        --batch_size $S1_BATCH \
        --exp_name vlp_stage1

    # Find the checkpoint
    STAGE1_DIR=$(find_latest_exp "vlp_stage1")
    STAGE1_CKPT=$(find_best_ckpt "$STAGE1_DIR")
    echo "Stage 1 best checkpoint: $STAGE1_CKPT"
fi

# If stage1 was skipped, use provided checkpoint
if [ -z "$STAGE1_CKPT" ] && [ "$SKIP_STAGE1" = true ]; then
    if [ -n "$STAGE1_CKPT" ]; then
        echo "Using provided Stage 1 checkpoint: $STAGE1_CKPT"
    else
        # Try to find latest
        STAGE1_DIR=$(find_latest_exp "vlp_stage1")
        STAGE1_CKPT=$(find_best_ckpt "$STAGE1_DIR")
        if [ -z "$STAGE1_CKPT" ]; then
            echo "ERROR: No Stage 1 checkpoint found. Run Stage 1 first or provide --stage1_ckpt"
            exit 1
        fi
        echo "Found Stage 1 checkpoint: $STAGE1_CKPT"
    fi
fi

# ============ Export Clean Text Features ============
CLEAN_TEXT_FILE="$DATA_PATH/train_clean_text_features.pt"

if [ "$EVAL_ONLY" = false ] && [ "$SKIP_EXPORT" = false ]; then
    echo ""
    echo "============================================"
    echo "  Exporting Clean Text Features"
    echo "============================================"

    python scripts/export_clean_text_features.py \
        --stage1_ckpt "$STAGE1_CKPT" \
        --data_path "$DATA_PATH" \
        --split train \
        --output_path "$CLEAN_TEXT_FILE"

    echo "Clean text features saved to: $CLEAN_TEXT_FILE"
fi

if [ -n "$CLEAN_TEXT_PATH" ]; then
    CLEAN_TEXT_FILE="$CLEAN_TEXT_PATH"
fi

# ============ Stage 2A ============
if [ "$EVAL_ONLY" = false ] && [ "$SKIP_STAGE2A" = false ]; then
    echo ""
    echo "============================================"
    echo "  Stage 2A: Decoder-Only Adaptation"
    echo "============================================"

    python scripts/train_vlp_stage2.py \
        --data_path "$DATA_PATH" \
        --model "$MODEL" \
        --stage1_ckpt "$STAGE1_CKPT" \
        --clean_text_feature_path "$CLEAN_TEXT_FILE" \
        --stage2_mode 2a_decoder_only \
        --lambda_align $LAMBDA_ALIGN \
        --lambda_reg $LAMBDA_REG \
        --lr_decoder $LR_DECODER \
        --max_epochs $S2A_EPOCHS \
        --batch_size $S1_BATCH \
        --exp_name vlp_stage2a

    STAGE2A_DIR=$(find_latest_exp "vlp_stage2a_2a_decoder_only")
    STAGE2A_CKPT=$(find_best_ckpt "$STAGE2A_DIR")
    echo "Stage 2A best checkpoint: $STAGE2A_CKPT"
fi

# ============ Stage 2B ============
if [ "$EVAL_ONLY" = false ] && [ "$SKIP_STAGE2B" = false ]; then
    echo ""
    echo "============================================"
    echo "  Stage 2B: Partial DINO Tuning"
    echo "============================================"

    python scripts/train_vlp_stage2.py \
        --data_path "$DATA_PATH" \
        --model "$MODEL" \
        --stage1_ckpt "$STAGE1_CKPT" \
        --clean_text_feature_path "$CLEAN_TEXT_FILE" \
        --stage2_mode 2b_partial_dino \
        --unfreeze_last_blocks $UNFREEZE_BLOCKS \
        --lr_decoder $LR_DECODER \
        --lr_dino $LR_DINO \
        --lambda_align $LAMBDA_ALIGN \
        --lambda_reg $LAMBDA_REG \
        --max_epochs $S2B_EPOCHS \
        --batch_size $S1_BATCH \
        --exp_name vlp_stage2b

    STAGE2B_DIR=$(find_latest_exp "vlp_stage2b_2b_partial_dino")
    STAGE2B_CKPT=$(find_best_ckpt "$STAGE2B_DIR")
    echo "Stage 2B best checkpoint: $STAGE2B_CKPT"
fi

# ============ Stage 2C ============
if [ "$EVAL_ONLY" = false ] && [ "$SKIP_STAGE2C" = false ]; then
    echo ""
    echo "============================================"
    echo "  Stage 2C: Decoder Calibration"
    echo "============================================"

    python scripts/train_vlp_stage2.py \
        --data_path "$DATA_PATH" \
        --model "$MODEL" \
        --stage1_ckpt "$STAGE1_CKPT" \
        --clean_text_feature_path "$CLEAN_TEXT_FILE" \
        --stage2_mode 2c_decoder_calib \
        --max_epochs $S2C_EPOCHS \
        --batch_size $S1_BATCH \
        --exp_name vlp_stage2c

    STAGE2C_DIR=$(find_latest_exp "vlp_stage2c_2c_decoder_calib")
    FINAL_CKPT=$(find_best_ckpt "$STAGE2C_DIR")
    echo "Stage 2C best checkpoint: $FINAL_CKPT"
else
    # Use the latest available checkpoint
    if [ -n "$STAGE2B_CKPT" ]; then
        FINAL_CKPT="$STAGE2B_CKPT"
    elif [ -n "$STAGE2A_CKPT" ]; then
        FINAL_CKPT="$STAGE2A_CKPT"
    fi
fi

# ============ Evaluation ============
echo ""
echo "============================================"
echo "  Evaluation"
echo "============================================"

if [ -z "$FINAL_CKPT" ]; then
    # Try to find the latest checkpoint across all stages
    for stage_dir in vlp_stage2c_2c_decoder_calib vlp_stage2b_2b_partial_dino vlp_stage2a_2a_decoder_only vlp_stage1; do
        latest=$(find_latest_exp "$stage_dir")
        if [ -n "$latest" ]; then
            FINAL_CKPT=$(find_best_ckpt "$latest")
            if [ -n "$FINAL_CKPT" ]; then
                break
            fi
        fi
    done
fi

if [ -z "$FINAL_CKPT" ]; then
    echo "ERROR: No checkpoint found for evaluation."
    exit 1
fi

echo "Evaluating checkpoint: $FINAL_CKPT"

python scripts/eval_gazefollow.py \
    --data_path "$DATA_PATH" \
    --model_name "$MODEL" \
    --vlp_ckpt "$FINAL_CKPT" \
    --batch_size $EVAL_BATCH

echo ""
echo "============================================"
echo "  Pipeline Complete!"
echo "============================================"
echo "  Final checkpoint: $FINAL_CKPT"
echo "============================================"
