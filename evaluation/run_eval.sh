#!/usr/bin/env bash

CKPT_PATH=/home/js/navila_real/NaVILA/evaluation/navila-llama3-8b-8f
EXP_CONFIG=vlnce_baselines/config/r2r_baselines/r2r_inference_config.yaml
# EXP_CONFIG=vlnce_baselines/config/r2r_baselines/r2r_all_config.yaml

# EXP_CONFIG=vlnce_baselines/config/rxr_baselines/navila.yaml
# EXP_CONFIG=vlnce_baselines/config/rxr_baselines/navila_manual.yaml

DEBUG_OUT_DIR=../aoutputs/eval_r2r_inference_out/
mkdir -p $DEBUG_OUT_DIR

# --run-type eval \
# --run-type inference \

CUDA_VISIBLE_DEVICES="0" python run.py \
    --exp-config $EXP_CONFIG \
    --run-type eval \
    --num-chunks 1 \
    --chunk-idx 0 \
    EVAL_CKPT_PATH_DIR $CKPT_PATH \
    RESULTS_DIR $DEBUG_OUT_DIR
