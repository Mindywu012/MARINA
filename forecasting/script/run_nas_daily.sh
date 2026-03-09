#!/usr/bin/env bash

# Daily NAS launcher (GPU 0).
# Usage:
#   1) Replace OPENAI_API_KEY with your real key
#   2) bash script/run_nas_daily.sh
#   3) bash script/run_nas_daily.sh --nas_trials 20 --llm_model gpt-4o-mini

export CUDA_VISIBLE_DEVICES=0
export OPENAI_API_KEY="YOUR_OPENAI_API_KEY_HERE"

if [[ "${OPENAI_API_KEY}" == "YOUR_OPENAI_API_KEY_HERE" ]]; then
  echo "ERROR: Please set OPENAI_API_KEY in script/run_nas_daily.sh first."
  exit 1
fi

# ====== Data and Time Granularity ======
TASK_NAME="multi_task"
MODEL_NAME="Marina"
DATA_NAME="SST_Multitask_daily"
ROOT_PATH="datasets/daily/Agincourt_Reef_Number_v3/train"
DATA_PATH="train.csv"
FREQ="d"                 # d: daily, h: hourly, w: weekly
STATION="ARN"            # Weather/Ocean station
FEATURES="MS"
TARGET="WaterTemperature"

# ====== Sequence Parameters ======
SEQ_LEN=60
LABEL_LEN=0
PRED_LEN=7
FEATURE_NUM=5
CLASS_NUM=2

# ====== Training Parameters ======
TRAIN_EPOCHS=1
BATCH_SIZE=2
LEARNING_RATE=0.005
PATIENCE=3
NUM_WORKERS=10
LOSS_NAME="MAE"
DES_TAG="nas_daily_arn"
FIX_SEED=2021

# ====== NAS / LLM Parameters ======
SEARCH_STRATEGY="llm"
NAS_TRIALS=10
LLM_MODEL="gpt-4-1106-preview"
LLM_TEMPERATURE=0.5
NAS_SAVE_DIR="nas/MARINA-V2/daily_ARN"
HISTORY_DIR="history"

python run_nas_train.py \
  --task_name "${TASK_NAME}" \
  --is_training 1 \
  --model "${MODEL_NAME}" \
  --data "${DATA_NAME}" \
  --root_path "${ROOT_PATH}" \
  --data_path "${DATA_PATH}" \
  --freq "${FREQ}" \
  --station "${STATION}" \
  --features "${FEATURES}" \
  --target "${TARGET}" \
  --model_id "weather_daily_720" \
  --checkpoints "./checkpoints/" \
  --enc_in 5 \
  --factor_num 21 \
  --c_out 5 \
  --embed "timeF" \
  --num_layers 2 \
  --seq_len "${SEQ_LEN}" \
  --label_len "${LABEL_LEN}" \
  --pred_len "${PRED_LEN}" \
  --feature_num "${FEATURE_NUM}" \
  --inverse 1 \
  --factor 1 \
  --batch_size "${BATCH_SIZE}" \
  --learning_rate "${LEARNING_RATE}" \
  --des "${DES_TAG}" \
  --loss "${LOSS_NAME}" \
  --use_gpu True \
  --gpu 0 \
  --fix_seed "${FIX_SEED}" \
  --mode_embed_dim 64 \
  --search_strategy "${SEARCH_STRATEGY}" \
  --nas_trials "${NAS_TRIALS}" \
  --llm_model "${LLM_MODEL}" \
  --llm_temperature "${LLM_TEMPERATURE}" \
  --openai_api_key "${OPENAI_API_KEY}" \
  --nas_save_dir "${NAS_SAVE_DIR}" \
  --history_dir "${HISTORY_DIR}" \
  "$@"
