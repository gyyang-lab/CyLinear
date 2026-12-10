#!/usr/bin/env bash
# CyLinear on ETTm1: look-back length 96, horizons 96/192/336/720 (one run each).
# Usage: bash scripts/CyLinear/ettm1.sh [GPU]    (GPU index, default 0)
# --cycles: the cycle lengths of that run in time steps, longest first; one Cycle Decomposition Block per
# length. ETTm1 is sampled every 15 minutes (96 = one day). Arguments not listed use the defaults in run.py.
set -euo pipefail
GPU="${1:-0}"
export CUDA_VISIBLE_DEVICES="$GPU"

model_name=CyLinear
data_name=ETTm1
data_path=ETTm1.csv
enc_in=7

python -u run.py \
  --is_training 1 \
  --data $data_name \
  --data_path $data_path \
  --model $model_name \
  --model_id ${data_name}_96_96 \
  --enc_in $enc_in \
  --pred_len 96 \
  --d_model 512 \
  --drop 0.3 \
  --enc_e_layers 2 \
  --d_ff 1024 \
  --cycles 192,96 \
  --learning_rate 0.0001 \
  --weight_decay 0.01

python -u run.py \
  --is_training 1 \
  --data $data_name \
  --data_path $data_path \
  --model $model_name \
  --model_id ${data_name}_96_192 \
  --enc_in $enc_in \
  --pred_len 192 \
  --d_model 512 \
  --drop 0.5 \
  --enc_e_layers 2 \
  --d_ff 512 \
  --cycles 192,96 \
  --learning_rate 0.0001 \
  --weight_decay 0.01

python -u run.py \
  --is_training 1 \
  --data $data_name \
  --data_path $data_path \
  --model $model_name \
  --model_id ${data_name}_96_336 \
  --enc_in $enc_in \
  --pred_len 336 \
  --d_model 512 \
  --drop 0.3 \
  --enc_e_layers 3 \
  --d_ff 1024 \
  --cycles 288,192,96 \
  --learning_rate 0.0001 \
  --weight_decay 0.01

python -u run.py \
  --is_training 1 \
  --data $data_name \
  --data_path $data_path \
  --model $model_name \
  --model_id ${data_name}_96_720 \
  --enc_in $enc_in \
  --pred_len 720 \
  --d_model 512 \
  --drop 0.3 \
  --enc_e_layers 3 \
  --d_ff 1024 \
  --cycles 192,96 \
  --learning_rate 0.0001 \
  --weight_decay 0.01
