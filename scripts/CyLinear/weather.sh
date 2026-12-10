#!/usr/bin/env bash
# CyLinear on Weather: look-back length 96, horizons 96/192/336/720 (one run each).
# Usage: bash scripts/CyLinear/weather.sh [GPU]    (GPU index, default 0)
# --cycles: the cycle lengths of that run in time steps, longest first; one Cycle Decomposition Block per
# length. Weather is sampled every 10 minutes (144 = one day). Arguments not listed use the defaults in run.py.
set -euo pipefail
GPU="${1:-0}"
export CUDA_VISIBLE_DEVICES="$GPU"

model_name=CyLinear
data_name=Weather
data_path=weather.csv
enc_in=21

python -u run.py \
  --is_training 1 \
  --data $data_name \
  --data_path $data_path \
  --freq t \
  --model $model_name \
  --model_id ${data_name}_96_96 \
  --enc_in $enc_in \
  --pred_len 96 \
  --d_model 128 \
  --drop 0 \
  --enc_e_layers 2 \
  --d_ff 128 \
  --cycles 288,144 \
  --learning_rate 0.005 \
  --weight_decay 1

python -u run.py \
  --is_training 1 \
  --data $data_name \
  --data_path $data_path \
  --freq t \
  --model $model_name \
  --model_id ${data_name}_96_192 \
  --enc_in $enc_in \
  --pred_len 192 \
  --d_model 128 \
  --drop 0.1 \
  --enc_e_layers 3 \
  --d_ff 256 \
  --cycles 288,144 \
  --learning_rate 0.001 \
  --weight_decay 1

python -u run.py \
  --is_training 1 \
  --data $data_name \
  --data_path $data_path \
  --freq t \
  --model $model_name \
  --model_id ${data_name}_96_336 \
  --enc_in $enc_in \
  --pred_len 336 \
  --d_model 128 \
  --drop 0 \
  --enc_e_layers 2 \
  --d_ff 128 \
  --cycles 288,144 \
  --learning_rate 0.0001 \
  --weight_decay 1

python -u run.py \
  --is_training 1 \
  --data $data_name \
  --data_path $data_path \
  --freq t \
  --model $model_name \
  --model_id ${data_name}_96_720 \
  --enc_in $enc_in \
  --pred_len 720 \
  --d_model 128 \
  --drop 0.3 \
  --enc_e_layers 1 \
  --d_ff 128 \
  --cycles 288,144 \
  --learning_rate 0.0001 \
  --weight_decay 1
