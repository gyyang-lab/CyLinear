"""Command-line entry for CyLinear (Time-Series-Library style).

Each script under scripts/CyLinear passes only the arguments that vary per run
(--data --data_path --model_id --pred_len --enc_in --d_model --drop
--enc_e_layers --d_ff --cycles --learning_rate --weight_decay); every other
argument has a default here. Each test run appends one record to
``./result_long_term_forecast.txt``.
"""

import argparse
import os
import random
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast


def str_to_bool_int(v):
    """Argparse type for 0/1 booleans (TSLib convention)."""
    if isinstance(v, bool):
        return 1 if v else 0
    if str(v).lower() in {"1", "true", "yes", "y", "on"}:
        return 1
    if str(v).lower() in {"0", "false", "no", "n", "off"}:
        return 0
    return int(v)


def build_parser():
    p = argparse.ArgumentParser(description="CyLinear (TSLib-style CLI)")

    # -------- TSLib-standard task/data --------
    p.add_argument("--task_name", type=str, default="long_term_forecast",
                   choices=["long_term_forecast"],
                   help="Only long_term_forecast supported in this code path.")
    p.add_argument("--is_training", type=int, default=1)
    p.add_argument("--model_id", type=str, required=True)
    p.add_argument("--model", type=str, default="CyLinear")
    p.add_argument("--data", type=str, required=True,
                   help="key into data_provider.data_factory.data_dict")
    p.add_argument("--root_path", type=str, default="./dataset/",
                   help="server path for all CSV/TXT data files")
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--features", type=str, default="M",
                   choices=["M", "S", "MS"])
    p.add_argument("--target", type=str, default="OT")
    p.add_argument("--freq", type=str, default="h",
                   help="time encoding freq; m/h/t/d/w...")
    p.add_argument("--embed", type=str, default="timeF",
                   choices=["timeF", "fixed", "learned"])
    p.add_argument("--checkpoints", type=str, default="./checkpoints/")

    # -------- forecast task --------
    p.add_argument("--seq_len", type=int, default=96)
    p.add_argument("--label_len", type=int, default=0,
                   help="CyLinear does not use decoder warmup; default 0")
    p.add_argument("--pred_len", type=int, required=True)

    # -------- model dims (the few that vary per (ds, pl)) --------
    p.add_argument("--enc_in", type=int, required=True,
                   help="number of input channels")
    p.add_argument("--c_out", type=int, default=None,
                   help="number of output channels; defaults to enc_in")
    p.add_argument("--d_model", type=int, required=True)
    p.add_argument("--drop", type=float, required=True)
    p.add_argument("--enc_e_layers", type=int, required=True,
                   help="residual Linear-Encoder depth (N)")
    p.add_argument("--d_ff", type=int, required=True,
                   help="feed-forward bottleneck width")

    # -------- multi-cycle templates --------
    p.add_argument("--cycles", type=str, required=True,
                   help="comma-separated cycle lengths, longest first, e.g. "
                        "'72,48,24'; one Cycle Decomposition Block per cycle")

    # -------- extensions (defaults rarely need to override) --------
    p.add_argument("--mod_e_layers", type=int, default=1,
                   help="guidance Linear-Encoder depth (N_guide); default 1")
    p.add_argument("--use_revin", type=str_to_bool_int, default=1,
                   help="enable RevIN normalization; default 1")

    # -------- training --------
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--learning_rate", type=float, required=True)
    p.add_argument("--weight_decay", type=float, required=True)
    p.add_argument("--train_epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=10,
                   help="EarlyStopping patience")
    p.add_argument("--lradj", type=str, default="rop",
                   choices=["rop", "type1", "type2", "type3",
                            "cosine", "constant"],
                   help="lr scheduler; default 'rop' = ReduceLROnPlateau "
                        "(CyLinear's choice). 'type1/2/3/cosine' = TSLib defaults.")
    p.add_argument("--rop_patience", type=int, default=1,
                   help="ReduceLROnPlateau patience (only used when --lradj rop)")
    p.add_argument("--lr_factor", type=float, default=0.5,
                   help="ReduceLROnPlateau factor (only used when --lradj rop)")
    p.add_argument("--grad_clip_val", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--random_seed", type=int, default=2026)

    # -------- GPU --------
    p.add_argument("--use_gpu", type=int, default=1)
    p.add_argument("--gpu", type=int, default=0,
                   help="logical GPU index inside CUDA_VISIBLE_DEVICES")
    p.add_argument("--use_multi_gpu", type=int, default=0)
    p.add_argument("--devices", type=str, default="0,1,2,3")

    # -------- result output --------
    p.add_argument("--results_txt", type=str,
                   default="./result_long_term_forecast.txt",
                   help="path to append one row per run (TSLib convention)")

    return p


def parse_cycles(text):
    """Parse --cycles ("72,48,24") into a list of positive ints."""
    try:
        cycles = [int(x) for x in text.split(",") if x.strip()]
    except ValueError:
        cycles = []
    if not cycles or min(cycles) <= 0:
        raise ValueError(f"--cycles must be comma-separated positive cycle lengths "
                         f"such as '72,48,24', got {text!r}")
    return cycles


def _resolve_defaults(args):
    """Fill computed fields (c_out, cycle_list)."""
    if args.c_out is None:
        args.c_out = args.enc_in
    args.cycle_list = parse_cycles(args.cycles)
    return args


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    args = build_parser().parse_args()
    args = _resolve_defaults(args)
    set_seed(args.random_seed)

    print("\n>>>>>>>>>> args:")
    for k in sorted(vars(args).keys()):
        print(f"  {k} = {getattr(args, k)}")
    print()

    setting = (
        f"{args.task_name}_{args.model_id}_{args.model}_{args.data}"
        f"_ft{args.features}_sl{args.seq_len}_pl{args.pred_len}"
        f"_dm{args.d_model}_el{args.enc_e_layers}_mel{args.mod_e_layers}"
        f"_dff{args.d_ff}_cyc{'-'.join(map(str, args.cycle_list))}"
        f"_lr{args.learning_rate:g}_wd{args.weight_decay:g}"
        f"_drop{args.drop:g}"
        f"_revin{int(args.use_revin)}"
        f"_seed{args.random_seed}"
    )

    exp = Exp_Long_Term_Forecast(args)

    if args.is_training:
        print(f">>>>>>>>>> train: {setting}")
        exp.train(setting)
        print(f">>>>>>>>>> test:  {setting}")
        exp.test(setting, test=0)
    else:
        print(f">>>>>>>>>> test only: {setting}")
        exp.test(setting, test=1)

    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
