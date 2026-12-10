import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.optim import lr_scheduler

from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from models import CyLinear
from utils.metrics import metric
from utils.tools import EarlyStopping, adjust_learning_rate


class Exp_Long_Term_Forecast(Exp_Basic):
    """Training and evaluation of CyLinear for long-term forecasting.

    Each batch is (x, y, x_mark, y_mark, index); CyLinear uses x and index (the start position t of each
    look-back window), the time-feature marks are not used.
    """

    def __init__(self, args):
        super().__init__(args)

    def _build_model(self):
        model = CyLinear.Model(self.args).float()
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model)
        return model

    def _get_data(self, flag):
        return data_provider(self.args, flag)

    def _select_optimizer(self):
        return optim.AdamW(self.model.parameters(),
                           lr=self.args.learning_rate,
                           weight_decay=self.args.weight_decay)

    def _select_criterion(self):
        return nn.L1Loss(reduction="mean")

    def _build_scheduler(self, optimizer):
        if self.args.lradj == "rop":
            sch = lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min",
                factor=float(self.args.lr_factor),
                patience=int(self.args.rop_patience),
                min_lr=1e-8,
            )

            def step(val_loss, epoch):
                sch.step(val_loss)
            return step
        else:
            def step(val_loss, epoch):
                adjust_learning_rate(optimizer, None, epoch + 1, self.args)
            return step

    @torch.no_grad()
    def vali(self, vali_data, vali_loader, criterion):
        """Mean L1 loss over the validation batches."""
        self.model.eval()
        total = []
        for (bx, by, _bx_mark, _by_mark, b_index) in vali_loader:
            bx = bx.float().to(self.device, non_blocking=True)
            by = by.float().to(self.device, non_blocking=True)
            b_index = b_index.int().to(self.device, non_blocking=True)
            pred = self.model(bx, b_index)
            true = by[:, -self.args.pred_len:, :self.args.c_out]
            pred = pred[:, -self.args.pred_len:, :self.args.c_out]
            loss = criterion(pred, true)
            total.append(loss.detach())
        self.model.train()
        if not total:
            return float("nan")
        return float(torch.stack(total).mean())

    def train(self, setting):
        """Train with the L1 loss and AdamW.

        After every epoch the validation L1 loss drives early stopping (best checkpoint saved under
        --checkpoints/<setting>) and the learning-rate schedule (ReduceLROnPlateau for --lradj rop).
        The best checkpoint is reloaded at the end.
        """
        train_data, train_loader = self._get_data("train")
        vali_data, vali_loader = self._get_data("val")

        ckpt_dir = os.path.join(self.args.checkpoints, setting)
        os.makedirs(ckpt_dir, exist_ok=True)

        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        optimizer = self._select_optimizer()
        criterion = self._select_criterion()
        scheduler_step = self._build_scheduler(optimizer)

        for epoch in range(self.args.train_epochs):
            self.model.train()
            train_losses = []
            t0 = time.time()
            for i, (bx, by, _bx_mark, _by_mark, b_index) in enumerate(train_loader):
                bx = bx.float().to(self.device, non_blocking=True)
                by = by.float().to(self.device, non_blocking=True)
                b_index = b_index.int().to(self.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)

                pred = self.model(bx, b_index)
                true = by[:, -self.args.pred_len:, :self.args.c_out]
                pred_out = pred[:, -self.args.pred_len:, :self.args.c_out]
                loss = criterion(pred_out, true)

                train_losses.append(loss.detach())
                loss.backward()
                if self.args.grad_clip_val > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                                   self.args.grad_clip_val)
                optimizer.step()

            train_loss = (float(torch.stack(train_losses).mean())
                          if train_losses else float("nan"))
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            cur_lr = optimizer.param_groups[0]["lr"]
            print(f"Epoch {epoch + 1}/{self.args.train_epochs} | "
                  f"time {time.time() - t0:.1f}s | "
                  f"train {train_loss:.4f} | val {vali_loss:.4f} | "
                  f"lr {cur_lr:.2e}")

            early_stopping(vali_loss, self.model, ckpt_dir)
            if early_stopping.early_stop:
                print("Early stopping triggered.")
                break

            scheduler_step(vali_loss, epoch)

        best_path = os.path.join(ckpt_dir, "checkpoint.pth")
        if os.path.exists(best_path):
            self.model.load_state_dict(
                torch.load(best_path, map_location=self.device))
        return self.model

    @torch.no_grad()
    def test(self, setting, test=0):
        """Evaluate on every test sample (drop_last=False) and append MSE/MAE to --results_txt.

        Metrics are computed on the standardized data, as in Time-Series-Library. With test=1 the checkpoint
        of `setting` is loaded first.
        """
        test_data, test_loader = self._get_data("test")
        if test:
            ckpt_path = os.path.join(self.args.checkpoints, setting, "checkpoint.pth")
            if not os.path.exists(ckpt_path):
                raise FileNotFoundError(
                    f"checkpoint not found: {ckpt_path}. Train first (--is_training 1) "
                    f"with the same arguments, or check --checkpoints.")
            self.model.load_state_dict(
                torch.load(ckpt_path, map_location=self.device))

        self.model.eval()
        preds, trues = [], []
        for (bx, by, _bx_mark, _by_mark, b_index) in test_loader:
            bx = bx.float().to(self.device, non_blocking=True)
            by = by.float().to(self.device, non_blocking=True)
            b_index = b_index.int().to(self.device, non_blocking=True)
            pred = self.model(bx, b_index)
            true = by[:, -self.args.pred_len:, :self.args.c_out]
            pred = pred[:, -self.args.pred_len:, :self.args.c_out]
            preds.append(pred.detach().cpu().numpy())
            trues.append(true.detach().cpu().numpy())
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        mae, mse, rmse, mape, mspe, rse, _corr = metric(preds, trues)
        print(f"[test] mse={mse:.6f} mae={mae:.6f}")

        self._append_result_txt(setting, mse, mae, rmse, mape, mspe, rse)
        return mse, mae

    def _append_result_txt(self, setting, mse, mae, rmse, mape, mspe, rse):
        out_path = getattr(self.args, "results_txt", "./result_long_term_forecast.txt")
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(setting + "\n")
            f.write(
                f"mse:{float(mse):.6f}, mae:{float(mae):.6f}, "
                f"rmse:{float(rmse):.6f}, mape:{float(mape):.6f}, "
                f"mspe:{float(mspe):.6f}, rse:{float(rse) if rse is not None else float('nan'):.6f}\n"
            )
            f.write("\n")
