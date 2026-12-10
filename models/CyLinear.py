"""CyLinear: a linear-based forecaster with multi-cycle decomposition.

After RevIN normalization, the input passes through K Cycle Decomposition Blocks, one per cycle length in
--cycles (longest first), connected through the remaining sequence R. Block k:

  1. Phase-aligned cycle generation: retrieves the historical and future cyclic components Cy_his^k and
     Cy_fut^k from its learnable template (layers/CycleTemplate.py).
  2. Multi-Cycle Decomposition: removes the historical component, R^k = R^{k-1} - Cy_his^k.
  3. Cycle-Guided Residual Prediction: encodes R^k into H_res^k and Cy_fut^k into H_fut^k, rescales
     H_res^k * exp(H_fut^k), maps it to a residual forecast and adds Cy_fut^k back.

Multi-Cycle Aggregation sums the K cycle-wise forecasts, and RevIN maps the result back to the input scale.
The encoders and heads share parameters across channels; the cycle templates are channel-specific.
"""
import torch
import torch.nn as nn
from einops import rearrange, reduce

from layers.CycleTemplate import CycleTemplate
from layers.LinearEncoder import LinearEncoder
from layers.RevIN import RevIN


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len      # look-back length L
        self.pred_len = configs.pred_len    # forecast horizon H
        self.enc_in = configs.enc_in        # number of channels C
        self.use_revin = bool(getattr(configs, "use_revin", True))

        # one Cycle Decomposition Block per cycle length, longest first
        self.periods = [int(p) for p in configs.cycle_list]
        self.num_cycles = len(self.periods)

        d_model = int(configs.d_model)
        d_ff = int(configs.d_ff)
        drop = float(configs.drop)
        enc_e_layers = int(configs.enc_e_layers)                     # N encoder layers in the residual branch
        guide_e_layers = int(getattr(configs, "mod_e_layers", 1))    # encoder layers in the guidance branch

        self.revin = RevIN(eps=1e-5) if self.use_revin else None

        # per block: a channel-specific cycle template Q^k
        self.cycle_templates = nn.ModuleList([
            CycleTemplate(p, self.enc_in) for p in self.periods
        ])
        # per block: residual branch, R^k (length L) -> H_res^k (size d)
        self.residual_encoders = nn.ModuleList([
            LinearEncoder(L_in=self.seq_len, d_model=d_model, d_ff=d_ff,
                          dropout=drop, e_layers=enc_e_layers)
            for _ in range(self.num_cycles)
        ])
        # per block: guidance branch, Cy_fut^k (length H) -> H_fut^k (size d)
        self.guidance_encoders = nn.ModuleList([
            LinearEncoder(L_in=self.pred_len, d_model=d_model, d_ff=d_ff,
                          dropout=drop, e_layers=guide_e_layers)
            for _ in range(self.num_cycles)
        ])
        # per block: linear head, guided representation (size d) -> residual forecast (length H)
        self.linear_heads = nn.ModuleList([
            nn.Linear(d_model, self.pred_len) for _ in range(self.num_cycles)
        ])

    def forward(self, x, index):
        """x: [B, L, C] look-back window; index: [B] start position t of each window in the full series.
        Returns the forecast [B, H, C]."""
        if self.use_revin:
            x = self.revin(x, mode="norm")

        x = rearrange(x, "b l c -> b c l")
        residual = x                                                  # R^0: the normalized input

        cycle_forecasts = []
        for i in range(self.num_cycles):                              # blocks k = 1..K, longest cycle first
            # phase-aligned cyclic components: Cy_his^k [B, C, L] and Cy_fut^k [B, C, H]
            cyc_hist = self.cycle_templates[i](index, self.seq_len)
            cyc_hist = rearrange(cyc_hist, "b l c -> b c l")
            cyc_fut = self.cycle_templates[i](index + self.seq_len, self.pred_len)
            cyc_fut = rearrange(cyc_fut, "b l c -> b c l")

            residual = residual - cyc_hist                            # R^k = R^{k-1} - Cy_his^k
            h_res = self.residual_encoders[i](residual)               # H_res^k [B, C, d]
            h_fut = self.guidance_encoders[i](cyc_fut)                # H_fut^k [B, C, d]
            h_guided = h_res * torch.exp(h_fut)                       # cycle guidance: feature-wise scaling
            y_res = self.linear_heads[i](h_guided)                    # residual forecast [B, C, H]
            cycle_forecasts.append(y_res + cyc_fut)                   # cycle-wise forecast: add Cy_fut^k back

        # Multi-Cycle Aggregation: sum the K cycle-wise forecasts
        y = reduce(torch.stack(cycle_forecasts, 0), "h b c l -> b c l", "sum")
        y = rearrange(y, "b c l -> b l c")

        if self.use_revin:
            y = self.revin(y, mode="denorm")
        return y.contiguous()
