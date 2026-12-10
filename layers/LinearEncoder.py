"""Linear Encoder: an input projection followed by pre-norm residual layers.

Each channel is encoded independently with weights shared across channels: the input [B, C, L_in] is
projected along time to [B, C, d] and then refined by `e_layers` layers of Z + FFN(LN(Z)).
"""
import torch.nn as nn


class FFN(nn.Module):
    """Two-layer feed-forward network d -> d_ff -> d with LeakyReLU and dropout."""

    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.lin1 = nn.Linear(d_model, d_ff)
        self.lin2 = nn.Linear(d_ff, d_model)
        self.act = nn.LeakyReLU(negative_slope=0.5, inplace=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        y = self.dropout(self.act(self.lin1(x)))
        y = self.dropout(self.lin2(y))
        return y


class EncoderLayer(nn.Module):
    """Pre-normalized residual layer: Z + FFN(LN(Z))."""

    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.ffn = FFN(d_model, d_ff, dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        return x + self.ffn(self.norm(x))


class LinearEncoder(nn.Module):
    """Linear projection L_in -> d along time, followed by `e_layers` EncoderLayers."""

    def __init__(self, L_in: int, d_model: int, d_ff: int, dropout: float, e_layers: int):
        super().__init__()
        self.embedding = nn.Linear(L_in, d_model)
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, d_ff, dropout) for _ in range(e_layers)
        ])

    def forward(self, x):
        """x: [B, C, L_in] -> [B, C, d]."""
        z = self.embedding(x)
        for layer in self.layers:
            z = layer(z)
        return z
