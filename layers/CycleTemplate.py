"""Learnable cycle template with phase-aligned retrieval."""
import torch
import torch.nn as nn


class CycleTemplate(nn.Module):
    """Channel-specific cycle template Q^k for one cycle length p.

    The template is stored as [p, C], the transpose of the paper's C x p: row j holds the value of every
    channel at phase j. It is initialized to zero and learned with the rest of the model.
    """

    def __init__(self, period, channels):
        super().__init__()
        self.period = period
        self.template = nn.Parameter(torch.zeros(period, channels),
                                     requires_grad=True)

    def forward(self, index, length):
        """Return the cyclic component of `length` steps that starts at position `index`.

        index: [B] position of the first step in the full series; length: L (history) or H (future).
        Step j uses phase (index + j) mod p, so the history and the forecast window of a sample read
        consecutive phases. Returns [B, length, C].
        """
        gather_index = (
            index.view(-1, 1)
            + torch.arange(length, device=index.device).view(1, -1)
        ) % self.period
        return self.template[gather_index]
