"""The foul-outcome classifier.

Layer-for-layer reconstruction of the architecture in the COMP4471 report:

    (T, D) pose sequence
      -> LSTM 128, unidirectional
      -> LSTM 128, unidirectional
      -> dropout 0.2 on the final hidden state
      -> Dense 64 + ReLU
      -> dropout 0.2
      -> Dense 5 + softmax

The report notes bidirectional LSTMs were tried and dropped: the whole clip is
available before prediction, so backward context added parameters without
accuracy. A transformer encoder and a TCN were also tried and both overfit at
this dataset size (~10k sequences).
"""
from __future__ import annotations

import torch
import torch.nn as nn

CLASSES = ["indirect_free_kick", "direct_free_kick", "yellow_card", "red_card", "penalty"]


class FoulLSTM(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, num_layers: int = 2,
                 dropout: float = 0.2, num_classes: int = len(CLASSES)):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
            # nn.LSTM applies dropout *between* stacked layers only
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, T, D) -> logits (B, num_classes).

        When `lengths` is given, the sequence is packed so the representation is
        taken at each clip's true final frame rather than at a padded zero row.
        """
        if lengths is None:
            out, _ = self.lstm(x)
            final = out[:, -1, :]
        else:
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            out, (h_n, _) = self.lstm(packed)
            final = h_n[-1]                      # top layer's last hidden state
        return self.head(final)


def class_weights(counts: dict[str, int]) -> torch.Tensor:
    """Inverse-frequency weights for the loss.

    The report weights cross-entropy inversely to class frequency; with roughly
    150x between Indirect FK and Red Card, an unweighted loss simply never
    predicts the rare classes. Normalised to mean 1 so the weighting does not
    also rescale the effective learning rate.
    """
    freq = torch.tensor([max(counts.get(c, 0), 1) for c in CLASSES], dtype=torch.float32)
    w = freq.sum() / freq
    return w / w.mean()
