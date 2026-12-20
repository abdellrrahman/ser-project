"""Old models, trained from scratch. Kept as the comparison for src/wavlm.py.

Both share the same CNN front end.

Input: (batch, 1, 128 mels, 130 frames).
CNN front end: 4 blocks of Conv2d, BatchNorm, ReLU, MaxPool, Dropout.
    Blocks 1 and 2 halve frequency and time, blocks 3 and 4 halve frequency only,
    so the output is (batch, 256, 8 freq, 32 time).

- CNNBaseline: average over frequency and time, then a linear layer. (ablation)
- CNNLSTM:     average over frequency, read the 32 time steps with a 2 layer
               BiLSTM, average its outputs over time, then a linear layer.

The only difference is how the 32 time steps are combined, so the comparison
shows exactly what the LSTM adds.

- RNNOnly:     no CNN. The same kind of BiLSTM reads the 130 mel frames directly,
               so the comparison with CNNLSTM shows what the CNN front end adds.
"""
import torch
from torch import nn

from src import config
from src.training import count_params

CHANNELS = (32, 64, 128, 256)
POOLS = ((2, 2), (2, 2), (2, 1), (2, 1))  # (freq, time)


class ConvBlock(nn.Sequential):
    def __init__(self, c_in, c_out, pool, dropout):
        super().__init__(
            nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(pool),
            nn.Dropout(dropout),
        )


class CNNFrontEnd(nn.Sequential):
    def __init__(self, dropout=0.2):
        blocks, c_in = [], 1
        for c_out, pool in zip(CHANNELS, POOLS):
            blocks.append(ConvBlock(c_in, c_out, pool, dropout))
            c_in = c_out
        super().__init__(*blocks)
        self.out_channels = c_in


class CNNBaseline(nn.Module):
    def __init__(self, num_classes=config.NUM_CLASSES, dropout=0.2, head_dropout=0.3):
        super().__init__()
        self.cnn = CNNFrontEnd(dropout)
        self.head = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(self.cnn.out_channels, num_classes))

    def forward(self, x):
        h = self.cnn(x)            # (B, 256, 8, 32)
        h = h.mean(dim=(2, 3))     # global average pooling -> (B, 256)
        return self.head(h)        # logits (B, num_classes)


class CNNLSTM(nn.Module):
    def __init__(self, num_classes=config.NUM_CLASSES, dropout=0.2, head_dropout=0.3,
                 hidden=128, layers=2):
        super().__init__()
        self.cnn = CNNFrontEnd(dropout)
        self.lstm = nn.LSTM(
            input_size=self.cnn.out_channels, hidden_size=hidden, num_layers=layers,
            batch_first=True, bidirectional=True, dropout=dropout,
        )
        self.head = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(2 * hidden, num_classes))

    def forward(self, x):
        h = self.cnn(x)                    # (B, 256, 8, 32)
        h = h.mean(dim=2).transpose(1, 2)  # average freq, time first -> (B, 32, 256)
        # cuDNN's LSTM kernels crash the process at exit on our Windows setup
        # (status C0000409). PyTorch's own LSTM kernels avoid it at a small speed cost.
        with torch.backends.cudnn.flags(enabled=False):
            h, _ = self.lstm(h)            # (B, 32, 2 * hidden)
        h = h.mean(dim=1)                  # average over time -> (B, 2 * hidden)
        return self.head(h)


class RNNOnly(nn.Module):
    """No CNN: a 2 layer BiLSTM reads the mel spectrogram frame by frame (same LSTM settings as CNNLSTM)."""

    def __init__(self, num_classes=config.NUM_CLASSES, dropout=0.2, head_dropout=0.3,
                 hidden=128, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=config.N_MELS, hidden_size=hidden, num_layers=layers,
            batch_first=True, bidirectional=True, dropout=dropout,
        )
        self.head = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(2 * hidden, num_classes))

    def forward(self, x):                      # (B, 1, 128 mels, 130 frames)
        h = x.squeeze(1).transpose(1, 2)       # time first -> (B, 130, 128)
        with torch.backends.cudnn.flags(enabled=False):  # same cuDNN crash workaround as CNNLSTM
            h, _ = self.lstm(h)                # (B, 130, 2 * hidden)
        return self.head(h.mean(dim=1))        # average over time, then logits


MODELS = {"cnn": CNNBaseline, "cnn_lstm": CNNLSTM, "rnn": RNNOnly}


def build_model(name, **kwargs):
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}, choose from {list(MODELS)}")
    return MODELS[name](**kwargs)


if __name__ == "__main__":
    x = torch.randn(4, 1, config.N_MELS, 130)
    for name in MODELS:
        m = build_model(name)
        print(f"{name:9s} params {count_params(m):>9,d}  output {tuple(m(x).shape)}")
