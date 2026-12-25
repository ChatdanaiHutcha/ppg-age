"""Two-scale convolutional network that estimates age from one 300-second PPG window.

Input: one window resampled to 64 Hz and z-scored (19,200 samples), see
``ppg_age.preprocessing.prepare_age_model_input``.

1. Beat encoder: four strided convolution layers encode the pulse shape and
   reduce the signal from 64 Hz to 4 Hz.
2. Eight residual blocks with dilation doubling from 1 to 128 extend the
   receptive field over the whole window (rhythm and respiratory modulation).
3. The output is pooled over time by its mean and standard deviation and passed
   to a linear layer.

Only the model definition is given here (no training code).
"""

import torch
import torch.nn as nn


class BeatEncoder(nn.Module):
    """Beat encoder: strided Conv+BN+LReLU stack, 64 Hz -> 64/stride^n Hz (default 4 Hz). Small kernels, RF ~1.4 s."""
    def __init__(self, in_ch, channels=(16, 32, 32, 64), kernel=7, stride=2):
        super().__init__()
        layers, c_in = [], in_ch
        for c in channels:
            layers.append(nn.Sequential(nn.Conv1d(c_in, c, kernel, stride=stride, padding=kernel // 2),
                                        nn.BatchNorm1d(c), nn.LeakyReLU(0.15, inplace=True)))
            c_in = c
        self.layers = nn.ModuleList(layers); self.out_ch = c_in
    def forward(self, x):
        for l in self.layers: x = l(x)
        return x

class DilatedResidualBlock(nn.Module):
    """Residual block without pooling: n_convs x (Conv k, dilation d, symmetric 'same' padding + BN + LReLU);
    skip = identity (1x1 conv when the channel count changes). Length is preserved."""
    def __init__(self, c_in, c_out, kernel=5, dilation=1, n_convs=2):
        super().__init__()
        assert kernel % 2 == 1, "tcn_kernel must be odd for symmetric padding"
        convs, c = [], c_in
        for _ in range(n_convs):
            convs.append(nn.Sequential(nn.Conv1d(c, c_out, kernel, dilation=dilation, padding=(kernel - 1) * dilation // 2),
                                       nn.BatchNorm1d(c_out), nn.LeakyReLU(0.15, inplace=True)))
            c = c_out
        self.convs = nn.Sequential(*convs)
        self.skip = nn.Identity() if c_in == c_out else nn.Conv1d(c_in, c_out, 1)
        self.act = nn.LeakyReLU(0.15)
        self.dilation = dilation
    def forward(self, x):
        return self.act(self.convs(x) + self.skip(x))

class StatsPool(nn.Module):
    """(B, F, T) -> (B, len(stats) * F): the chosen statistics of each channel over time."""
    def __init__(self, stats=("mean", "std")):
        super().__init__(); self.stats = list(stats)
        self.q = [float(s[1:]) / 100 for s in self.stats if s.startswith("p")]
    def forward(self, x):
        out, qs, qi = [], None, 0
        if self.q:
            qs = torch.quantile(x, torch.tensor(self.q, device=x.device, dtype=x.dtype), dim=-1)
        for s in self.stats:
            if s == "mean": out.append(x.mean(-1))
            elif s == "std": out.append(x.std(-1, unbiased=False))
            elif s == "max": out.append(x.amax(-1))
            elif s == "min": out.append(x.amin(-1))
            elif s.startswith("p"): out.append(qs[qi]); qi += 1
            else: raise ValueError(f"unknown statistic {s!r}")
        return torch.cat(out, dim=1)
    def extra_repr(self): return f"stats={self.stats}"

class AttentionPool(nn.Module):
    """Attentive statistics pooling: softmax weights over time from a 1x1 conv scorer; returns the
    weighted mean and weighted std of each channel -> (B, 2F)."""
    def __init__(self, channels, hidden=32):
        super().__init__()
        self.score = nn.Sequential(nn.Conv1d(channels, hidden, 1), nn.Tanh(), nn.Conv1d(hidden, 1, 1))
    def forward(self, x):                                  # x: (B, F, T)
        w = torch.softmax(self.score(x), dim=-1)           # (B, 1, T)
        mean = (x * w).sum(-1)                             # (B, F)
        var = ((x - mean.unsqueeze(-1)) ** 2 * w).sum(-1)
        return torch.cat([mean, (var + 1e-8).sqrt()], dim=1)

class TwoScaleAgeNet(nn.Module):
    """beat encoder (64 Hz -> 4 Hz) -> dilated residual TCN (4 Hz) -> pooling -> head.
    n_out = 1 (regression) or n_classes (classification)."""
    def __init__(self, in_ch, W, n_out, task_type, stem_channels=(16, 32, 32, 64), stem_kernel=7, stem_stride=2,
                 tcn_channels=64, tcn_kernel=5, tcn_dilations=(1, 2, 4, 8, 16, 32, 64, 128), tcn_n_convs=2,
                 pool="stats", pool_stats=("mean", "std"), attn_hidden=32, dropout=0.0, **kw):
        super().__init__()
        self.task_type = task_type
        self.stem = BeatEncoder(in_ch, stem_channels, stem_kernel, stem_stride)
        blocks, c = [], self.stem.out_ch
        for d in tcn_dilations:
            blocks.append(DilatedResidualBlock(c, tcn_channels, tcn_kernel, d, tcn_n_convs)); c = tcn_channels
        self.tcn = nn.Sequential(*blocks)
        if pool == "stats":       self.pool, self.out_dim = StatsPool(pool_stats), len(pool_stats) * c
        elif pool == "attention": self.pool, self.out_dim = AttentionPool(c, attn_hidden), 2 * c
        elif pool == "mean":      self.pool, self.out_dim = nn.AdaptiveAvgPool1d(1), c
        else: raise ValueError(f"unknown pool {pool!r}")
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.out_dim, n_out)
    def embed(self, x):                                    # (B, in_ch, W) -> (B, out_dim)
        if x.dim() == 2: x = x.unsqueeze(1)                # (B, W) -> (B, 1, W)
        h = self.tcn(self.stem(x))                         # (B, C, T)
        return self.drop(self.pool(h).flatten(1))
    def forward(self, x):
        out = self.head(self.embed(x))
        return out.squeeze(-1) if self.task_type == "regression" else out


# Configuration used in the paper.
AGE_MODEL_CONFIG = {
    "stem_channels": (16, 32, 32, 64), "stem_kernel": 7, "stem_stride": 2,
    "tcn_channels": 64, "tcn_kernel": 5, "tcn_dilations": (1, 2, 4, 8, 16, 32, 64, 128), "tcn_n_convs": 2,
    "pool": "stats", "pool_stats": ("mean", "std"), "dropout": 0.1,
}
AGE_MODEL_INPUT_LENGTH = 64 * 300      # 64 Hz x 300 s


# Search ranges of the Bayesian optimization (Optuna, TPE sampler, 20 trials).
AGE_MODEL_SEARCH_SPACE = {
    "lr": ("log", 1e-4, 1e-2),
    "weight_decay": ("log", 1e-6, 1e-2),
    "batch_size": ("choice", [16, 32, 64]),
}


def build_age_model(**overrides):
    """The age model of the paper: input (batch, 19200) or (batch, 1, 19200), output (batch,) = age in years."""
    cfg = {**AGE_MODEL_CONFIG, **overrides}
    return TwoScaleAgeNet(in_ch=1, W=AGE_MODEL_INPUT_LENGTH, n_out=1, task_type="regression", **cfg)
