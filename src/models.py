import torch
from torch import nn


class ShallowCNN(nn.Module):
    """Temporal conv -> spatial conv -> BN/ELU -> average pooling -> linear.

    Close to ShallowNet (Schirrmeister et al. 2017) and the NICE encoder (Song et al. 2024).
    """

    def __init__(self, n_chans, n_times, out_dim, n_filters=40, kernel=25, pool=25,
                 pool_stride=5, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, n_filters, (1, kernel)),  # 25 samples = 0.21 s at 120 Hz
            nn.Conv2d(n_filters, n_filters, (n_chans, 1), bias=False),
            nn.BatchNorm2d(n_filters),
            nn.ELU(),
            nn.AvgPool2d((1, pool), stride=(1, pool_stride)),
            nn.Dropout(dropout),
            nn.Flatten(),
        )
        n_steps = (n_times - kernel + 1 - pool) // pool_stride + 1
        if n_steps < 1:
            raise ValueError(f"{n_times} time samples is too short for this CNN: it needs at least {kernel + pool - 1}")
        self.head = nn.Linear(n_filters * n_steps, out_dim)

    def forward(self, x):  # x: (batch, chans, times)
        return self.head(self.features(x.unsqueeze(1)))


class MapCNN(ShallowCNN):
    """ShallowCNN with a learned positive weight per electrode and per time sample, started from an explainability map.

    No electrode is removed: weights start at map values in [floor, 1] and keep learning. The spatial convolution
    could absorb an electrode weight, but its weight decay makes a small start weight costly to undo, so the map
    acts as a soft prior. The time weights are not absorbable: the temporal convolution is shared over time.
    """

    def __init__(self, n_chans, n_times, out_dim, chan_w=None, time_w=None, **kw):
        super().__init__(n_chans, n_times, out_dim, **kw)
        self.log_chan = nn.Parameter(torch.zeros(n_chans) if chan_w is None else torch.as_tensor(chan_w).float().log())
        self.log_time = nn.Parameter(torch.zeros(n_times) if time_w is None else torch.as_tensor(time_w).float().log())

    def forward(self, x):
        return super().forward(x * self.log_chan.exp()[:, None] * self.log_time.exp())


class SubjectLayer(nn.Module):
    """A learned electrode mixing per subject (identity + delta, delta starts at 0), then a shared encoder."""

    def __init__(self, encoder, n_subjects, n_chans):
        super().__init__()
        self.encoder = encoder
        self.delta = nn.Parameter(torch.zeros(n_subjects, n_chans, n_chans))  # weight decay pulls it back to identity

    def forward(self, x, subject):
        return self.encoder(x + torch.einsum("ncd,ndt->nct", self.delta[subject], x))


class EEGTransformer(nn.Module):
    """Cut the trial into time patches, one token per patch, 2 encoder layers, mean-pool."""

    def __init__(self, n_chans, n_times, out_dim, n_patches=10, d_model=128, n_heads=4,
                 n_layers=2, dropout=0.1):
        super().__init__()
        if n_times % n_patches:
            raise ValueError(f"{n_times} time samples can't be cut into {n_patches} patches")
        self.patch_len = n_times // n_patches
        self.embed = nn.Linear(n_chans * self.patch_len, d_model)
        self.pos = nn.Parameter(torch.zeros(1, n_patches, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=4 * d_model, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_dim)

    def forward(self, x):  # x: (batch, chans, times)
        b, c, _ = x.shape
        patches = x.reshape(b, c, -1, self.patch_len).transpose(1, 2).reshape(b, -1, c * self.patch_len)
        tokens = self.encoder(self.embed(patches) + self.pos)
        return self.head(self.norm(tokens.mean(1)))


MODELS = {"cnn": ShallowCNN, "transformer": EEGTransformer, "mapcnn": MapCNN}


def build_model(name, n_chans, n_times, out_dim, n_subjects=None, **kw):
    """The encoder; with n_subjects, wrapped in a SubjectLayer (call it as model(x, subject))."""
    model = MODELS[name](n_chans, n_times, out_dim, **kw)
    return model if n_subjects is None else SubjectLayer(model, n_subjects, n_chans)


def encode(model, x, subject):
    """Forward pass that passes the subject ids only to models that use them."""
    return model(x, subject) if isinstance(model, SubjectLayer) else model(x)
