"""Track 03 submission: seconds to first N2 from Muse EEG, REVE embeddings -> small funnel -> GRU.

For every 5 s window of the stream it:
  1. matches the four electrodes by name (TP9, AF7, AF8, TP10; a missing or flat one is zero-filled),
  2. removes the mean, band-passes 0.5-45 Hz inside the window (FFT mask), resamples 128 -> 200 Hz and standardises each channel
     by its own window statistics (no state),
  3. runs the pretrained REVE encoder (`brain-bzh/reve-base`, weights in `encoder.pt`; when the notebook fine-tuned the top blocks
     with LoRA, the adapters are already merged into these weights): 4 channels x 5 patches = 20 tokens of 512 numbers, averaged
     over the tokens to one 512-vector,
  4. LayerNorm, dropout, two shrinking dense layers with GELU (512 -> 64 -> 32), the window count added, then a GRU whose hidden
     state carries the recording so far; a sigmoid output is scaled to seconds (0-600).

The only state is the GRU hidden state and the window count; `reset_state` clears it, and the harness calls it at the start of
every recording. The notebook `track3_06_reve_gru.ipynb` writes this file out and imports it; keep them in step.
"""

import json
import os

import numpy as np
import torch
import torch.nn as nn

from benchmark_utils.base_solver import CompetSolver
from braindecode.models import REVE

CAP_S = 600.0
CHANNELS = ["TP9", "AF7", "AF8", "TP10"]
IN_FS, REVE_FS, N_IN, N_REVE = 128, 200, 640, 1000
BAND = (0.5, 45.0)
EMBED = 512


def resample_fft(x, n_out):
    """Resample along time via the rfft spectrum. Pure torch: nothing is installed at evaluation."""
    n_in = x.shape[-1]
    if n_in == n_out:
        return x
    spec = torch.fft.rfft(x, dim=-1)
    out = torch.zeros(*spec.shape[:-1], n_out // 2 + 1, dtype=spec.dtype, device=x.device)
    keep = min(spec.shape[-1], out.shape[-1])
    out[..., :keep] = spec[..., :keep]
    return torch.fft.irfft(out, n=n_out, dim=-1) * (n_out / n_in)


def prepare_input(x):
    """x: (B, 4, 640) microvolts at 128 Hz -> (B, 4, 1000) for REVE. Stateless; a flat or non-finite channel becomes zeros."""
    x = torch.as_tensor(x, dtype=torch.float32)
    bad = ~torch.isfinite(x).all(-1) | (x.nan_to_num().std(-1) < 1e-3)               # (B, 4)
    x = x.nan_to_num(0.0, 0.0, 0.0)
    x = x - x.mean(-1, keepdim=True)
    spec = torch.fft.rfft(x, dim=-1)
    f = torch.fft.rfftfreq(x.shape[-1], d=1.0 / IN_FS)
    x = torch.fft.irfft(spec * ((f >= BAND[0]) & (f <= BAND[1])).to(spec.dtype), n=x.shape[-1], dim=-1)
    x = resample_fft(x, N_REVE)
    x = (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, keepdim=True, unbiased=False) + 1e-8)
    return x.masked_fill(bad[..., None], 0.0)


class ReveEncoder(nn.Module):
    """Frozen REVE-base: (B, 4, 1000) -> (B, 4, 512), averaged over the time patches of each channel."""

    def __init__(self):
        super().__init__()
        self.net = REVE(n_outputs=1, n_chans=4, n_times=N_REVE, sfreq=float(REVE_FS),
                        chs_info=[{"ch_name": c} for c in CHANNELS])
        self.net.final_layer = nn.Identity()
        for p in self.net.parameters():
            p.requires_grad_(False)

    @classmethod
    def from_hf(cls):
        enc = cls()
        enc.net = REVE.from_pretrained("brain-bzh/reve-base", n_outputs=1, n_chans=4, n_times=N_REVE,
                                       sfreq=float(REVE_FS), chs_info=[{"ch_name": c} for c in CHANNELS])
        enc.net.final_layer = nn.Identity()
        for p in enc.net.parameters():
            p.requires_grad_(False)
        return enc

    def encoder_state(self):
        return {k: v.cpu() for k, v in self.net.state_dict().items() if not k.startswith("final_layer")}

    def load_encoder_state(self, state):
        res = self.net.load_state_dict(state, strict=False)
        if res.unexpected_keys:
            raise RuntimeError(f"encoder.pt does not fit REVE: {res.unexpected_keys[:4]}")

    @torch.no_grad()
    def forward(self, x):                                       # x already prepared
        return self.net(x, return_features=True)["features"].mean(dim=2)

    @torch.no_grad()
    def tokens_at(self, x, k):
        """Tokens (B, 20, 512) after the first k transformer blocks (x already prepared)."""
        full = self.net.transformer.layers
        self.net.transformer.layers = full[:k]
        try:
            f = self.net(x, return_features=True)["features"]      # (B, 4, 5, 512)
        finally:
            self.net.transformer.layers = full
        assert f.shape[1:3] == (4, 5), f.shape
        return f.flatten(1, 2)

    @staticmethod
    def top_forward(tokens, blocks):
        """Run the remaining blocks on (B, 20, 512) tokens -> (B, 512): global average over the 20 tokens."""
        x = tokens
        for attn, ff in blocks:
            x = attn(x) + x
            x = ff(x) + x
        return x.reshape(len(x), 4, 5, EMBED).mean((1, 2))


def count_features(k):
    return np.array([k / 120.0, np.log1p(k) / 5.0], dtype=np.float32)


class FunnelGRU(nn.Module):
    """[count features, 512-vector] -> LayerNorm -> 512 -> 64 -> 32 (two shrinking layers, GELU) -> + count -> GRU -> sigmoid x 600."""

    def __init__(self, hidden=12, drop=0.3, mid=64, small=32):
        super().__init__()
        self.ln = nn.LayerNorm(EMBED)
        self.drop = nn.Dropout(drop)
        self.l1, self.l2 = nn.Linear(EMBED, mid), nn.Linear(mid, small)
        self.act = nn.GELU()
        self.gru = nn.GRU(small + 2, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)
        nn.init.constant_(self.out.bias, float(np.log(0.25 / 0.75)))        # start near 150 s

    def forward(self, x, h=None):                                # x: (B, L, 2 + 512)
        cnt, z = x[..., :2], x[..., 2:]
        z = self.act(self.l1(self.drop(self.ln(z))))
        z = self.act(self.l2(self.drop(z)))
        o, h = self.gru(torch.cat([z, cnt], -1), h)
        return CAP_S * torch.sigmoid(self.out(self.drop(o))).squeeze(-1), h


class MuseReveModel:

    def __init__(self, cfg, enc_state, head_state, in_names, device="cpu", with_encoder=True):
        self.device = device
        self.enc = None
        if with_encoder:                                 # False: only the part after the encoder (notebook fold scoring)
            self.enc = ReveEncoder()
            self.enc.load_encoder_state(enc_state)
            self.enc = self.enc.to(device).eval()
        self.head = FunnelGRU(cfg["hidden"], cfg["drop"]).to(device).eval()
        self.head.load_state_dict(head_state)
        names = [str(n).casefold() for n in (in_names or [])]
        self.src = [names.index(c.casefold()) for c in CHANNELS] if all(c.casefold() in names for c in CHANNELS) else list(range(4))
        self.reset_state()

    def reset_state(self):
        self.k = 0
        self.h = None

    @torch.no_grad()
    def predict_embedding(self, emb):
        """One window's 512-vector (mean over the REVE tokens) -> seconds. Everything downstream of the encoder."""
        v = torch.cat([torch.from_numpy(count_features(self.k)), torch.as_tensor(emb, dtype=torch.float32)])[None, None]
        self.k += 1
        y, self.h = self.head(v.to(self.device), self.h)
        return float(y.clamp(0.0, CAP_S))

    @torch.no_grad()
    def predict_window(self, x):
        e = self.enc(prepare_input(torch.as_tensor(x, dtype=torch.float32)[None]).to(self.device))[0].mean(0)
        return self.predict_embedding(e.float().cpu().numpy())

    def predict(self, X):
        X = X.detach().cpu().numpy() if hasattr(X, "detach") else np.asarray(X)
        out = np.array([self.predict_window(X[i][self.src]) for i in range(X.shape[0])], dtype=np.float32)
        return torch.from_numpy(np.nan_to_num(out, nan=CAP_S / 2, posinf=CAP_S, neginf=0.0))


class Solver(CompetSolver):

    name = "Muse-onset-REVE-GRU"

    requirements = ["pip::braindecode"]

    def load_model(self, meta):
        sub = meta["submission_dir"]
        os.environ["REVE_POSITIONS_PATH"] = str(sub)        # bundled; no download at eval
        cfg = json.loads((sub / "muse_config.json").read_text())
        enc_state = torch.load(sub / "encoder.pt", map_location="cpu", weights_only=True)
        head_state = torch.load(sub / "head.pt", map_location="cpu", weights_only=True)
        in_names = meta.get("ch_names") or [c["ch_name"] for c in (meta.get("chs_info") or [])]
        return MuseReveModel(cfg, enc_state, head_state, in_names, meta.get("device", "cpu"))
