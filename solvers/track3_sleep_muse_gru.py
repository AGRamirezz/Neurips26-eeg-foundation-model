"""Track 03 submission: seconds to first N2 from Muse EEG, causal band-power features + a small GRU regressor.

No pretrained network and no GPU; numpy only inside the model. For every 5 s window of the stream it:
  1. checks each of the four channels (TP9, AF7, AF8, TP10) for a flat or non-finite signal and ignores bad ones,
  2. computes per channel the log band powers (delta, theta, alpha, sigma, beta, gamma), three band ratios and the Hjorth
     parameters of the 0.5-30 Hz signal, then averages the valid channels inside the frontal pair (AF7, AF8) and the
     temporal pair (TP9, TP10); a pair with no valid channel borrows the other pair's values,
  3. normalises those 24 numbers causally: against the running mean and std of the EARLIER windows of this recording,
     blended with the training statistics (weight n0 windows),
  4. feeds [window count, standardised raw features, causally normalised features] to a Linear -> GRU -> Linear network whose
     hidden state carries the recording so far, and scales a sigmoid output to seconds (0-600).

The only state is the running sums, the GRU hidden state and the window count; `reset_state` clears it, and the harness calls it
at the start of every recording. The feature code is the same code the notebook `track3_05_muse_gru.ipynb` trains on (the
notebook writes this file out); keep it in step with `track3_sleep_muse_gbm.py`, which shares the feature part.
"""

import json

import numpy as np

from benchmark_utils.base_solver import CompetSolver

FS = 128
CAP_S = 600.0
CHANNELS = ["TP9", "AF7", "AF8", "TP10"]
GROUPS = [[1, 2], [0, 3]]                        # frontal (AF7, AF8), temporal (TP9, TP10)
BANDS = [("delta", 0.5, 4.0), ("theta", 4.0, 8.0), ("alpha", 8.0, 12.0),
         ("sigma", 12.0, 16.0), ("beta", 16.0, 30.0), ("gamma", 30.0, 45.0)]
N_CH_FEATS = 12                                  # 6 log powers, 3 ratios, 3 Hjorth
N_RAW = 2 * N_CH_FEATS
N_FEATURES = 1 + 5 * N_RAW                       # count, raw, z, three exponential averages of z


def _hjorth(x):
    dx = np.diff(x)
    ddx = np.diff(dx)
    v0, v1, v2 = x.var() + 1e-12, dx.var() + 1e-12, ddx.var() + 1e-12
    mob = np.sqrt(v1 / v0)
    return np.log10(v0), mob, np.sqrt(v2 / v1) / mob


class Features:
    """Per-window features: stateless part (`window`) and causal part (`step`)."""

    def __init__(self, cfg, prior_mean, prior_std):
        self.n0 = float(cfg["n0"])
        self.alphas = [1.0 / float(t) for t in cfg["taus"]]
        self.prior_mean = np.asarray(prior_mean, dtype=np.float64)
        self.prior_std = np.asarray(prior_std, dtype=np.float64)
        n = 640
        self.win = np.hanning(n)
        self.freqs = np.fft.rfftfreq(n, 1.0 / FS)
        self.band_idx = [(self.freqs >= lo) & (self.freqs < hi) for _, lo, hi in BANDS]
        self.hj_mask = (self.freqs >= 0.5) & (self.freqs <= 30.0)
        self.scale = 2.0 / (FS * (self.win ** 2).sum())
        self.reset_state()

    def reset_state(self):
        self.count = 0
        self.n_seen = 0
        self.sum = np.zeros(N_RAW)
        self.sumsq = np.zeros(N_RAW)
        self.emas = None
        self.last = self.prior_mean.copy()

    def window(self, x):
        """x: (4, 640) microvolts in the order TP9, AF7, AF8, TP10 -> (24,) raw features, or None if no channel is usable."""
        x = np.asarray(x, dtype=np.float64)
        per, ok = np.zeros((4, N_CH_FEATS)), np.zeros(4, dtype=bool)
        for c in range(4):
            s = x[c]
            if not np.isfinite(s).all() or s.std() < 1e-3:
                continue
            s = s - s.mean()
            spec = np.fft.rfft(s * self.win)
            psd = (np.abs(spec) ** 2) * self.scale
            lp = np.array([np.log10(psd[m].sum() + 1e-12) for m in self.band_idx])
            ratios = [lp[1] - lp[2], lp[0] - lp[4], np.log10((10 ** lp[1] + 10 ** lp[2]) / (10 ** lp[3] + 10 ** lp[4]))]
            bp = np.fft.irfft(np.fft.rfft(s) * self.hj_mask, n=len(s))
            per[c] = np.concatenate([lp, ratios, _hjorth(bp)])
            ok[c] = True
        if not ok.any():
            return None
        out = []
        for g in GROUPS:
            use = [c for c in g if ok[c]] or [c for c in range(4) if ok[c]]
            out.append(per[use].mean(0))
        return np.concatenate(out)

    def step(self, raw):
        """Causal part. raw is the output of `window` (or None). Returns the (N_FEATURES,) vector."""
        k = self.count
        self.count += 1
        if raw is None:
            raw = self.last
            update = False
        else:
            update = True
        self.last = raw
        w = self.n0 + self.n_seen
        mean = (self.n0 * self.prior_mean + self.sum) / w
        m2 = (self.n0 * (self.prior_std ** 2 + self.prior_mean ** 2) + self.sumsq) / w
        std = np.maximum(np.sqrt(np.maximum(m2 - mean ** 2, 0.0)), 0.2 * self.prior_std)
        z = (raw - mean) / std
        if update:
            self.sum += raw
            self.sumsq += raw ** 2
            self.n_seen += 1
        if self.emas is None:
            self.emas = [z.copy() for _ in self.alphas]
        else:
            self.emas = [e + a * (z - e) for e, a in zip(self.emas, self.alphas)]
        return np.concatenate([[k], raw, z] + self.emas)


class GRUNet:
    """numpy forward pass of  Linear -> GRU -> Linear -> 600 x sigmoid, one step at a time (PyTorch GRU gate order r, z, n)."""

    def __init__(self, a):
        self.a = {k: np.asarray(v, dtype=np.float64) for k, v in a.items() if k.startswith("net_")}
        self.H = self.a["net_w_hh"].shape[1]
        self.reset_state()

    def reset_state(self):
        self.h = np.zeros(self.H)

    @staticmethod
    def _sig(x):
        return 1.0 / (1.0 + np.exp(-x))

    def step(self, v):
        a, H = self.a, self.H
        x = np.tanh(a["net_w_in"] @ v + a["net_b_in"])
        gi = a["net_w_ih"] @ x + a["net_b_ih"]
        gh = a["net_w_hh"] @ self.h + a["net_b_hh"]
        r = self._sig(gi[:H] + gh[:H])
        z = self._sig(gi[H:2 * H] + gh[H:2 * H])
        n = np.tanh(gi[2 * H:] + r * gh[2 * H:])
        self.h = (1 - z) * n + z * self.h
        return CAP_S * self._sig(float(a["net_w_out"] @ self.h + a["net_b_out"]))


def net_input(v, prior_mean, prior_std):
    """Feature vector from Features.step (count, raw, z) -> network input: count scaled, standardised raw, z."""
    k, raw, z = v[0], v[1:1 + N_RAW], v[1 + N_RAW:1 + 2 * N_RAW]
    return np.concatenate([[k / 120.0, np.log1p(k) / 5.0], (raw - prior_mean) / prior_std, np.clip(z, -8, 8)])


class MuseOnsetModel:

    def __init__(self, cfg, state, in_names):
        self.feats = Features(cfg, state["prior_mean"], state["prior_std"])
        self.net = GRUNet(state)
        names = [str(n).casefold() for n in (in_names or [])]
        if all(c.casefold() in names for c in CHANNELS):
            self.src = [names.index(c.casefold()) for c in CHANNELS]
        else:
            self.src = list(range(4))                    # unknown names: assume the stated order
        self.reset_state()

    def reset_state(self):
        self.feats.reset_state()
        self.net.reset_state()

    def predict_window(self, x):
        v = self.feats.step(self.feats.window(x))
        return float(np.clip(self.net.step(net_input(v, self.feats.prior_mean, self.feats.prior_std)), 0.0, CAP_S))

    def predict(self, X):
        X = np.asarray(X.detach().cpu().numpy() if hasattr(X, "detach") else X, dtype=np.float64)
        out = np.array([self.predict_window(X[i][self.src]) for i in range(X.shape[0])], dtype=np.float32)
        out = np.nan_to_num(out, nan=CAP_S / 2, posinf=CAP_S, neginf=0.0)
        try:
            import torch
            return torch.from_numpy(out)
        except ImportError:
            return out


class Solver(CompetSolver):

    name = "Muse-onset-GRU"

    requirements = []

    def load_model(self, meta):
        sub = meta["submission_dir"]
        cfg = json.loads((sub / "muse_config.json").read_text())
        with np.load(sub / "muse_state.npz") as z:
            state = {k: z[k] for k in z.files}
        in_names = meta.get("ch_names") or [c["ch_name"] for c in meta.get("chs_info", [])]
        return MuseOnsetModel(cfg, state, in_names)
