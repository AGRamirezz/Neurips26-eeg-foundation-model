"""Track 02 submission: EEGNet classifying cued mental commands.

Status: warm-up baseline, superseded by the REVE and covariance solvers; no sealed score recorded.

The model follows the organisers' `eegnet.py` baseline (braindecode EEGNet,
cross-entropy). The weights come from `track2_02_eegnet.ipynb`, trained on
PROTEUS (NEMAR nm000290) windows made with the harness's own preprocessing.
A zip may hold several copies trained from different seeds; their class
probabilities are averaged before the argmax.

The streaming contract (warm-up and sealed): windows reach `predict` one at a
time (`B = 1`) within each participant x session, and
each session runs on a fresh `copy.deepcopy` of this model after calling its
optional `reset_state()`. `reset_state` clears the optional running
per-channel mean/variance kept by the per-window standardizer, which is the
only state this submission keeps.

Inputs are matched to the training electrodes by name: extra electrodes are
ignored, missing ones are filled with zeros, and it raises if none match. The
class count is fixed by training (three on the warm-up), so it also raises if
the harness asks for a different number of classes.
"""

import json

import torch
import torch.nn.functional as F

from benchmark_utils.base_solver import CompetSolver
from braindecode.models import EEGNet


def resample_fft(x, n_out):
    """Resample along time via the rfft spectrum. Pure torch, since nothing is
    installed at evaluation."""
    n_in = x.shape[-1]
    if n_in == n_out:
        return x
    spec = torch.fft.rfft(x.float(), dim=-1)
    out = torch.zeros(
        *spec.shape[:-1], n_out // 2 + 1, dtype=spec.dtype, device=x.device
    )
    keep = min(spec.shape[-1], out.shape[-1])
    out[..., :keep] = spec[..., :keep]
    return torch.fft.irfft(out, n=n_out, dim=-1) * (n_out / n_in)


class ChannelMatchedClassifier:

    def __init__(self, cfg, in_names, in_sfreq, device):
        self.device = device
        self.n_times = int(cfg["n_times"])
        self.sfreq = float(cfg["sfreq"])
        self.in_sfreq = float(in_sfreq)
        self.nets = [
            EEGNet(
                n_chans=len(cfg["channels"]), n_outputs=int(cfg["n_classes"]),
                n_times=self.n_times, drop_prob=float(cfg["dropout"]),
                F1=int(cfg.get("f1", 8)),
            ).to(device).eval()
            for _ in cfg["weight_files"]
        ]

        lookup = {name.casefold(): i for i, name in enumerate(in_names)}
        self.src = [lookup.get(name.casefold(), -1) for name in cfg["channels"]]
        missing = [n for n, i in zip(cfg["channels"], self.src) if i < 0]
        print(
            f"[EEGNet-BCI] matched {len(self.src) - len(missing)}/{len(self.src)} "
            f"training channels by name among {len(in_names)} inputs; "
            f"zero-filled: {missing if missing else 'none'}"
        )
        if len(missing) == len(self.src):
            raise RuntimeError(
                f"no training channel found in the input: {list(in_names)[:8]}"
            )
        # Running per-channel mean/variance over the current session, reset by
        # reset_state(). Only set when the harness reports a channel count we
        # can standardize (it always does: meta["n_chans"]).
        self.adapt_mean = None
        self.adapt_var = None
        self.adapt_count = 0

    def reset_state(self):
        self.adapt_mean = None
        self.adapt_var = None
        self.adapt_count = 0

    def _standardize(self, x):
        # Per-window per-channel standardization, the training-time pipeline.
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(var + 1e-8)

    @torch.no_grad()
    def predict(self, X):
        X = torch.as_tensor(X, dtype=torch.float32).to(self.device)
        out = torch.zeros(X.shape[0], len(self.src), X.shape[-1], device=self.device)
        for dst, src in enumerate(self.src):
            if src >= 0:
                out[:, dst] = X[:, src]
        # Match the training rate and window length. At the harness's own
        # settings both are no-ops.
        if self.in_sfreq != self.sfreq:
            out = resample_fft(
                out, int(round(out.shape[-1] * self.sfreq / self.in_sfreq))
            )
        if out.shape[-1] > self.n_times:
            out = out[..., : self.n_times]
        elif out.shape[-1] < self.n_times:
            out = F.pad(out, (0, self.n_times - out.shape[-1]))
        out = self._standardize(out)
        probs = torch.stack([net(out).softmax(-1) for net in self.nets]).mean(0)
        return probs.argmax(-1)


class Solver(CompetSolver):

    name = "EEGNet-BCI"

    requirements = ["pip::braindecode"]

    def load_model(self, meta):
        sub = meta["submission_dir"]
        cfg = json.loads((sub / "bci_eegnet_config.json").read_text())
        if meta.get("n_classes") not in (None, cfg["n_classes"]):
            raise RuntimeError(
                f"trained for {cfg['n_classes']} classes, harness asks for "
                f"{meta['n_classes']}"
            )
        in_names = meta.get("ch_names") or [c["ch_name"] for c in meta["chs_info"]]
        model = ChannelMatchedClassifier(cfg, in_names, meta["sfreq"], meta["device"])
        for net, name in zip(model.nets, cfg["weight_files"]):
            state = torch.load(
                sub / name, map_location=meta["device"], weights_only=True
            )
            net.load_state_dict(state)
        return model
