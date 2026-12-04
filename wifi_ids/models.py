"""
models.py -- the three detectors that are compared.

  1. RuleIDS          classic signature/threshold IDS (what a Snort/WIPS rule does)
  2. TransformerIDS   ordinary Transformer, no looping            (baseline)
  3. OpenMythosIDS    OpenMythos recurrent-depth model            (the project)

The two neural models receive the same input (a window of 32 seconds x 9 features)
and give the same output (3 scores: Normal / Deauth flood / Rogue AP).

NOTHING in the OpenMythos repository is modified. OpenMythosIDS imports the model's
own building blocks (prelude, recurrent block, coda) and only adds a small input layer
in front and a small classifier on top.
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from open_mythos.main import MythosConfig, OpenMythos  # noqa: E402

N_CLASSES = 3


# ---------------------------------------------------------------- shared pieces
def pool(h):
    """(B, T, D) -> (B, 2D): average over time and strongest value over time.
    The max part helps to notice SHORT bursts such as a few seconds of deauth frames."""
    return torch.cat([h.mean(1), h.max(1).values], dim=-1)


def make_head(dim, n_classes):
    return nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, n_classes))


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# ------------------------------------------------------------------ OpenMythos
class OpenMythosIDS(nn.Module):
    """
    seconds x features --Linear--> vectors
        -> Prelude (1 normal Transformer block, runs once)
        -> Recurrent block (ONE block reused `loops` times, MoE feed-forward,
                            stable injection, ACT halting)       <- the OpenMythos idea
        -> Coda (1 normal Transformer block, runs once)
        -> pool over time -> small classifier -> 3 scores
    Attention has no causal mask: the detector may look at the whole 32-second window.
    """

    def __init__(self, n_features, n_classes=N_CLASSES, dim=64, n_heads=4, n_kv_heads=2,
                 loops=4, n_experts=4, n_shared=1, top_k=2, expert_dim=48,
                 lora_rank=4, max_len=64):
        super().__init__()
        cfg = MythosConfig(
            vocab_size=8, dim=dim, n_heads=n_heads, n_kv_heads=n_kv_heads,
            max_seq_len=max_len, max_loop_iters=loops, prelude_layers=1, coda_layers=1,
            attn_type="gqa", n_experts=n_experts, n_shared_experts=n_shared,
            n_experts_per_tok=top_k, expert_dim=expert_dim, lora_rank=lora_rank,
            rope_theta=10000.0, dropout=0.0,
        )
        core = OpenMythos(cfg)                       # we only borrow its blocks
        self.cfg, self.loops = cfg, loops
        self.in_proj = nn.Linear(n_features, dim)
        self.prelude, self.recurrent = core.prelude, core.recurrent
        self.coda, self.norm = core.coda, core.norm
        self.register_buffer("freqs", core.freqs_cis[:max_len].clone())
        self.head = make_head(dim, n_classes)

    def forward(self, x, n_loops=None):
        f = self.freqs[: x.shape[1]]
        h = self.in_proj(x)
        for blk in self.prelude:
            h = blk(h, f, None, None)
        e = h                                        # encoded input, re-injected every loop
        h = self.recurrent(h, e, f, None, n_loops or self.loops, None)
        for blk in self.coda:
            h = blk(h, f, None, None)
        return self.head(pool(self.norm(h)))


# ------------------------------------------------------------------- baseline
def sinusoid(max_len, dim):
    pe = torch.zeros(max_len, dim)
    pos = torch.arange(max_len).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


class TransformerIDS(nn.Module):
    """Standard Transformer encoder: n_layers DIFFERENT layers, each used once."""

    def __init__(self, n_features, n_classes=N_CLASSES, dim=64, n_heads=4,
                 n_layers=4, ff=128, max_len=64):
        super().__init__()
        self.in_proj = nn.Linear(n_features, dim)
        self.register_buffer("pe", sinusoid(max_len, dim))
        layer = nn.TransformerEncoderLayer(dim, n_heads, ff, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = make_head(dim, n_classes)

    def forward(self, x, n_loops=None):
        h = self.in_proj(x) + self.pe[: x.shape[1]]
        return self.head(pool(self.norm(self.enc(h))))


def match_baseline(target_params, n_features, dim=64, n_heads=4, n_layers=4):
    """Pick the feed-forward width so the baseline has (almost) the same number of
    parameters as OpenMythosIDS. Fair comparison = same model size."""
    best = None
    for ff in range(8, 2048, 4):
        m = TransformerIDS(n_features, dim=dim, n_heads=n_heads, n_layers=n_layers, ff=ff)
        gap = abs(count_params(m) - target_params)
        if best is None or gap < best[0]:
            best = (gap, ff)
    return best[1]


# ------------------------------------------------------------------ metrics
def confusion(y, pred, k=N_CLASSES):
    m = np.zeros((k, k), dtype=np.int64)
    for a, b in zip(y, pred):
        m[a, b] += 1
    return m


def scores(y, pred):
    """accuracy, macro-F1, per-class recall / precision, confusion matrix."""
    cm = confusion(y, pred)
    tp = np.diag(cm).astype(float)
    rec = tp / np.maximum(cm.sum(1), 1)
    prec = tp / np.maximum(cm.sum(0), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return dict(acc=float(tp.sum() / cm.sum()), macro_f1=float(f1.mean()),
                recall=rec.tolist(), precision=prec.tolist(), cm=cm.tolist(),
                false_alarm=float(1.0 - rec[0]))


# ----------------------------------------------------------- classic rule IDS
class RuleIDS:
    """
    Two threshold rules, exactly like a signature-based wireless IDS:
        rule 1  'ROGUE' : some second has >= theta_r beacons for our SSID from an unknown BSSID
        rule 2  'DEAUTH': some second has >= theta_d deauth/disassoc frames
    The two thresholds are tuned on the training windows (best macro-F1).
    The rogue rule is checked first because an unknown BSSID is stronger evidence.
    """
    D_GRID = [5, 10, 15, 20, 25, 30, 40, 50, 75, 100]
    R_GRID = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]

    @staticmethod
    def _decide(dmax, rmax, td, tr):
        return np.where(rmax >= tr, 2, np.where(dmax >= td, 1, 0))

    def fit(self, X, y):
        dmax, rmax = X[:, :, 5].max(1), X[:, :, 8].max(1)
        best = (-1, None, None)
        for td in self.D_GRID:
            for tr in self.R_GRID:
                f1 = scores(y, self._decide(dmax, rmax, td, tr))["macro_f1"]
                if f1 > best[0]:
                    best = (f1, td, tr)
        _, self.theta_d, self.theta_r = best
        return self

    def predict(self, X):
        return self._decide(X[:, :, 5].max(1), X[:, :, 8].max(1), self.theta_d, self.theta_r)
