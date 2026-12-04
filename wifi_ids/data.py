"""
data.py -- synthetic 802.11 traffic windows for a wireless intrusion-detection experiment.

WHAT ONE SAMPLE IS
    A "window" is 32 consecutive seconds seen by a monitor-mode sniffer.
    For every second (a "slot") we keep 9 numbers (the features):

      beacon        beacons sent by the legitimate (whitelisted) access points
      probe_req     probe requests (clients looking for networks)
      probe_resp    probe responses
      auth          authentication frames
      assoc         association frames
      deauth        deauthentication + disassociation frames
      data          data frames
      rssi_max      strongest signal (dBm) heard for the protected SSID
      rogue_beacon  beacons advertising OUR SSID from a BSSID that is NOT whitelisted

THREE CLASSES
    0 Normal        background traffic (+ harmless events that LOOK suspicious)
    1 Deauth flood  attacker spams deauth frames; clients lose data and reconnect
    2 Rogue AP      evil-twin: an unknown BSSID beacons our SSID, often with stronger signal

IMPORTANT HONESTY NOTE
    The data is generated from simple assumptions written in this file. It is NOT a
    capture of real traffic. Results compare detectors with each other; they do not
    prove performance on a real network.

Run  `python wifi_ids/data.py --preview`  to draw example windows (needs matplotlib).
"""
import argparse
from pathlib import Path

import numpy as np

CLASSES = ["Normal", "Deauth flood", "Rogue AP"]
FEATURES = ["beacon", "probe_req", "probe_resp", "auth", "assoc",
            "deauth", "data", "rssi_max", "rogue_beacon"]
T = 32                       # slots (seconds) per window
F = len(FEATURES)            # 9 features per slot
COUNT_COLS = [0, 1, 2, 3, 4, 5, 6, 8]   # frame counters (all except rssi_max)
IDX = {n: i for i, n in enumerate(FEATURES)}

# Attack strength ranges (frames per second while the attack is active)
STD_DEAUTH = (8.0, 300.0)        # ordinary flood (weakest ones overlap harmless bursts)
STD_ROGUE = (3.0, 25.0)          # ordinary evil twin beaconing
STEALTH_DEAUTH = (2.0, 6.0)      # "low and slow" flood
STEALTH_ROGUE = (1.0, 2.5)       # quiet evil twin


def _loguniform(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


# ----------------------------------------------------------------- background
def _background(rng):
    """Normal traffic: Poisson counts around per-window rates."""
    n_ap = int(rng.integers(2, 5))                    # 2-4 legitimate APs in range
    probe = rng.uniform(2, 8)
    auth = rng.uniform(0.2, 1.0)
    assoc = auth * rng.uniform(0.6, 1.0)
    # data traffic is bursty: log-rate follows a slow random walk
    walk = np.zeros(T)
    for t in range(1, T):
        walk[t] = 0.8 * walk[t - 1] + rng.normal(0, 0.25)
    data_rate = np.exp(rng.uniform(np.log(50), np.log(800)) + walk)
    rssi0 = rng.uniform(-72, -45)

    X = np.zeros((T, F))
    X[:, IDX["beacon"]] = rng.poisson(10.0 * n_ap, T)       # ~10 beacons/s per AP
    X[:, IDX["probe_req"]] = rng.poisson(probe, T)
    X[:, IDX["probe_resp"]] = rng.poisson(probe * 0.5, T)
    X[:, IDX["auth"]] = rng.poisson(auth, T)
    X[:, IDX["assoc"]] = rng.poisson(assoc, T)
    X[:, IDX["deauth"]] = rng.poisson(0.2, T)
    X[:, IDX["data"]] = rng.poisson(data_rate)
    X[:, IDX["rssi_max"]] = rssi0 + rng.normal(0, 2, T)
    return X


# ----------------------------------------------------------- harmless look-alikes
BENIGN_EVENTS = ["storm", "ap_restart", "neighbor_ssid", "client_leave", "rssi_step"]
BENIGN_PROB = {"storm": 0.12, "ap_restart": 0.08, "neighbor_ssid": 0.06,
               "client_leave": 0.25, "rssi_step": 0.10}


def _benign_events(rng, X, force=None):
    """Harmless events that resemble attacks. Applied to ALL classes with the
    same probabilities, so a detector cannot use 'no events' as a shortcut."""
    def on(name):
        return (name in force) if force is not None else rng.random() < BENIGN_PROB[name]

    if on("storm"):          # many clients join at once (e.g. start of a lecture)
        s, d = int(rng.integers(3, T - 6)), int(rng.integers(3, 7))
        X[s:s + d, IDX["auth"]] += rng.poisson(rng.uniform(8, 30), d)
        X[s:s + d, IDX["assoc"]] += rng.poisson(rng.uniform(8, 30), d)
        X[s:s + d, IDX["probe_req"]] += rng.poisson(rng.uniform(10, 40), d)
        X[s:s + d, IDX["data"]] *= rng.uniform(1.2, 2.0)
    if on("ap_restart"):     # AP reboots: deauth burst, beacons vanish, clients reconnect
        s, d = int(rng.integers(4, T - 12)), int(rng.integers(3, 9))
        X[s, IDX["deauth"]] += rng.poisson(rng.uniform(5, 40))
        X[s:s + d, IDX["beacon"]] = 0
        X[s:s + d, IDX["probe_resp"]] = 0
        X[s:s + d, IDX["data"]] = rng.poisson(3, d)
        e = min(T, s + d + 3)
        n = e - (s + d)
        X[s + d:e, IDX["auth"]] += rng.poisson(rng.uniform(5, 20), n)
        X[s + d:e, IDX["assoc"]] += rng.poisson(rng.uniform(5, 20), n)
    if on("neighbor_ssid"):  # a phone hotspot / neighbour using the same SSID name
        s = int(rng.integers(0, T - 5))
        d = int(rng.integers(5, min(20, T - s) + 1))
        X[s:s + d, IDX["rogue_beacon"]] += rng.poisson(rng.uniform(0.5, 5.0), d)
    if on("client_leave"):   # a few clients disconnect normally
        k = int(rng.integers(1, 4))
        idx = rng.choice(T, k, replace=False)
        X[idx, IDX["deauth"]] += rng.poisson(rng.uniform(1, 4), k)
    if on("rssi_step"):      # environment change moves the signal level
        s = int(rng.integers(4, T - 4))
        X[s:, IDX["rssi_max"]] += rng.choice([-1, 1]) * rng.uniform(6, 12)


# ----------------------------------------------------------------------- attacks
def _deauth_flood(rng, X, rate_range):
    s0 = int(rng.integers(3, T - 8))
    d = int(rng.integers(8, T - s0 + 1))
    rate = _loguniform(rng, *rate_range)
    X[s0:s0 + d, IDX["deauth"]] += rng.poisson(rate * rng.uniform(0.6, 1.4, d))
    strength = min(1.0, rate / 100.0)                 # weak floods hurt clients less
    X[s0 + 1:s0 + d, IDX["data"]] *= 1.0 - strength * rng.uniform(0.4, 0.85)
    e = min(T, s0 + d + 1)
    n = e - (s0 + 1)
    if n > 0:                                         # clients try to reconnect
        k = rng.uniform(2, 10) * strength
        for col in ("auth", "assoc", "probe_req"):
            X[s0 + 1:e, IDX[col]] += rng.poisson(k, n)


def _rogue_ap(rng, X, rate_range):
    s0 = int(rng.integers(3, T - 10))
    d = T - s0 if rng.random() < 0.6 else int(rng.integers(10, T - s0 + 1))
    rate = _loguniform(rng, *rate_range)
    sl = slice(s0, s0 + d)
    X[sl, IDX["rogue_beacon"]] += rng.poisson(rate * rng.uniform(0.7, 1.3, d))
    legit = X[sl, IDX["rssi_max"]].copy()
    rogue = legit.mean() + rng.uniform(-8, 18) + rng.normal(0, 2, d)   # may be stronger
    X[sl, IDX["rssi_max"]] = np.maximum(legit, rogue)
    X[sl, IDX["auth"]] += rng.poisson(rng.uniform(0.5, 3), d)          # lured clients
    X[sl, IDX["assoc"]] += rng.poisson(rng.uniform(0.5, 3), d)
    X[sl, IDX["probe_resp"]] += rng.poisson(rng.uniform(1, 5), d)
    if rng.random() < 0.25:                                            # deauth lure first
        k = int(rng.integers(2, 5))
        X[s0:s0 + k, IDX["deauth"]] += rng.poisson(rng.uniform(5, 40), min(k, T - s0))


# ---------------------------------------------------------------------- datasets
def make_window(label, rng, deauth_range=STD_DEAUTH, rogue_range=STD_ROGUE, force=None):
    X = _background(rng)
    _benign_events(rng, X, force)
    if label == 1:
        _deauth_flood(rng, X, deauth_range)
    elif label == 2:
        _rogue_ap(rng, X, rogue_range)
    drop = rng.random(T) < 0.02                       # sniffer occasionally loses a second
    X[np.ix_(drop, COUNT_COLS)] = 0
    X[:, COUNT_COLS] = np.maximum(X[:, COUNT_COLS], 0)
    return X


def make_dataset(n, seed, probs=(0.5, 0.25, 0.25),
                 deauth_range=STD_DEAUTH, rogue_range=STD_ROGUE):
    rng = np.random.default_rng(seed)
    y = rng.choice(3, size=n, p=probs)
    X = np.stack([make_window(int(c), rng, deauth_range, rogue_range) for c in y])
    return X.astype(np.float32), y.astype(np.int64)


def make_attack_set(kind, rate, n, seed):
    """n windows of ONE attack whose rate is within +-25% of `rate` (for the rate sweep)."""
    rng = np.random.default_rng(seed)
    lo, hi = rate / 1.25, rate * 1.25
    label = 1 if kind == "deauth" else 2
    kw = dict(deauth_range=(lo, hi)) if kind == "deauth" else dict(rogue_range=(lo, hi))
    X = np.stack([make_window(label, rng, **kw) for _ in range(n)])
    return X.astype(np.float32), np.full(n, label, dtype=np.int64)


# ---------------------------------------------------------------- preprocessing
def to_features(X):
    """log(1+x) for counters (rates span 3 orders of magnitude), rssi scaled."""
    Z = X.copy()
    Z[..., COUNT_COLS] = np.log1p(Z[..., COUNT_COLS])
    Z[..., IDX["rssi_max"]] = (Z[..., IDX["rssi_max"]] + 60.0) / 10.0
    return Z


class Standardizer:
    """Zero mean / unit variance per feature, fitted on TRAINING data only."""
    def fit(self, Z):
        flat = Z.reshape(-1, Z.shape[-1])
        self.mean, self.std = flat.mean(0), flat.std(0) + 1e-6
        return self

    def __call__(self, Z):
        return ((Z - self.mean) / self.std).astype(np.float32)


# ---------------------------------------------------------------------- preview
def preview(out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(7)
    cases = [
        ("Normal", make_window(0, rng, force=[])),
        ("Normal + AP restart\n(harmless look-alike)", make_window(0, rng, force=["ap_restart"])),
        ("Deauth flood", make_window(1, rng, force=[])),
        ("Rogue AP (evil twin)", make_window(2, rng, force=[])),
    ]
    rows = ["beacon", "deauth", "data", "rogue_beacon", "rssi_max"]
    fig, axes = plt.subplots(len(rows), len(cases), figsize=(12, 8), sharex=True,
                             constrained_layout=True)
    for j, (title, X) in enumerate(cases):
        axes[0, j].set_title(title, fontsize=10)
        for i, name in enumerate(rows):
            ax = axes[i, j]
            ax.plot(X[:, IDX[name]], lw=1.4, color="#2e86ab")
            if j == 0:
                ax.set_ylabel(name, fontsize=9)
            ax.tick_params(labelsize=8)
        axes[-1, j].set_xlabel("second", fontsize=9)
    fig.suptitle("Synthetic 802.11 windows: one example per case (32 one-second slots)")
    out = Path(out_dir) / "fig_traffic_examples.png"
    fig.savefig(out, dpi=180)
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    a = ap.parse_args()
    res = Path(__file__).resolve().parent / "results"
    res.mkdir(exist_ok=True)
    X, y = make_dataset(2000, seed=0)
    print("windows:", X.shape, "(windows, seconds, features)")
    print("class counts:", {c: int((y == i).sum()) for i, c in enumerate(CLASSES)})
    if a.preview:
        preview(res)
