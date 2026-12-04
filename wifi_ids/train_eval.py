"""
train_eval.py -- train, test and compare the three wireless-attack detectors.

    .venv/Scripts/python.exe wifi_ids/train_eval.py --quick      (smoke test, ~1-2 min)
    .venv/Scripts/python.exe wifi_ids/train_eval.py              (full run, 3 seeds)

Experiments
  E1  Detection quality on a normal test set          (accuracy, macro-F1, false alarms)
  E2  "Low and slow" attacks the models never saw     (attacker lowers the rate to hide)
  E3  Detection rate versus attack rate               (how quiet can the attacker be?)
  E4  Loop count at test time (OpenMythos only)       (does extra 'thinking' help?)

Outputs are written to wifi_ids/results/.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from data import (CLASSES, F, STEALTH_DEAUTH, STEALTH_ROGUE, Standardizer,  # noqa: E402
                  make_attack_set, make_dataset, to_features)
from models import (OpenMythosIDS, RuleIDS, TransformerIDS, count_params,  # noqa: E402
                    match_baseline, scores)

RES = HERE / "results"
RES.mkdir(exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="tiny run to test the pipeline")
ap.add_argument("--seeds", type=int, default=3, help="independent trainings per model")
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--train-size", type=int, default=3000)
ap.add_argument("--val-size", type=int, default=800)
ap.add_argument("--test-size", type=int, default=3000)
ap.add_argument("--stealth-size", type=int, default=1500)
ap.add_argument("--sweep-n", type=int, default=200, help="windows per point in the rate sweep")
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--train-loops", type=int, default=4, help="OpenMythos loops while training")
ap.add_argument("--data-seed", type=int, default=123)
ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = PyTorch default)")
args = ap.parse_args()

LOOPS = [1, 2, 3, 4, 6, 8, 12]
DEAUTH_RATES = [2, 4, 8, 16, 32, 64, 128, 256]
ROGUE_RATES = [1, 2, 3, 5, 8, 16, 32]
if args.quick:
    args.seeds, args.epochs = 1, 3
    args.train_size, args.val_size, args.test_size = 800, 300, 600
    args.stealth_size, args.sweep_n = 300, 40
    LOOPS, DEAUTH_RATES, ROGUE_RATES = [1, 4, 8], [4, 32, 256], [2, 8, 32]
if args.threads:
    torch.set_num_threads(args.threads)

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


# ------------------------------------------------------------------- data
log("generating synthetic traffic ...")
d = args.data_seed
Xtr_raw, ytr = make_dataset(args.train_size, d)
Xva_raw, yva = make_dataset(args.val_size, d + 1)
Xte_raw, yte = make_dataset(args.test_size, d + 2)
Xst_raw, yst = make_dataset(args.stealth_size, d + 3,
                            deauth_range=STEALTH_DEAUTH, rogue_range=STEALTH_ROGUE)
sweeps = {}
for kind, rates in (("deauth", DEAUTH_RATES), ("rogue", ROGUE_RATES)):
    sweeps[kind] = {r: make_attack_set(kind, r, args.sweep_n, d + 100 + r) for r in rates}

std = Standardizer().fit(to_features(Xtr_raw))          # statistics from TRAINING data only


def tens(X):
    return torch.from_numpy(std(to_features(X)))


Xtr, Xva, Xte, Xst = map(tens, (Xtr_raw, Xva_raw, Xte_raw, Xst_raw))
ytr_t, yva_t = torch.from_numpy(ytr), torch.from_numpy(yva)
sweep_t = {k: {r: (tens(X), y) for r, (X, y) in v.items()} for k, v in sweeps.items()}


# ------------------------------------------------------------- train / eval
@torch.no_grad()
def predict(model, X, n_loops=None, bs=256):
    model.eval()
    return torch.cat([model(X[i:i + bs], n_loops).argmax(1) for i in range(0, len(X), bs)]).numpy()


@torch.no_grad()
def predict_counting(model, X, n_loops, bs=256):
    """Same as predict, also returns how many loops REALLY ran (ACT may stop early)."""
    calls = [0]
    hook = model.recurrent.act.register_forward_hook(lambda m, i, o: calls.__setitem__(0, calls[0] + 1))
    pred = predict(model, X, n_loops, bs)
    hook.remove()
    return pred, calls[0] / math.ceil(len(X) / bs)


def train(model, name, seed):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps = args.epochs * math.ceil(len(Xtr) / args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    best, hist = (-1.0, None), []
    for ep in range(args.epochs):
        t = time.time()
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        tot = 0.0
        for i in range(0, len(Xtr), args.batch):
            idx = perm[i:i + args.batch]
            loss = Fn.cross_entropy(model(Xtr[idx]), ytr_t[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        vf1 = scores(yva, predict(model, Xva))["macro_f1"]
        hist.append(dict(epoch=ep + 1, loss=tot / len(Xtr), val_f1=vf1))
        if vf1 > best[0]:                                  # keep the best epoch (by validation)
            best = (vf1, {k: v.clone() for k, v in model.state_dict().items()})
        log(f"{name:<22} epoch {ep + 1:02d}/{args.epochs}  loss {tot / len(Xtr):.4f}  "
            f"val macro-F1 {vf1:.4f}  ({time.time() - t:.1f}s)")
    model.load_state_dict(best[1])
    return hist


def evaluate_nn(model, is_om):
    out = {"standard": scores(yte, predict(model, Xte)),
           "stealth": scores(yst, predict(model, Xst))}
    fa_pred = predict(model, Xte)
    out["rate_sweep"] = {}
    for kind, rates in sweeps.items():
        rec = []
        for r in rates:
            X, y = sweep_t[kind][r]
            rec.append(float((predict(model, X) == y).mean()))
        out["rate_sweep"][kind] = rec
    if is_om:
        out["loop_sweep"] = {}
        for n in LOOPS:
            p1, eff = predict_counting(model, Xte, n)
            p2 = predict(model, Xst, n)
            out["loop_sweep"][n] = dict(standard=scores(yte, p1), stealth=scores(yst, p2),
                                        effective_loops=eff)
    return out


# ------------------------------------------------------------- run everything
log("fitting the rule-based detector ...")
rule = RuleIDS().fit(Xtr_raw, ytr)
rule_res = {"standard": scores(yte, rule.predict(Xte_raw)),
            "stealth": scores(yst, rule.predict(Xst_raw)),
            "thresholds": dict(deauth_per_second=rule.theta_d, rogue_beacons_per_second=rule.theta_r),
            "rate_sweep": {k: [float((rule.predict(sweeps[k][r][0]) == sweeps[k][r][1]).mean())
                               for r in rates] for k, rates in
                           (("deauth", DEAUTH_RATES), ("rogue", ROGUE_RATES))}}
log(f"rule thresholds: deauth >= {rule.theta_d}/s, rogue beacons >= {rule.theta_r}/s | "
    f"test macro-F1 {rule_res['standard']['macro_f1']:.3f}")

per_seed = {"OpenMythos": [], "Transformer": []}
hists = {"OpenMythos": [], "Transformer": []}
params = {}
ff = None
for seed in range(args.seeds):
    torch.manual_seed(seed)
    om = OpenMythosIDS(F, loops=args.train_loops)
    if ff is None:
        ff = match_baseline(count_params(om), F)
        params = dict(OpenMythos=count_params(om),
                      Transformer=count_params(TransformerIDS(F, ff=ff)), ff=ff)
        log(f"parameters: OpenMythos {params['OpenMythos']:,}  Transformer {params['Transformer']:,} "
            f"(baseline feed-forward width {ff})")
    torch.manual_seed(seed)
    tf = TransformerIDS(F, ff=ff)
    for name, model, is_om in (("OpenMythos", om, True), ("Transformer", tf, False)):
        t = time.time()
        hists[name].append(train(model, f"{name} seed {seed}", seed))
        res = evaluate_nn(model, is_om)
        res["train_seconds"] = time.time() - t
        per_seed[name].append(res)
        log(f"{name} seed {seed}: test macro-F1 {res['standard']['macro_f1']:.4f}  "
            f"stealth macro-F1 {res['stealth']['macro_f1']:.4f}")

# ----------------------------------------------------------- aggregate
def ms(vals):
    a = np.array(vals, dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def agg(name, path):
    """mean/std over seeds of a nested value picked by `path` (list of keys)."""
    vals = []
    for r in per_seed[name]:
        v = r
        for k in path:
            v = v[k]
        vals.append(v)
    return vals


summary = {}
for name in ("OpenMythos", "Transformer"):
    summary[name] = dict(
        params=params[name],
        macro_f1=ms(agg(name, ["standard", "macro_f1"])),
        acc=ms(agg(name, ["standard", "acc"])),
        false_alarm=ms(agg(name, ["standard", "false_alarm"])),
        recall_deauth=ms([r["standard"]["recall"][1] for r in per_seed[name]]),
        recall_rogue=ms([r["standard"]["recall"][2] for r in per_seed[name]]),
        stealth_f1=ms(agg(name, ["stealth", "macro_f1"])),
        stealth_recall_deauth=ms([r["stealth"]["recall"][1] for r in per_seed[name]]),
        stealth_recall_rogue=ms([r["stealth"]["recall"][2] for r in per_seed[name]]),
        train_seconds=ms(agg(name, ["train_seconds"])),
    )
r = rule_res
summary["Rule-based"] = dict(
    params=0, macro_f1=(r["standard"]["macro_f1"], 0.0), acc=(r["standard"]["acc"], 0.0),
    false_alarm=(r["standard"]["false_alarm"], 0.0),
    recall_deauth=(r["standard"]["recall"][1], 0.0), recall_rogue=(r["standard"]["recall"][2], 0.0),
    stealth_f1=(r["stealth"]["macro_f1"], 0.0),
    stealth_recall_deauth=(r["stealth"]["recall"][1], 0.0),
    stealth_recall_rogue=(r["stealth"]["recall"][2], 0.0), train_seconds=(0.0, 0.0))

loop_summary = {}
for n in LOOPS:
    pick = lambda split, key: [x["loop_sweep"][n][split][key] for x in per_seed["OpenMythos"]]
    loop_summary[n] = dict(
        standard_f1=ms(pick("standard", "macro_f1")), stealth_f1=ms(pick("stealth", "macro_f1")),
        effective_loops=ms([x["loop_sweep"][n]["effective_loops"] for x in per_seed["OpenMythos"]]))

rate_summary = {k: {"rates": rates,
                    "Rule-based": rule_res["rate_sweep"][k]}
                for k, rates in (("deauth", DEAUTH_RATES), ("rogue", ROGUE_RATES))}
for name in ("OpenMythos", "Transformer"):
    for k in ("deauth", "rogue"):
        arr = np.array([x["rate_sweep"][k] for x in per_seed[name]])
        rate_summary[k][name] = dict(mean=arr.mean(0).tolist(),
                                     std=(arr.std(0, ddof=1) if len(arr) > 1 else np.zeros(arr.shape[1])).tolist())

out = dict(args=vars(args), params=params, rule=rule_res, summary=summary,
           loop_summary={str(k): v for k, v in loop_summary.items()}, rate_summary=rate_summary,
           per_seed=per_seed, histories=hists, total_seconds=time.time() - T0)
(RES / "results.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")

# ----------------------------------------------------------- text summary
lines = []
P = lines.append
P("=" * 100)
P(f"SUMMARY  ({args.seeds} seed(s), {args.epochs} epochs, train/test windows {args.train_size}/{args.test_size})")
P("=" * 100)
P(f"{'detector':<13}{'params':>9}{'macro-F1':>14}{'false alarm':>14}{'Deauth rec':>14}{'Rogue rec':>14}"
  f"{'stealth Deauth':>16}{'stealth Rogue':>15}")
for n in ("Rule-based", "Transformer", "OpenMythos"):
    s = summary[n]
    f = lambda k: f"{s[k][0] * 100:5.1f}±{s[k][1] * 100:4.1f}"
    P(f"{n:<13}{s['params']:>9,}{f('macro_f1'):>14}{f('false_alarm'):>14}{f('recall_deauth'):>14}"
      f"{f('recall_rogue'):>14}{f('stealth_recall_deauth'):>16}{f('stealth_recall_rogue'):>15}")
P(f"\nrule thresholds (tuned on training data): deauth >= {rule.theta_d} frames/s, "
  f"unknown-BSSID beacons >= {rule.theta_r}/s")
P("\nOpenMythos: test-time loops (trained with %d loops)" % args.train_loops)
P(f"{'loops asked':>12}{'loops run':>12}{'macro-F1':>16}{'stealth macro-F1':>20}")
for n in LOOPS:
    s = loop_summary[n]
    P(f"{n:>12}{s['effective_loops'][0]:>12.1f}{s['standard_f1'][0] * 100:>11.1f}±{s['standard_f1'][1] * 100:4.1f}"
      f"{s['stealth_f1'][0] * 100:>15.1f}±{s['stealth_f1'][1] * 100:4.1f}")
P(f"\ntraining time per model (s): OpenMythos {summary['OpenMythos']['train_seconds'][0]:.0f}, "
  f"Transformer {summary['Transformer']['train_seconds'][0]:.0f}")
text = "\n".join(lines)
print("\n" + text)
(RES / "summary.txt").write_text(text + "\n", encoding="utf-8")

# ----------------------------------------------------------- LaTeX table
def pct(k, n):
    m, s = summary[n][k]
    return f"{m * 100:.1f}" + (f" $\\pm$ {s * 100:.1f}" if s else "")

tex = [r"\begin{table}[t]", r"\centering",
       r"\caption{Detection results on synthetic 802.11 windows (percent; mean $\pm$ std over "
       f"{args.seeds} trainings). Stealth = low-rate attacks not seen in training." + "}",
       r"\label{tab:ids}", r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lrcccc}", r"\toprule",
       r"Detector & Params & Macro-F1 & False alarm & Recall D/R & Stealth recall D/R\\", r"\midrule"]
for n in ("Rule-based", "Transformer", "OpenMythos"):
    tex.append(f"{n} & {summary[n]['params']:,} & {pct('macro_f1', n)} & {pct('false_alarm', n)} & "
               f"{summary[n]['recall_deauth'][0] * 100:.1f} / {summary[n]['recall_rogue'][0] * 100:.1f} & "
               f"{summary[n]['stealth_recall_deauth'][0] * 100:.1f} / {summary[n]['stealth_recall_rogue'][0] * 100:.1f}\\\\")
tex += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
(RES / "results_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

# ----------------------------------------------------------- figures
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = {"Rule-based": "#8c8c8c", "Transformer": "#e0803a", "OpenMythos": "#2e86ab"}

    # training curves
    fig, ax = plt.subplots(figsize=(6, 3.6), constrained_layout=True)
    for name in ("Transformer", "OpenMythos"):
        arr = np.array([[h["val_f1"] for h in run] for run in hists[name]])
        x = np.arange(1, arr.shape[1] + 1)
        ax.plot(x, arr.mean(0), color=col[name], label=name, lw=2)
        if len(arr) > 1:
            ax.fill_between(x, arr.mean(0) - arr.std(0, ddof=1), arr.mean(0) + arr.std(0, ddof=1),
                            color=col[name], alpha=0.2)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation macro-F1")
    ax.set_title("Training curves")
    ax.legend()
    fig.savefig(RES / "fig_training_curves.png", dpi=200)

    # confusion matrices (rows = truth, normalised)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), constrained_layout=True)
    cms = {"Rule-based": np.array(rule_res["standard"]["cm"], float)}
    for name in ("Transformer", "OpenMythos"):
        cms[name] = np.sum([np.array(x["standard"]["cm"], float) for x in per_seed[name]], axis=0)
    for ax, (name, cm) in zip(axes, cms.items()):
        cmn = cm / cm.sum(1, keepdims=True)
        ax.imshow(cmn, vmin=0, vmax=1, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cmn[i, j] * 100:.1f}%", ha="center", va="center",
                        color="white" if cmn[i, j] > 0.5 else "black", fontsize=9)
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(CLASSES, fontsize=8, rotation=15)
        ax.set_yticklabels(CLASSES, fontsize=8)
        ax.set_xlabel("predicted")
        ax.set_title(name)
    axes[0].set_ylabel("true class")
    fig.savefig(RES / "fig_confusion.png", dpi=200)

    # detection vs attack rate
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for ax, kind, title, unit in ((axes[0], "deauth", "Deauth flood", "deauth frames per second"),
                                  (axes[1], "rogue", "Rogue AP", "unknown-BSSID beacons per second")):
        rates = rate_summary[kind]["rates"]
        ax.plot(rates, np.array(rate_summary[kind]["Rule-based"]) * 100, "o-", color=col["Rule-based"],
                label="Rule-based", lw=2)
        for name in ("Transformer", "OpenMythos"):
            m = np.array(rate_summary[kind][name]["mean"]) * 100
            s = np.array(rate_summary[kind][name]["std"]) * 100
            ax.plot(rates, m, "o-", color=col[name], label=name, lw=2)
            ax.fill_between(rates, m - s, m + s, color=col[name], alpha=0.2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(rates)
        ax.set_xticklabels([str(r) for r in rates])
        ax.set_ylim(-3, 103)
        ax.set_xlabel(f"attack rate ({unit})")
        ax.set_ylabel("attack detected correctly (%)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.savefig(RES / "fig_detection_vs_rate.png", dpi=200)

    # loop sweep
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for ax, key, title in ((axes[0], "standard_f1", "Normal test set"),
                           (axes[1], "stealth_f1", "Stealth (low-rate) test set")):
        m = np.array([loop_summary[n][key][0] for n in LOOPS]) * 100
        s = np.array([loop_summary[n][key][1] for n in LOOPS]) * 100
        ax.plot(LOOPS, m, "o-", color=col["OpenMythos"], lw=2, label="OpenMythos")
        ax.fill_between(LOOPS, m - s, m + s, color=col["OpenMythos"], alpha=0.2)
        skey = "macro_f1" if key == "standard_f1" else "stealth_f1"
        ax.axhline(summary["Transformer"][skey][0] * 100, color=col["Transformer"], ls="--", label="Transformer")
        ax.axhline(summary["Rule-based"][skey][0] * 100, color=col["Rule-based"], ls=":", label="Rule-based")
        ax.axvline(args.train_loops, color="gray", lw=0.8, ls=":")
        ax.text(args.train_loops, ax.get_ylim()[0], " trained here", fontsize=8, va="bottom")
        ax.set_xlabel("loops used at test time")
        ax.set_ylabel("macro-F1 (%)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.savefig(RES / "fig_loop_sweep.png", dpi=200)
    log("figures saved")
except ImportError:
    log("matplotlib missing -> figures skipped (results.json / summary.txt still saved)")

log(f"done. Everything is in {RES}")
