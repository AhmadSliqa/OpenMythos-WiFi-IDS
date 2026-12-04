"""
B3 -- Repeat the repository benchmark N times and report mean +- std.

A single benchmark run is noisy on a laptop CPU (the same configuration was
measured as 13.02 ms and 9.23 ms inside one run).  This script launches
tests/bench_vs_transformer.py several times, parses its console tables and
aggregates them.  It does not modify that script.

Run from the repo root (plug in the charger, close other programs, and do not
use the laptop while it runs):
    .venv/Scripts/python.exe analysis/b3_benchmark_repeat.py --runs 10
Quick test of the pipeline:
    .venv/Scripts/python.exe analysis/b3_benchmark_repeat.py --runs 2 --warmup 0

Outputs (analysis/results/): b3_raw_runs.csv, b3_summary.csv,
                             b3_benchmark_table.tex, b3_benchmark.png
"""
import argparse
import csv
import os
import platform
import re
import shlex
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

DEFAULT_ARGS = ("--size small --device cpu --dtype fp32 --batch 1 --seq-lens 32 "
                "--n-loops 1,2,4 --decode-steps 2 --decode-prompt-len 16")

ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=int, default=10, help="measured runs (default 10)")
ap.add_argument("--warmup", type=int, default=1, help="discarded warm-up runs (default 1)")
ap.add_argument("--bench", default="tests/bench_vs_transformer.py")
ap.add_argument("--bench-args", default=DEFAULT_ARGS)
args = ap.parse_args()

ROW = re.compile(r"^\s+(Baseline \(stacked\)|OpenMythos \(loops=\d+\))\s+(?:(\d+)\s+)?([\d.,]+)ms")
DEPTH = re.compile(r"^\s+(\d+)\s+([\d.,]+)ms")


def parse(text):
    """Return {(section, label): milliseconds}."""
    section, res = None, {}
    for line in text.splitlines():
        low = line.lower()
        if "prefill latency" in low:
            section = "prefill"
        elif "decode latency" in low:
            section = "decode"
        elif "depth scaling" in low:
            section = "depth"
        elif section in ("prefill", "decode"):
            m = ROW.match(line)
            if m:
                name, seq, ms = m.group(1), m.group(2), float(m.group(3).replace(",", ""))
                mm = re.match(r"OpenMythos \(loops=(\d+)\)", name)
                if mm:
                    n = int(mm.group(1))
                    label = f"OpenMythos, {n} loop" + ("s" if n != 1 else "")
                else:
                    label = "Baseline (stacked)"
                if section == "prefill" and seq:
                    label += f" [seq={seq}]"
                res[(section, label)] = ms
        elif section == "depth":
            m = DEPTH.match(line)
            if m:
                res[("depth", f"loops={m.group(1)}")] = float(m.group(2).replace(",", ""))
    return res


def run_once():
    env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONIOENCODING="utf-8")
    cmd = [sys.executable, str(REPO / args.bench)] + shlex.split(args.bench_args)
    p = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        print(p.stdout[-1500:], p.stderr[-2500:], sep="\n")
        sys.exit(f"benchmark exited with code {p.returncode}")
    res = parse(p.stdout)
    if not res:
        print(p.stdout[-2000:])
        sys.exit("Could not parse any timing rows from the benchmark output.")
    return res


total = args.warmup + args.runs
runs = []
t0 = time.time()
for i in range(total):
    kind = "warm-up (discarded)" if i < args.warmup else f"run {i - args.warmup + 1}/{args.runs}"
    print(f"[{i + 1}/{total}] {kind} ...", flush=True)
    res = run_once()
    if i >= args.warmup:
        runs.append(res)
    el = time.time() - t0
    print(f"      done, elapsed {el:.0f}s, estimated remaining {el / (i + 1) * (total - i - 1):.0f}s", flush=True)

keys = list(runs[0].keys())
for r in runs[1:]:
    for k in r:
        if k not in keys:
            keys.append(k)

with open(OUT / "b3_raw_runs.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["section", "label"] + [f"run{i + 1}_ms" for i in range(len(runs))])
    for k in keys:
        w.writerow([k[0], k[1]] + [r.get(k, "") for r in runs])

summary = {}
for k in keys:
    v = [r[k] for r in runs if k in r]
    mean = st.mean(v)
    sd = st.stdev(v) if len(v) > 1 else 0.0
    summary[k] = dict(n=len(v), mean=mean, std=sd, median=st.median(v),
                      mn=min(v), mx=max(v), cv=100 * sd / mean if mean else 0.0)

base_pre = next((summary[k]["mean"] for k in keys if k[0] == "prefill" and k[1].startswith("Baseline")), None)
base_dec = next((summary[k]["mean"] for k in keys if k[0] == "decode" and k[1].startswith("Baseline")), None)

with open(OUT / "b3_summary.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["section", "label", "n", "mean_ms", "std_ms", "median_ms", "min_ms", "max_ms", "cv_percent"])
    for k in keys:
        s = summary[k]
        w.writerow([k[0], k[1], s["n"], f"{s['mean']:.3f}", f"{s['std']:.3f}",
                    f"{s['median']:.3f}", f"{s['mn']:.3f}", f"{s['mx']:.3f}", f"{s['cv']:.1f}"])

print("\n" + "=" * 92)
print(f"Benchmark summary: {len(runs)} measured runs (+{args.warmup} warm-up)   "
      f"machine: {platform.processor() or platform.machine()}, Python {platform.python_version()}")
print("=" * 92)
print(f"{'section':<9}{'model':<34}{'mean ms':>10}{'std':>8}{'CV %':>7}{'min':>9}{'max':>9}{'vs base':>9}")
for k in keys:
    s = summary[k]
    base = base_pre if k[0] == "prefill" else base_dec if k[0] == "decode" else None
    ratio = f"{s['mean'] / base:.2f}x" if base else ""
    print(f"{k[0]:<9}{k[1]:<34}{s['mean']:>10.2f}{s['std']:>8.2f}{s['cv']:>7.1f}{s['mn']:>9.2f}{s['mx']:>9.2f}{ratio:>9}")
print("""
HOW TO READ THIS
 * CV % (std / mean) is the run-to-run noise. If two models differ by less than
   about two standard deviations, do not claim one is faster.
 * 'vs base' is the ratio of mean times (OpenMythos / baseline); < 1.00x = faster.
 * The two models still have different parameter counts (2.27M vs 3.97M), so this
   is a timing observation, not a controlled efficiency comparison.""")

# ---- LaTeX tables ----
def pm(k):
    s = summary.get(k)
    return f"{s['mean']:.2f} $\\pm$ {s['std']:.2f}" if s else "--"

models = []
for k in keys:
    if k[0] in ("prefill", "decode"):
        name = k[1].split(" [")[0]
        if name not in models:
            models.append(name)
pre_key = {k[1].split(" [")[0]: k for k in keys if k[0] == "prefill"}
dec_key = {k[1]: k for k in keys if k[0] == "decode"}
lines = [r"\begin{table}[t]", r"\centering",
         rf"\caption{{CPU latency in ms, mean $\pm$ std over {len(runs)} runs (batch 1, prefill $T{{=}}32$, "
         r"decode with 16-token prompt).}", r"\label{tab:bench}",
         r"\begin{tabular}{lcc}", r"\hline", r"Model & Prefill (ms) & Decode (ms/token) \\", r"\hline"]
for m in models:
    lines.append(f"{m} & {pm(pre_key[m]) if m in pre_key else '--'} & {pm(dec_key[m]) if m in dec_key else '--'} \\\\")
lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
(OUT / "b3_benchmark_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---- plot ----
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, sec, title in ((axes[0], "prefill", "Prefill latency (ms)"),
                           (axes[1], "decode", "Decode latency (ms / token)")):
        ks = [k for k in keys if k[0] == sec]
        labels = [k[1].split(" [")[0].replace("OpenMythos, ", "OM ").replace("Baseline (stacked)", "Baseline") for k in ks]
        means = [summary[k]["mean"] for k in ks]
        errs = [summary[k]["std"] for k in ks]
        cols = ["#8c8c8c" if l == "Baseline" else "#2e86ab" for l in labels]
        ax.bar(range(len(ks)), means, yerr=errs, capsize=4, color=cols)
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
        ax.set_title(title)
        for i, (m, e) in enumerate(zip(means, errs)):
            ax.text(i, m + e, f"{m:.1f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle(f"Mean +- std over {len(runs)} runs (CPU, batch 1)")
    fig.savefig(OUT / "b3_benchmark.png", dpi=200)
    print("\nSaved: b3_raw_runs.csv, b3_summary.csv, b3_benchmark_table.tex, b3_benchmark.png in", OUT)
except ImportError:
    print("\n(matplotlib not installed -> PNG skipped; CSV/TEX saved in", OUT, ")")
