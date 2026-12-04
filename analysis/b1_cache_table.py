"""
B1 -- Fair KV-cache comparison: GQA (several KV-head counts) vs MLA.

Measures the REAL cache tensors produced by the repository's attention layers
(batch=2, seq=16, dim=256, 8 query heads, float32), then adds one clearly
labelled hypothetical row computed by arithmetic (MLA with a shared k_rope).

Run from the repo root:
    .venv/Scripts/python.exe analysis/b1_cache_table.py
Outputs (analysis/results/):  b1_cache_table.csv, b1_cache_table.tex, b1_cache.png
"""
import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

import torch
from open_mythos.main import (
    GQAttention,
    MLAttention,
    MythosConfig,
    precompute_rope_freqs,
)

B, T, DIM, HEADS = 2, 16, 256, 8
MAX_SEQ = 128
torch.manual_seed(0)
x = torch.randn(B, T, DIM)


def stats(cache):
    shapes = {k: tuple(v.shape) for k, v in cache.items()}
    elems = sum(v.numel() for v in cache.values())
    nbytes = sum(v.numel() * v.element_size() for v in cache.values())
    return shapes, elems, nbytes


def run_gqa(kv_heads):
    cfg = MythosConfig(
        vocab_size=1000, dim=DIM, n_heads=HEADS, n_kv_heads=kv_heads,
        attn_type="gqa", dropout=0.0,
    )
    attn = GQAttention(cfg)
    freqs = precompute_rope_freqs(DIM // HEADS, MAX_SEQ)[:T]
    cache = {}
    with torch.no_grad():
        attn(x, freqs, kv_cache=cache, cache_key="c")
    return stats(cache["c"])


def run_mla():
    cfg = MythosConfig(
        vocab_size=1000, dim=DIM, n_heads=HEADS, n_kv_heads=HEADS,
        kv_lora_rank=32, q_lora_rank=64, qk_rope_head_dim=16,
        qk_nope_head_dim=16, v_head_dim=16, attn_type="mla", dropout=0.0,
    )
    attn = MLAttention(cfg)
    freqs = precompute_rope_freqs(16, MAX_SEQ)[:T]
    cache = {}
    with torch.no_grad():
        attn(x, freqs, kv_cache=cache, cache_key="c")
    return stats(cache["c"]), cache["c"]


rows = []  # (label, shapes_text, elements, bytes, kind)
for kv in (8, 4, 2, 1):
    shapes, e, b = run_gqa(kv)
    rows.append((f"GQA ({kv} KV head{'s' if kv > 1 else ''})", str(shapes), e, b, "measured"))

(mla_shapes, mla_e, mla_b), mla_cache = run_mla()
rows.append(("MLA as implemented", str(mla_shapes), mla_e, mla_b, "measured"))

# Is k_rope cached once, or expanded to every head?
k_rope = mla_cache["k_rope"]
c_kv = mla_cache["c_kv"]
expanded = k_rope.dim() == 4 and k_rope.shape[2] == HEADS
if expanded:
    rope_dim = k_rope.shape[-1]
    shared_e = c_kv.numel() + B * T * 1 * rope_dim
    shared_b = shared_e * c_kv.element_size()
    rows.append((
        "MLA with shared k-rope (computed, NOT run)",
        f"c_kv {tuple(c_kv.shape)} + k_rope {(B, T, 1, rope_dim)}",
        shared_e, shared_b, "computed",
    ))

baseline = next(r[2] for r in rows if r[0].startswith("GQA (8 "))

print("\nKV-cache per attention layer  (B=%d, T=%d, dim=%d, float32)\n" % (B, T, DIM))
print(f"{'Configuration':<46}{'Elements':>10}{'Bytes':>10}{'vs GQA-8':>10}  Source")
print("-" * 86)
for label, shapes, e, b, kind in rows:
    print(f"{label:<46}{e:>10,}{b:>10,}{e / baseline:>9.2f}x  {kind}")
print()
print("MLA cache tensors (measured):")
for k, v in mla_cache.items():
    print(f"  {k:<8} shape={tuple(v.shape)}  elements={v.numel():,}")
if expanded:
    share = k_rope.numel() / mla_e * 100
    print(f"\nFINDING: k_rope is cached with one copy PER HEAD (shape[2] = {k_rope.shape[2]}),")
    print(f"         which is {share:.0f}% of the MLA cache. Caching it once would give")
    print(f"         {shared_e:,} elements instead of {mla_e:,}.")
else:
    print("\nNOTE: k_rope is not expanded per head in this version of the code.")

# ---- files ----
with open(OUT / "b1_cache_table.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["configuration", "shapes", "elements", "bytes", "ratio_vs_gqa8", "source"])
    for label, shapes, e, b, kind in rows:
        w.writerow([label, shapes, e, b, f"{e / baseline:.3f}", kind])

def tex_escape(s):
    return s.replace("&", r"\&").replace("_", r"\_").replace("%", r"\%")

lines = [
    r"\begin{table}[t]", r"\centering",
    r"\caption{KV-cache size per attention layer ($B{=}2$, $T{=}16$, float32).}",
    r"\label{tab:cache}", r"\begin{tabular}{lrrr}", r"\hline",
    r"Configuration & Elements & Bytes & vs.\ GQA-8 \\", r"\hline",
]
for label, shapes, e, b, kind in rows:
    lines.append(f"{tex_escape(label)} & {e} & {b} & {e / baseline:.2f}$\\times$ \\\\")
lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
(OUT / "b1_cache_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [r[0].replace(" (computed, NOT run)", "\n(computed)") for r in rows]
    vals = [r[2] for r in rows]
    colors = ["#5b8def" if r[0].startswith("GQA") else
              ("#e0803a" if r[4] == "measured" else "#b9b9b9") for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.2), constrained_layout=True)
    bars = ax.bar(range(len(rows)), vals, color=colors)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("cache elements (float32)")
    ax.set_title("KV-cache size per layer (B=2, T=16)")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:,}", ha="center", va="bottom", fontsize=8)
    fig.savefig(OUT / "b1_cache.png", dpi=200)
    print("\nSaved: b1_cache_table.csv, b1_cache_table.tex, b1_cache.png in", OUT)
except ImportError:
    print("\n(matplotlib not installed -> PNG skipped; CSV/TEX saved in", OUT, ")")
