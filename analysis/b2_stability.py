"""
B2 -- Numerical stability of the LTI injection matrix A.

The repo parameterises  A = exp(-exp(log_dt + log_A))  so that 0 < A < 1
mathematically.  In float32 the value can round to exactly 1.0 when the
exponent is very negative.  This script:
  1. finds where that rounding happens (before / after the epsilon cap),
  2. checks which version of get_A() YOUR repo copy contains,
  3. reproduces the aggressive-SGD scenario of the failing unit test,
  4. shows what the linear recurrence h <- A*h + B*e does for several A values.

Run from the repo root:
    .venv/Scripts/python.exe analysis/b2_stability.py
Outputs (analysis/results/): b2_stability.png, b2_stability.txt
"""
import io
import math
import sys
from contextlib import redirect_stdout
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

import torch
from open_mythos.main import LTIInjection

EPS = torch.finfo(torch.float32).eps          # 1.1920929e-07
A_CAP = 1.0 - EPS                              # largest float32 below 1.0


def A_original(x):
    """Original formula (float32)."""
    return torch.exp(-torch.exp(x.clamp(-20, 20)))


def A_patched(x):
    """Original formula + final cap strictly below 1."""
    return A_original(x).clamp(max=A_CAP)


report = io.StringIO()


class Tee:
    def write(self, s):
        sys.__stdout__.write(s)
        report.write(s)

    def flush(self):
        sys.__stdout__.flush()


sys.stdout = Tee()

# ------------------------------------------------------------------ part 1
print("=" * 70)
print("1) Where does float32 round A to exactly 1.0 ?   (x = log_dt + log_A)")
print("=" * 70)
grid = torch.arange(-20.0, -10.0, 0.001, dtype=torch.float32)
a_orig = A_original(grid)
first_below_one = grid[(a_orig < 1.0)][0].item()
print(f"float32 epsilon                : {EPS:.8e}")
print(f"largest float32 below 1.0      : {A_CAP:.9f}")
print(f"A_original == 1.0 for x <      : {first_below_one:.3f}   "
      f"(theory: ln(2^-25) = {math.log(2.0 ** -25):.3f}; float32 spacing just below 1.0 is eps/2)")
print(f"\n{'x':>8} {'A original':>14} {'1-A (orig)':>14} {'A patched':>14} {'1-A (patched)':>14}")
for xv in (-20.0, -18.0, -16.7, -16.5, -14.0, -10.0, -5.0, 0.0):
    t = torch.tensor([xv], dtype=torch.float32)
    ao, ap = A_original(t).item(), A_patched(t).item()
    print(f"{xv:>8.1f} {ao:>14.9f} {1.0 - ao:>14.3e} {ap:>14.9f} {1.0 - ap:>14.3e}")

# ------------------------------------------------------------------ part 2
print("\n" + "=" * 70)
print("2) Which get_A() does YOUR repo copy contain?")
print("=" * 70)
inj = LTIInjection(64)
with torch.no_grad():
    inj.log_A.fill_(-20.0)
    inj.log_dt.fill_(0.0)
a_repo = inj.get_A().max().item()
print(f"repo get_A().max() at log_A=-20, log_dt=0 : {a_repo!r}")
if a_repo >= 1.0:
    version = "ORIGINAL (unpatched): saturates to exactly 1.0"
else:
    version = "PATCHED: capped strictly below 1.0"
print("-> your open_mythos/main.py is", version)

# ------------------------------------------------------------------ part 3
print("\n" + "=" * 70)
print("3) The failing unit test: ONE SGD step with lr = 1e3, repeated for 20 seeds")
print("=" * 70)
N_SEEDS = 20
n_one_orig = n_one_patched = n_zero = 0
example = None
for seed in range(N_SEEDS):
    torch.manual_seed(seed)
    inj = LTIInjection(64)
    opt = torch.optim.SGD(inj.parameters(), lr=1e3)
    h, e, t = (torch.randn(2, 8, 64) for _ in range(3))
    inj(h, e, t).sum().backward()
    opt.step()
    xx = (inj.log_dt + inj.log_A).detach()
    a_o = A_original(xx).max().item()
    a_p = A_patched(xx).max().item()
    n_one_orig += a_o >= 1.0
    n_one_patched += a_p >= 1.0
    n_zero += a_o == 0.0
    if example is None and a_o >= 1.0:
        example = (seed, inj.log_dt.item(), inj.log_A.mean().item(), a_o, a_p)
print(f"seeds tested                                   : {N_SEEDS}")
print(f"max(A) == 1.0 with ORIGINAL formula            : {n_one_orig}/{N_SEEDS}")
print(f"max(A) == 1.0 with PATCHED formula             : {n_one_patched}/{N_SEEDS}")
print(f"A collapsed to 0.0 instead (gradient sign flip): {n_zero}/{N_SEEDS}")
if example:
    sd, ldt, lam, ao, ap = example
    print(f"example (seed {sd}): log_dt={ldt:.0f}, mean log_A={lam:.0f} -> "
          f"original max(A)={ao!r}, patched max(A)={ap!r}")
print("The step is so large that the exponent is pushed to +-thousands and then clamped;")
print("which side it lands on depends on the sign of the gradient (data-dependent).")

# ------------------------------------------------------------------ part 4
print("\n" + "=" * 70)
print("4) Linear part of the recurrence:  h <- A*h + B*e   (e=1, B=0.1, h0=0)")
print("   (the Transformer term is ignored here, as in the report)")
print("=" * 70)
A_VALUES = [
    ("A = 0.3679 (default init)", 0.36787945),
    ("A = 0.90", 0.90),
    ("A = 0.99", 0.99),
    ("A = 1 - eps (patched cap)", A_CAP),
    ("A = 1.0 (unpatched failure)", 1.0),
    ("A = 1.05 (unstable)", 1.05),
]
L = 64
Bc = 0.1
traces = {}
for name, a in A_VALUES:
    a32 = torch.tensor(a, dtype=torch.float32)
    hh = torch.tensor(0.0, dtype=torch.float32)
    tr = [0.0]
    for _ in range(L):
        hh = a32 * hh + Bc
        tr.append(hh.item())
    traces[name] = tr

print(f"\n{'case':<30}{'h@4':>10}{'h@16':>10}{'h@64':>10}{'fixed point':>14}{'loops to 95%':>16}")
for name, a in A_VALUES:
    tr = traces[name]
    a64 = float(torch.tensor(a, dtype=torch.float32).item())
    if a64 < 1.0:
        fp = Bc / (1.0 - a64)
        n95 = math.log(0.05) / math.log(a64)
        fp_s, n_s = f"{fp:,.2f}", f"{n95:,.0f}"
    else:
        fp_s, n_s = "none", "never"
    print(f"{name:<30}{tr[4]:>10.3f}{tr[16]:>10.3f}{tr[64]:>10.3f}{fp_s:>14}{n_s:>16}")

print("""
HOW TO READ THIS
 * The patch makes A strictly < 1 again (formal guarantee restored), but at
   A = 1 - eps the fixed point is ~8e5 and ~2.5e7 loops are needed to settle,
   so over the 4-64 loops used in practice it behaves like A = 1 (linear growth).
 * So the cap fixes the strict inequality in float32; it does not make a
   parameter value that extreme 'practically stable'.
 * This only analyses the diagonal linear part of the recurrence with random
   or default parameters. It does not prove stability of the full nonlinear
   model, and no trained model was tested.""")

sys.stdout = sys.__stdout__
(OUT / "b2_stability.txt").write_text(report.getvalue(), encoding="utf-8")

# ------------------------------------------------------------------ plot
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)

    xs = torch.arange(-20.0, -12.0, 0.01, dtype=torch.float32)
    d_orig = (1.0 - A_original(xs)).numpy()
    d_pat = (1.0 - A_patched(xs)).numpy()
    xn = xs.numpy()
    mask = d_orig > 0
    ax1.semilogy(xn[mask], d_orig[mask], label="original: 1 - A", color="#d1495b", lw=2)
    ax1.semilogy(xn, d_pat, label="patched: 1 - A", color="#2e86ab", lw=2, ls="--")
    ax1.axhline(EPS, color="gray", lw=0.8, ls=":")
    ax1.text(xn[0] + 0.1, EPS * 1.25, "float32 eps", fontsize=8, color="gray")
    ax1.axvline(first_below_one, color="gray", lw=0.8, ls=":")
    ax1.annotate("original curve vanishes:\nA rounds to exactly 1.0",
                 xy=(first_below_one, EPS / 2), xytext=(-19.8, 3e-6), fontsize=8,
                 arrowprops=dict(arrowstyle="->", color="gray"))
    ax1.set_xlabel("x = log_dt + log_A")
    ax1.set_ylabel("distance of A from 1 (float32)")
    ax1.set_title("(a) float32 rounding of A")
    ax1.legend(fontsize=8, loc="lower right")

    styles = ["#2e86ab", "#4c9f70", "#8fb339", "#e0803a", "#d1495b", "#6a4c93"]
    for (name, _), c in zip(A_VALUES, styles):
        is_cap = name.startswith("A = 1 - eps")
        ax2.plot(range(L + 1), traces[name],
                 label=name + (" (overlaps A = 1.0)" if is_cap else ""),
                 color=c, lw=2.6 if is_cap else 1.8, ls="--" if is_cap else "-",
                 zorder=3 if is_cap else 2)
    ax2.set_yscale("symlog", linthresh=1)
    ax2.set_xlabel("loop iteration t")
    ax2.set_ylabel("h_t  (e = 1, B = 0.1)")
    ax2.set_title("(b) linear recurrence for different A")
    ax2.legend(fontsize=7)
    fig.savefig(OUT / "b2_stability.png", dpi=200)
    print("Saved: b2_stability.png, b2_stability.txt in", OUT)
except ImportError:
    print("(matplotlib not installed -> PNG skipped; text report saved in", OUT, ")")
