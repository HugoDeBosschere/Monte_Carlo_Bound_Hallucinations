"""
Counterexample to the variance bound of Fu et al. (2021), Theorem 2.

Their bound is claimed for every B satisfying their assumptions (zeta n > 4, B column
sub-stochastic and \sum_{i,j}^{n} B_{ij}^2 < 1), so a single fixed B where it fails is enough. B is fixed here; the only randomness
is in the perturbations T_k, over which Var(R' - R) is taken.

Variables  <->  notation in the PDF
  n           : matrix size n
  B           : fixed matrix with 0.2 at B[(j+k) mod n, j], k = 0..4
                -> every row and every column has 5 entries 0.2 and sums to 1, zeta n = 5 > 4
  zeta        : sparsity  zeta = (1/n^2) sum_ij 1(B_ij > 0)  (= 5/n)
  delta2      : delta^2, variance of each entry of T_k  (delta^2 = 1/(2n) < 1/n)
  T           : perturbation matrix T_k, i.i.d. N(0, delta^2) entries
  R           : truncation level of the series, i.e. sum_{r=1}^{R}
  diffs[s]    : s-th Monte Carlo draw of R' - R truncated at R
                = sum_{r<=R} [ tr(prod_{k<=2r} (B + T_k)) - tr(B^{2r}) ] / (zeta n)^r
  b, q        : b = zeta n,  q = 1 + n delta^2   (same letters as in the PDF)
  total_bound : corrected bound = b^2 (q^2-1) / ((b-1)^2 (b^2-q^2))
  old_bound   : Fu et al. bound 3 zeta n delta^2 / ((zeta n - 4)(zeta n - 1)), without the a^2 factor
  m           : number of draws used to estimate Var(R' - R)  (x-axis of the plots)
  std_err     : sqrt((mu_4 - sigma^4) / m), asymptotic standard deviation of (s^2 - sigma^2).
                Since the central limit theorem implies that (s^2 - sigma^2) converges in distribution
                to a normal law, we use 2 * std_err as 95% confidence intervals.
"""
import time
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

N_LIST = [10] #100, 1000]  # , 10000]
N_SAMPLES_MAX = {10: 1000, 100: 1000, 1000: 100, 10000: 10}
SAMPLE_LIST = [10, 20, 50] #, 100, 200, 500, 1000]
R = 20


def banded_B(n):
    """0.2 on the diagonal and the 4 next (cyclic) diagonals: 5 entries 0.2 per row and per column."""
    B = np.zeros((n, n))
    for j in range(n):
        for k in range(5):
            B[(j + k) % n, j] = 0.2
    return B


def bounds(n, zeta, delta2):
    b, q = zeta * n, 1 + n * delta2
    old_bound = 3 * b * delta2 / ((b - 4) * (b - 1)) if b > 4 else np.nan
    if b <= q:  # corrected bound only valid for 1 + n delta^2 < zeta n
        return np.nan, old_bound
    total_bound = b**2 * (q**2 - 1) / ((b - 1)**2 * (b**2 - q**2))
    return total_bound, old_bound


def simulate(B, zeta, delta2, n_samples):
    """n_samples Monte Carlo draws of R' - R truncated at R."""
    n, b = len(B), zeta * len(B)
    trB = [np.trace(np.linalg.matrix_power(B, 2 * r)) for r in range(R + 1)]  # trB[r] = tr(B^{2r})
    diffs = np.zeros(n_samples)
    for s in range(n_samples):
        P = np.eye(n)  # P = prod_k (B + T_k)
        for r in range(1, R + 1):
            P = P @ (B + rng.normal(0, np.sqrt(delta2), (n, n)))
            P = P @ (B + rng.normal(0, np.sqrt(delta2), (n, n)))
            diffs[s] += (np.trace(P) - trB[r]) / b**r
    return diffs


fig_s, axes_s = plt.subplots(1, len(N_LIST), figsize=(4.8 * len(N_LIST), 4.2), squeeze=False)  # scatter
fig_b, axes_b = plt.subplots(1, len(N_LIST), figsize=(4.8 * len(N_LIST), 4.2), squeeze=False)  # bars

for col, n in enumerate(N_LIST):
    delta2 = 1 / (2 * n)
    B = banded_B(n)
    zeta = (B > 0).mean()
    # Fu et al. assumptions
    assert (B.sum(axis=0) <= 1 + 1e-12).all(), "a column sums to > 1"
    assert (B.sum(axis=1) <= 1 + 1e-12).all(), "a row sums to > 1"
    assert zeta * n > 4, "zeta n <= 4"

    sample_list = [m for m in SAMPLE_LIST if m <= N_SAMPLES_MAX[n]]
    t0 = time.time()
    emp_var, std_err = np.zeros(len(sample_list)), np.zeros(len(sample_list))
    for i, m in enumerate(sample_list):
        diffs = simulate(B, zeta, delta2, m)  # fresh i.i.d. draws for each m
        emp_var[i] = diffs.var(ddof=1)
        mu4 = ((diffs - diffs.mean())**4).mean()
        std_err[i] = np.sqrt((mu4 - emp_var[i]**2) / m)
    total_bound, old_bound = bounds(n, zeta, delta2)
    broken = emp_var[-1] - 2 * std_err[-1] > old_bound  # broken even after removing 2 standard errors
    print(f"n={n:5d}  zeta n={zeta * n:.2f}  time={time.time() - t0:7.1f}s  "
          f"emp Var(m={sample_list[-1]})={emp_var[-1]:.3e} +- {std_err[-1]:.1e}  "
          f"corrected bound={total_bound:.3e}  old bound={old_bound:.3e}  "
          f"emp/old={emp_var[-1] / old_bound:.2f}  old bound broken: {broken}", flush=True)
    title = f"n = {n},  $\\zeta n$ = {zeta * n:.3g},  $\\delta^2$ = {delta2:.3g}"

    # Scatter plot: empirical variance (with 2 std errors) vs number of draws m, bounds as horizontal lines
    ax = axes_s[0, col]
    ax.errorbar(sample_list, emp_var, yerr=2 * std_err, fmt="o", color="red", capsize=3, zorder=3,
                label="Monte Carlo estimate $\\pm$ 2 s.e.")
    ax.axhline(total_bound, color="blue", lw=2, label="corrected bound")
    ax.axhline(old_bound, color="gold", lw=2, label="Fu et al.'s bound")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("number of Monte Carlo draws m")
    ax.grid(alpha=0.3)

    # Bar plot: red = empirical variance and yellow = old bound, transparent and superposed;
    # blue line = corrected bound. Pure red on top <=> Monte Carlo above the old bound.
    ax = axes_b[0, col]
    x = np.arange(len(sample_list))
    mc_bars = ax.bar(x, emp_var, width=0.7, color="red", alpha=0.5)
    old_bars = ax.bar(x, old_bound, width=0.7, color="gold", alpha=0.5)
    line = ax.axhline(total_bound, color="blue", lw=2)
    ax.legend([mc_bars[0], old_bars[0], line],
              ["Monte Carlo estimate", "Fu et al.'s bound", "corrected bound"], fontsize=7)
    ax.set_xticks(x, sample_list)
    ax.set_yscale("log")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("number of Monte Carlo draws m")
    ax.grid(alpha=0.3, axis="y")

axes_s[0, 0].set_ylabel(f"Var(R' - R),  truncation r = {R}")
axes_b[0, 0].set_ylabel(f"Var(R' - R),  truncation r = {R}")
axes_s[0, 0].legend(fontsize=8)
fig_s.tight_layout()
fig_b.tight_layout()
fig_s.savefig("mc_disprove_scatter.png", dpi=150)
fig_b.savefig("mc_disprove_bars.png", dpi=150)
plt.show()