"""
Monte Carlo check of the bound on Var(R' - R)  (Section 4.3 of the write-up).

Variables  <->  notation in the PDF
  n           : matrix size n
  B           : column sub-stochastic matrix B (each column sums to <= 1)
  zeta        : sparsity  zeta = (1/n^2) sum_ij 1(B_ij > 0)   (measured on the actual B)
  delta2      : delta^2, variance of each entry of T_k  (delta^2 = 1/(2n) < 1/n)
  T           : perturbation matrix T_k, i.i.d. N(0, delta^2) entries
  R           : truncation level of the series, i.e. sum_{r=1}^{R}  (fixed, it has little influence)
  diffs[s]    : s-th Monte Carlo draw of R' - R truncated at R
                = sum_{r<=R} [ tr(prod_{k<=2r} (B + T_k)) - tr(B^{2r}) ] / (zeta n)^r
  b, q        : b = zeta n,  q = 1 + n delta^2   (same letters as in the PDF)
  var_bound   : bound on  sum_G Var(tr G)           = b^2 (q^2-1) / ((b^2-q^2)(b^2-1))
  cov_bound   : bound on |sum_{G!=G'} Cov(tr G, tr G')| = 2 b^2 (q^2-1) / ((b-1)(b^2-q^2)(b^2-1))
  total_bound : var_bound + cov_bound
                = (zeta n)^2 n delta^2 (2 + n delta^2) / ((zeta n - 1)^2 ((zeta n)^2 - (1 + n delta^2)^2))
  n_samples   : number of Monte Carlo draws = number of times R' - R is computed
  m           : number of draws used to estimate Var(R' - R)  (x-axis of the plots)
  std_err     : sqrt((mu_4 - sigma^4) / m), asymptotic standard deviation of (s^2 - sigma^2).
                Since the central limit theorem implies that (s^2 - sigma^2) converges in distribution
                to a normal law, we use 2 * std_err as 95% confidence intervals.
"""
import time
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

N_LIST = [10, 100, 1000]  # , 10000]
N_SAMPLES_MAX = {10: 1000, 100: 1000, 1000: 100, 10000: 10}
SAMPLE_LIST = [10, 20, 50, 100, 200, 500, 1000]
R = 20


def random_B(n, zeta):
    """Random column sub-stochastic matrix with n^2 - round(zeta n^2) zeros placed uniformly."""
    n_zeros = n * n - round(zeta * n * n)
    mask = np.ones(n * n, dtype=bool)
    if n_zeros > 0:
        mask[rng.choice(n * n, n_zeros, replace=False)] = False
    mask = mask.reshape(n, n)
    # A row with only zeros: give it one nonzero, and set a nonzero from another row to zero instead
    for i in np.where(~mask.any(axis=1))[0]:
        mask[i, rng.integers(n)] = True
        rows, cols = np.where(mask & (mask.sum(axis=1, keepdims=True) >= 2))
        k = rng.integers(len(rows))
        mask[rows[k], cols[k]] = False
    # Stick-breaking on each row in a random order: p1 ~ U[0,1), p2 ~ U[0, 1-p1), ...
    B = np.zeros((n, n))
    for i in range(n):
        cols = rng.permutation(np.where(mask[i])[0])
        u = rng.random(len(cols))
        remaining = np.concatenate(([1.0], np.cumprod(1 - u)[:-1]))
        B[i, cols] = u * remaining
    return B.T  # transpose: the rows built above become columns, so B is column sub-stochastic


def bounds(n, zeta, delta2):
    b, q = zeta * n, 1 + n * delta2
    # previously proven (false) bound 3 zeta n delta^2 / ((zeta n - 4)(zeta n - 1)), without the a^2 factor
    old_bound = 3 * b * delta2 / ((b - 4) * (b - 1)) if b > 4 else np.nan
    if b <= q:  # bound only valid for 1 + n delta^2 < zeta n
        return np.nan, np.nan, np.nan, old_bound
    var_bound = b**2 * (q**2 - 1) / ((b**2 - q**2) * (b**2 - 1))
    cov_bound = 2 * b**2 * (q**2 - 1) / ((b - 1) * (b**2 - q**2) * (b**2 - 1))
    return var_bound, cov_bound, var_bound + cov_bound, old_bound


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


CASES = ["zeta = 1/2", "zeta = 1", "zeta = 2/n"]
size = (4.2 * len(CASES), 3.8 * len(N_LIST))
fig_s, axes_s = plt.subplots(len(N_LIST), len(CASES), figsize=size, squeeze=False)  # scatter plots
fig_b, axes_b = plt.subplots(len(N_LIST), len(CASES), figsize=size, squeeze=False)  # bar plots

for row, n in enumerate(N_LIST):
    delta2 = 1 / (2 * n)
    sample_list = [m for m in SAMPLE_LIST if m <= N_SAMPLES_MAX[n]]
    for col, case in enumerate(CASES):
        B = {"zeta = 1/2": lambda: random_B(n, 0.5),
             "zeta = 1": lambda: random_B(n, 1.0),
             "zeta = 2/n": lambda: random_B(n, 2 / n)}[case]()
        zeta = (B > 0).mean()
        t0 = time.time()
        emp_var, std_err = np.zeros(len(sample_list)), np.zeros(len(sample_list))
        for i, m in enumerate(sample_list):
            diffs = simulate(B, zeta, delta2, m)  # fresh i.i.d. draws for each m
            emp_var[i] = diffs.var(ddof=1)
            mu4 = ((diffs - diffs.mean())**4).mean()
            std_err[i] = np.sqrt((mu4 - emp_var[i]**2) / m)
        var_bound, cov_bound, total_bound, old_bound = bounds(n, zeta, delta2)
        print(f"n={n:5d}  {case:10s}  zeta={zeta:.4f}  time={time.time() - t0:7.1f}s  "
              f"emp Var(m={sample_list[-1]})={emp_var[-1]:.3e}  bound={total_bound:.3e}  "
              f"old bound={old_bound:.3e}", flush=True)
        title = f"n = {n},  $\\zeta$ = {zeta:.3g},  $\\delta^2$ = {delta2:.3g}"

        # Scatter plot: empirical variance vs number of draws m, bounds as horizontal lines
        ax = axes_s[row, col]
        ax.errorbar(sample_list, emp_var, yerr=2 * std_err, fmt="o", color="red", capsize=3, zorder=3,
                    label="Monte Carlo estimate $\\pm$ 2 s.e.")
        ax.axhline(total_bound, color="blue", lw=2, label="corrected bound")
        ax.axhline(var_bound, color="gray", lw=1.5, ls="--", label="variance-sum bound")
        ax.axhline(cov_bound, color="gray", lw=1.5, ls=":", label="covariance-sum bound")
        if np.isfinite(old_bound):
            ax.axhline(old_bound, color="gold", lw=2, label="Fu et al.'s bound")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("number of Monte Carlo draws m")
        ax.grid(alpha=0.3)

        # Bar plot: red = empirical variance and blue = total bound, transparent and superposed;
        # yellow line = old bound. Pure red on top <=> Monte Carlo above the total bound.
        ax = axes_b[row, col]
        x = np.arange(len(sample_list))
        mc_bars = ax.bar(x, emp_var, width=0.7, color="red", alpha=0.5)
        bound_bars = ax.bar(x, total_bound, width=0.7, color="blue", alpha=0.5)
        handles, labels = [mc_bars[0], bound_bars[0]], ["Monte Carlo estimate", "corrected bound"]
        if np.isfinite(old_bound):
            handles.append(ax.axhline(old_bound, color="gold", lw=2))
            labels.append("Fu et al.'s bound")
        ax.legend(handles, labels, fontsize=7)
        ax.set_xticks(x, sample_list)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("number of Monte Carlo draws m")
        ax.grid(alpha=0.3, axis="y")

        if col == 0:
            axes_s[row, col].set_ylabel(f"Var(R' - R),  truncation r = {R}")
            axes_b[row, col].set_ylabel(f"Var(R' - R),  truncation r = {R}")

axes_s[0, 0].legend(fontsize=8)
fig_s.tight_layout()
fig_b.tight_layout()
fig_s.savefig("mc_variance_scatter.png", dpi=150)
fig_b.savefig("mc_variance_bars.png", dpi=150)
plt.show()
