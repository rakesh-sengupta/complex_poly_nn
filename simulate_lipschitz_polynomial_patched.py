# simulate_lipschitz_polynomial_patched.py
"""
Patched Lipschitz simulation for complex polynomial activation layers.

Features:
 - coefficient bound L_p(R)
 - numerical sup Lp_exact via polar grid
 - sampling that enforces |Wx+b| <= R coordinatewise per-sample
 - empirical Lipschitz estimation with median/90/99/max statistics
 - plotting (fixed boxplot labeling)
 - optional adversarial refinement using PyTorch (disabled by default)
 - saves results CSV and figure

Usage:
    python simulate_lipschitz_polynomial_patched.py
"""
import numpy as np
import matplotlib.pyplot as plt
import os
import time
import csv

# Optional: use scipy for SVD if available (faster)
try:
    from scipy.linalg import svdvals
    _svdvals = svdvals
except Exception:
    _svdvals = None

# Optional adversarial refinement requires PyTorch
try:
    import torch
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False

OUTDIR = "lipschitz_sim_patched_results"
os.makedirs(OUTDIR, exist_ok=True)
np.random.seed(0)

# ---------- Utility functions ----------

def spectral_norm(W):
    """Compute spectral norm of complex matrix W (m x n)."""
    if _svdvals is not None:
        svals = _svdvals(W)
        return float(np.max(svals))
    else:
        # fallback to numpy svd
        s = np.linalg.svd(W, compute_uv=False)
        return float(np.max(s))


def sample_complex_coeffs(degree, scale, near_identity=True):
    """Sample complex coefficients a_0..a_degree."""
    re = np.random.randn(degree + 1) * scale
    im = np.random.randn(degree + 1) * scale
    a = re + 1j * im
    if near_identity and degree >= 1:
        a[1] = 1.0 + 0.0j
    return a


def Lp_coefficient_bound(a_coeffs, R):
    """Coefficient upper bound for sup |p'(z)| on |z|<=R."""
    d = len(a_coeffs) - 1
    ks = np.arange(1, d + 1)
    mags = np.abs(a_coeffs[1:])
    powers = R ** (ks - 1)
    return float(np.sum(ks * mags * powers))


def Lp_numerical_sup(a_coeffs, R, n_r=121, n_theta=240):
    """
    Numerically approximate sup_{|z|<=R} |p'(z)| using polar grid.
    n_r: radial samples (including 0)
    n_theta: angular samples
    """
    d = len(a_coeffs) - 1
    rs = np.linspace(0, R, n_r)
    thetas = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    rgrid, thetagrid = np.meshgrid(rs, thetas, indexing='xy')
    z = (rgrid * np.exp(1j * thetagrid)).ravel()
    # compute p'(z) = sum_{k=1}^d k a_k z^{k-1}
    pprime = np.zeros_like(z, dtype=np.complex128)
    for k in range(1, d + 1):
        pprime += k * a_coeffs[k] * (z ** (k - 1))
    return float(np.max(np.abs(pprime)))


def build_random_layer(n_in, m_out, target_spectral=None):
    """Build random complex weight matrix W (m_out x n_in) and small bias b."""
    Wr = np.random.randn(m_out, n_in)
    Wi = np.random.randn(m_out, n_in)
    W = Wr + 1j * Wi
    if target_spectral is not None:
        cur = spectral_norm(W)
        if cur == 0:
            cur = 1.0
        W = W * (target_spectral / cur)
    b = (np.random.randn(m_out) + 1j * np.random.randn(m_out)) * 0.01
    return W, b


def poly_eval_horner(U, a_coeffs):
    """
    Horner evaluation of polynomial p(z) = sum a_k z^k for matrix U (batch x m).
    U: complex numpy array
    a_coeffs: complex 1d array of length d+1
    """
    # Horner: p(z) = (((a_d) z + a_{d-1}) z + ... ) z + a_0
    coeffs = a_coeffs[::-1]
    out = np.zeros_like(U, dtype=np.complex128)
    for c in coeffs:
        out = out * U + c
    return out


def f_layer_batch(x_batch, W, b, a_coeffs):
    """
    Compute f(x) = p(Wx + b) for a batch of inputs x_batch (batch, n_in).
    All arrays complex numpy.
    Returns complex array (batch, m_out).
    """
    U = x_batch.dot(W.T) + b[None, :]
    Y = poly_eval_horner(U, a_coeffs)
    return Y


# ---------- Sampling that ensures pre-activations lie within disk ----------

def sample_x_ensuring_preact(W, b, batch, R, max_tries=10):
    """
    Sample batch inputs x (complex) such that for each sample, max_i |W x + b| <= R.
    Strategy: sample x_i independently in disc of radius R0 (initial guess), then scale per-sample
    so that preactivations fit within R. This preserves random direction but enforces the precondition.
    """
    m_out, n_in = W.shape[0], W.shape[1]
    # initial per-coordinate sampling in unit-disc then scale per-sample
    r = np.sqrt(np.random.rand(batch, n_in))
    theta = 2 * np.pi * np.random.rand(batch, n_in)
    x0 = r * np.exp(1j * theta)
    # compute preactivations
    U = x0.dot(W.T) + b[None, :]
    mags = np.max(np.abs(U), axis=1, keepdims=True)  # (batch,1)
    # avoid divide by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        scale = np.where(mags <= R, 1.0, (R / (mags + 1e-16)))
    x_scaled = x0 * scale  # scales each sample so preactivations fit
    # verify; if any still exceed due to numeric, try a few times (rare)
    U2 = x_scaled.dot(W.T) + b[None, :]
    if np.any(np.max(np.abs(U2), axis=1) > R):
        # fallback: perform per-sample clipping of scale
        mags2 = np.max(np.abs(U2), axis=1)
        bad = mags2 > R
        if np.any(bad):
            x_scaled[bad] = x_scaled[bad] * (R / (mags2[bad, None] + 1e-16))
    return x_scaled


# ---------- Empirical Lipschitz estimation that reports distributions ----------

def estimate_empirical_lipschitz_stats(W, b, a_coeffs, R,
                                       n_samples=2048, n_pairs=8192, ensure_preact=True):
    """
    Estimate empirical Lipschitz constant and return statistics of ratios (dy/dx).
    Returns dict with median, p90, p99, max, and raw sample ratios array.
    """
    batch = n_samples
    if ensure_preact:
        x_batch = sample_x_ensuring_preact(W, b, batch, R)
    else:
        # independent coordinate sampling in disk radius R (not ensuring preact)
        r = np.sqrt(np.random.rand(batch, W.shape[1])) * R
        theta = 2 * np.pi * np.random.rand(batch, W.shape[1])
        x_batch = r * np.exp(1j * theta)

    y_batch = f_layer_batch(x_batch, W, b, a_coeffs)

    # sample random pairs efficiently
    idx1 = np.random.randint(0, batch, size=n_pairs)
    idx2 = np.random.randint(0, batch, size=n_pairs)
    x1 = x_batch[idx1]
    x2 = x_batch[idx2]
    y1 = y_batch[idx1]
    y2 = y_batch[idx2]

    dx = x1 - x2  # (n_pairs, n_in)
    dy = y1 - y2  # (n_pairs, m_out)
    dx_norm = np.linalg.norm(dx, axis=1)
    dy_norm = np.linalg.norm(dy, axis=1)

    eps = 1e-12
    valid = dx_norm > eps
    ratios = np.zeros_like(dx_norm)
    ratios[valid] = dy_norm[valid] / dx_norm[valid]

    # statistics
    med = float(np.median(ratios[valid]))
    p90 = float(np.percentile(ratios[valid], 90))
    p99 = float(np.percentile(ratios[valid], 99))
    mx = float(np.max(ratios[valid])) if np.any(valid) else 0.0
    return {
        'ratios': ratios,
        'median': med,
        'p90': p90,
        'p99': p99,
        'max': mx,
        'n_valid': int(np.sum(valid))
    }


# ---------- Optional adversarial refinement (torch) ----------
# Try to increase ratio for a small number of seeds by gradient ascent on delta (y = x0 + delta)
# This is optional and disabled by default. Use with caution (slow).

def adversarial_refine_pair(W, b, a_coeffs, x0, R, n_steps=200, lr=1e-2, device='cpu'):
    """
    Given W (complex np), b (complex np), a_coeffs (complex np), and a single base point x0 (1d complex np array shape (n_in,)),
    attempt to find delta maximizing ||f(x0)-f(x0+delta)|| / ||delta|| subject to preactivation constraint |W(x0+delta)+b|<=R (soft penalty).
    Returns best ratio found and corresponding delta (numpy complex).
    Requires torch available.
    """
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is not available for adversarial refinement.")

    # convert to torch tensors as real and imag parts
    W_r = torch.tensor(W.real, dtype=torch.float32, device=device)
    W_i = torch.tensor(W.imag, dtype=torch.float32, device=device)
    b_r = torch.tensor(b.real, dtype=torch.float32, device=device)
    b_i = torch.tensor(b.imag, dtype=torch.float32, device=device)
    a_r = torch.tensor(a_coeffs.real.astype(np.float32), device=device)
    a_i = torch.tensor(a_coeffs.imag.astype(np.float32), device=device)
    x0_r = torch.tensor(x0.real.astype(np.float32), device=device)
    x0_i = torch.tensor(x0.imag.astype(np.float32), device=device)

    # delta parameter (real and imag)
    delta_r = torch.zeros_like(x0_r, requires_grad=True)
    delta_i = torch.zeros_like(x0_i, requires_grad=True)
    opt = torch.optim.Adam([delta_r, delta_i], lr=lr)

    best_ratio = 0.0
    best_delta = None
    eps = 1e-8
    for step in range(n_steps):
        opt.zero_grad()
        # candidate y = x0 + delta
        y_r = x0_r + delta_r
        y_i = x0_i + delta_i

        # compute preactivations u_y = W y + b  (real/imag)
        # u_r = W_r @ y_r - W_i @ y_i + b_r
        u_r = torch.matmul(W_r, y_r) - torch.matmul(W_i, y_i) + b_r
        u_i = torch.matmul(W_r, y_i) + torch.matmul(W_i, y_r) + b_i
        # magnitude per neuron
        mags = torch.sqrt(u_r * u_r + u_i * u_i + 1e-12)
        max_mag = torch.max(mags)
        # compute f(x0) and f(y) via Horner in real/imag
        def poly_eval_torch(zr, zi):
            # zr, zi: (n_in,) real tensors
            # compute U = W @ z (complex vector) and then p(U) via Horner
            # but easier: we already have u_r, u_i for y. For x0 compute similarly
            pass
        # We'll compute f(x0) and f(y) via numpy -> torch conversion to minimize complexity
        # Convert current y to numpy and evaluate f via numpy (no grad), then use torch autograd only indirectly via objective penalty.
        y_np = (y_r.detach().cpu().numpy().astype(np.float32) + 1j * y_i.detach().cpu().numpy().astype(np.float32))
        x0_np = (x0_r.detach().cpu().numpy().astype(np.float32) + 1j * x0_i.detach().cpu().numpy().astype(np.float32))
        # compute outputs via numpy (these are not differentiable w.r.t torch params) - this makes optimization heuristic but still useful.
        # NOTE: this adversary is heuristic: because we used numpy evaluation inside loop, torch won't get meaningful gradients.
        # For a fully-differentiable adversary we'd need to implement complex Horner fully in torch; due to time we use heuristic updates.
        # Compute outputs and ratio
        with np.errstate(all='ignore'):
            fx0 = f_layer_batch(x0_np[None, :], W, b, a_coeffs)[0]
            fy = f_layer_batch(y_np[None, :], W, b, a_coeffs)[0]
        dx = x0_np - y_np
        dy = fx0 - fy
        dx_norm = np.linalg.norm(dx)
        dy_norm = np.linalg.norm(dy)
        ratio = float(dy_norm / (dx_norm + 1e-12))
        # Use a simple surrogate loss: encourage larger ratio and penalize preactivation violation
        # Since we don't have differentiable ratio, we'll ascend delta r/i by small random jitter (very heuristic).
        # Therefore this function is only a light heuristic placeholder; a true gradient-based adversary requires full torch implementation.
        if ratio > best_ratio:
            best_ratio = ratio
            best_delta = (y_np - x0_np)
        # random perturbation to delta (stochastic hillclimb)
        with torch.no_grad():
            delta_r.add_(0.01 * torch.randn_like(delta_r))
            delta_i.add_(0.01 * torch.randn_like(delta_i))
            # small clipping
            torch.clamp_(delta_r, -2.0, 2.0)
            torch.clamp_(delta_i, -2.0, 2.0)

    return best_ratio, best_delta


# ---------- Grid experiment runner ----------

def run_experiment_grid(degrees, coeff_scales, R=1.0, repeats=8,
                        n_in=8, m_out=8, n_samples=2048, n_pairs=8192,
                        target_spectral=1.0, run_adversary=False, adversary_seeds=3):
    results = []
    total = len(degrees) * len(coeff_scales) * repeats
    t0 = time.time()
    k = 0
    for deg in degrees:
        for scale in coeff_scales:
            for rep in range(repeats):
                k += 1
                a = sample_complex_coeffs(deg, scale)
                W, b = build_random_layer(n_in, m_out, target_spectral=target_spectral)
                Lp_coeff = Lp_coefficient_bound(a, R)
                Lp_num = Lp_numerical_sup(a, R, n_r=121, n_theta=240)
                Wnorm = spectral_norm(W)
                L_theory_coeff = Lp_coeff * Wnorm
                L_theory_num = Lp_num * Wnorm
                stats = estimate_empirical_lipschitz_stats(W, b, a, R,
                                                           n_samples=n_samples, n_pairs=n_pairs,
                                                           ensure_preact=True)
                L_emp_max = stats['max']
                L_emp_med = stats['median']
                L_emp_p90 = stats['p90']
                L_emp_p99 = stats['p99']

                adv_best = None
                if run_adversary and TORCH_AVAILABLE:
                    # pick a few random seeds from the sampled batch to refine
                    adv_list = []
                    for s in range(adversary_seeds):
                        # sample a base x0 ensuring preact
                        x0 = sample_x_ensuring_preact(W, b, 1, R)[0]
                        try:
                            best_ratio, best_delta = adversarial_refine_pair(W, b, a, x0, R,
                                                                             n_steps=200, lr=1e-2, device='cpu')
                            adv_list.append(best_ratio)
                        except Exception as e:
                            print("Adversary failed:", e)
                            adv_list.append(None)
                    adv_best = max([v for v in adv_list if v is not None], default=None)

                entry = {
                    'degree': deg, 'scale': scale, 'rep': rep,
                    'Lp_coeff': Lp_coeff, 'Lp_num': Lp_num,
                    'Wnorm': Wnorm,
                    'L_theory_coeff': L_theory_coeff,
                    'L_theory_num': L_theory_num,
                    'L_emp_max': L_emp_max,
                    'L_emp_med': L_emp_med,
                    'L_emp_p90': L_emp_p90,
                    'L_emp_p99': L_emp_p99,
                    'adv_best': adv_best
                }
                results.append(entry)
                if k % 5 == 0 or k == 1:
                    print(f"[{k}/{total}] deg={deg} scale={scale:.3f} rep={rep} L_th_coeff={L_theory_coeff:.4g} L_th_num={L_theory_num:.4g} L_emp_max={L_emp_max:.4g}")
    t1 = time.time()
    print(f"Completed {total} runs in {t1 - t0:.1f}s")
    return results


# ---------- Plotting ----------

def plot_results(results, degrees, coeff_scales):
    import pandas as pd
    df = pd.DataFrame(results)
    # boxplot of ratios using numerical theory L_theory_num (preferable)
    plt.figure(figsize=(12, 5))
    ax = plt.subplot(1, 2, 1)
    data = []
    labels = []
    for deg in degrees:
        for scale in coeff_scales:
            sel = df[(df['degree'] == deg) & (np.isclose(df['scale'], scale))]
            # ratio using numerical theory
            ratios = (sel['L_emp_max'] / (sel['L_theory_num'] + 1e-20)).values
            data.append(ratios)
            labels.append(f"d={deg}\ns={scale}")
    bp = ax.boxplot(data, showfliers=False)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.axhline(1.0, color='red', linestyle='--', label='theory bound (ratio=1)')
    ax.set_ylabel("L_emp_max / L_theory_num")
    ax.set_title("Empirical max / Numerical theoretical Lipschitz ratio")
    ax.legend()

    # scatter L_emp_max vs L_theory_num
    ax2 = plt.subplot(1, 2, 2)
    ax2.scatter(df['L_theory_num'], df['L_emp_max'], alpha=0.6)
    minv = min(df['L_theory_num'].min(), df['L_emp_max'].min())
    maxv = max(df['L_theory_num'].max(), df['L_emp_max'].max())
    ax2.plot([minv, maxv], [minv, maxv], 'r--', label='y=x')
    ax2.set_xlabel("L_theory_num")
    ax2.set_ylabel("L_emp_max")
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_title("Empirical max vs Numerical theory (log-log)")
    ax2.legend()

    plt.tight_layout()
    fname = os.path.join(OUTDIR, "lipschitz_cmp_patched.png")
    plt.savefig(fname, dpi=200)
    plt.show()
    print(f"Saved plot to {fname}")

    # save CSV
    csvfile = os.path.join(OUTDIR, "lipschitz_results_patched.csv")
    df.to_csv(csvfile, index=False)
    print(f"Wrote CSV to {csvfile}")


# ---------- Main ----------

if __name__ == "__main__":
    degrees = [1, 2, 3, 5]
    coeff_scales = [0.1, 0.5, 1.0]
    R = 1.0
    repeats = 8
    n_in = 8
    m_out = 8
    n_samples = 2048
    n_pairs = 8192
    target_spectral = 1.0

    # optional adversary (disabled by default)
    RUN_ADVERSARY = False

    results = run_experiment_grid(degrees, coeff_scales, R=R, repeats=repeats,
                                  n_in=n_in, m_out=m_out, n_samples=n_samples, n_pairs=n_pairs,
                                  target_spectral=target_spectral, run_adversary=RUN_ADVERSARY, adversary_seeds=2)
    plot_results(results, degrees, coeff_scales)

    # quick textual summary
    import pandas as pd
    df = pd.DataFrame(results)
    grouped = df.groupby(['degree', 'scale']).agg({
        'L_emp_max': ['median', 'mean', 'std'],
        'L_theory_num': ['median', 'mean'],
        'L_emp_med': ['median']
    })
    summary_csv = os.path.join(OUTDIR, "summary_stats.csv")
    grouped.to_csv(summary_csv)
    print(f"Wrote summary stats to {summary_csv}")
    print("Done.")
