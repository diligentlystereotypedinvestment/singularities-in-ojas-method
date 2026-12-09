 """
Oja's method for streaming PCA (CMSC 35410, Project 9), in PyTorch.

Compares, on Gaussian data x ~ N(0, Sigma):
  * plain Oja:     W_{t+1} = qr(W_t + eta_t x_t x_t^T W_t),  eta_t = a / (t + t0)
  * averaged Oja:  same update with slower steps eta_t = c / (t + t0)^alpha,
                   then the top-k eigenspace of the average of W_s W_s^T
                   over the second half of the run (Polyak-Ruppert averaging)
  * offline:       top-k eigenspace of the sample covariance (1/t) sum_s x_s x_s^T
against Anderson's limit  t * E||sin Theta||_F^2 -> sum_{i<=k<j} l_i l_j / (l_i - l_j)^2.

All R independent runs are simulated at once (batched along dimension 0).
Sigma is taken diagonal (no loss of generality: rotating the data rotates
every estimator the same way), so the true top-k eigenspace is span(e_1..e_k).
"""

import math
import torch


# ----------------------------------------------------------------------------- helpers

def sin_theta_sq(W, k):
    """||sin Theta||_F^2 between span(W) and span(e_1, ..., e_k).

    W: (R, n, k) with orthonormal columns.  Since V = [e_1 .. e_k],
    ||V^T W||_F^2 = sum of cos^2 of the principal angles, so
    ||sin Theta||_F^2 = k - ||W[:, :k, :]||_F^2.
    """
    return k - (W[:, :k, :] ** 2).sum(dim=(1, 2))


def top_k_eigvecs(M, k):
    """Top-k eigenvectors of a batch of symmetric matrices M: (R, n, n) -> (R, n, k)."""
    _, vecs = torch.linalg.eigh(M)           # eigenvalues in ascending order
    return vecs[:, :, -k:]


def anderson_constant(lam, k):
    """sum_{i <= k < j} l_i l_j / (l_i - l_j)^2  (eigenvalues in decreasing order)."""
    return sum(lam[i] * lam[j] / (lam[i] - lam[j]) ** 2
               for i in range(k) for j in range(k, len(lam)))


def plain_oja_constant(lam, k, a):
    """Predicted limit of t * E||sin Theta||_F^2 for plain Oja with eta_t = a/t.

    Near the optimum, the (j, i) entry of the angle matrix (i <= k < j) behaves
    like scalar SGD with curvature h = l_i - l_j and gradient-noise variance
    s = l_i l_j; with step a/t its limit is a^2 s / (2 a h - 1), which equals
    Anderson's term s / h^2 only when a h = 1.  Needs a (l_k - l_{k+1}) > 1/2.
    """
    return sum(a * a * lam[i] * lam[j] / (2 * a * (lam[i] - lam[j]) - 1)
               for i in range(k) for j in range(k, len(lam)))


def oja_step(W, x, eta):
    """One Oja step for a batch.  W: (R, n, k), x: (R, n), eta: float.

    W + eta * x (x^T W), then re-orthonormalize; the QR keeps span unchanged
    and returns a matrix with orthonormal columns.
    """
    xW = torch.einsum("rn,rnk->rk", x, W)                    # x^T W, shape (R, k)
    W = W + eta * x[:, :, None] * xW[:, None, :]             # rank-one update
    W, _ = torch.linalg.qr(W)                                # keep Q, drop R
    return W


# ----------------------------------------------------------------------------- experiment

def run(lam, k=2, log2_T=16, R=500, a=1.0, t0=None,
        c=1.0, alpha=0.6, burn_log2=4, seed=0, device="cpu", dtype=torch.float64):
    """Simulate R runs for T = 2**log2_T samples.

    Returns a dict of curves evaluated at the checkpoints t = 2^1, ..., 2^log2_T:
    t * mean ||sin Theta||_F^2 for each method, plus the two predicted constants.
    The averaged-Oja value at checkpoint t averages W_s W_s^T over s in (t/2^burn_log2, t]:
    the first fraction 2^-burn_log2 of the run is discarded as burn-in.  (Averaging over
    only (t/2, t] would use half the samples and double the error.)
    """
    g = torch.Generator(device=device).manual_seed(seed)
    lam_t = torch.tensor(lam, dtype=dtype, device=device)
    n = len(lam)
    sqrt_lam = lam_t.sqrt()
    if t0 is None:
        t0 = 5.0 * a * lam[0]                  # damp the first few, very noisy steps

    # Same random orthonormal start (uniform on the Grassmannian) for both Oja variants.
    G = torch.randn(R, n, k, generator=g, dtype=dtype, device=device)
    W0, _ = torch.linalg.qr(G)
    W_plain = W0.clone()
    W_avg = W0.clone()

    S = torch.zeros(R, n, n, dtype=dtype, device=device)       # running sum of x x^T
    P_cum = torch.zeros(R, n, n, dtype=dtype, device=device)   # running sum of W W^T (averaged run)
    snapshots = {0: P_cum.clone()}                             # P_cum at earlier checkpoints

    checkpoints = {2 ** j for j in range(1, log2_T + 1)}
    out = {"t": [], "plain": [], "averaged": [], "offline": []}

    for t in range(1, 2 ** log2_T + 1):
        x = torch.randn(R, n, generator=g, dtype=dtype, device=device) * sqrt_lam  # x ~ N(0, diag(lam))

        W_plain = oja_step(W_plain, x, a / (t + t0))
        W_avg = oja_step(W_avg, x, c / (t + t0) ** alpha)

        S += x[:, :, None] * x[:, None, :]
        P_cum += W_avg @ W_avg.transpose(1, 2)

        if t in checkpoints:
            V_off = top_k_eigvecs(S / t, k)
            start = t >> burn_log2                        # t / 2^burn_log2, a stored checkpoint
            if start < 2:                                 # (or 0 for small t)
                start = 0
            P_bar = (P_cum - snapshots[start]) / (t - start)
            V_avg = top_k_eigvecs(P_bar, k)               # average over s in (start, t]
            out["t"].append(t)
            out["plain"].append(t * sin_theta_sq(W_plain, k).mean().item())
            out["averaged"].append(t * sin_theta_sq(V_avg, k).mean().item())
            out["offline"].append(t * sin_theta_sq(V_off, k).mean().item())
            snapshots[t] = P_cum.clone()

    out["anderson"] = anderson_constant(lam, k)
    out["plain_predicted"] = plain_oja_constant(lam, k, a)
    return out


def plot(out, lam, k, path="oja_vs_anderson.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(out["t"], out["offline"], "o-", label="offline (sample covariance)")
    ax.plot(out["t"], out["plain"], "s-", label="Oja, $\\eta_t=a/(t+t_0)$")
    ax.plot(out["t"], out["averaged"], "^-", label="Oja + Polyak–Ruppert averaging")
    ax.axhline(out["anderson"], color="k", ls="--", label=f"Anderson's limit = {out['anderson']:.2f}")
    ax.axhline(out["plain_predicted"], color="C1", ls=":",
               label=f"predicted plain-Oja limit = {out['plain_predicted']:.2f}")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("number of samples $t$")
    ax.set_ylabel("$t\\cdot\\mathbb{E}\\,\\|\\sin\\Theta\\|_F^2$")
    ax.set_title(f"n={len(lam)}, k={k}, spectrum {lam[:k+1]}...")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return path


if __name__ == "__main__":
    lam = [4.0, 2.5, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]   # gap lambda_2 - lambda_3 = 1.5
    k = 2
    out = run(lam, k=k, log2_T=16, R=500, a=1.0, c=1.0, alpha=0.6, seed=0)

    print(f"Anderson's limit: {out['anderson']:.3f}   "
          f"predicted plain-Oja limit (a={1.0}): {out['plain_predicted']:.3f}")
    print(f"{'t':>7} {'offline':>9} {'Oja':>9} {'Oja+avg':>9}")
    for t, off, pl, av in zip(out["t"], out["offline"], out["plain"], out["averaged"]):
        print(f"{t:>7} {off:>9.3f} {pl:>9.3f} {av:>9.3f}")
    print("saved", plot(out, lam, k))
