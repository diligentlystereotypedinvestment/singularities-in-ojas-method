import itertools
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def qr_oja_step_np(W: np.ndarray, x: np.ndarray, eta: float) -> np.ndarray:
    """Exact rank-1 QR-Oja step W_{t+1} = qr(W_t + eta x x^T W_t) with R_ii > 0."""
    M_W = W + eta * np.outer(x, x @ W)
    Q, R = np.linalg.qr(M_W, mode="reduced")
    return Q * np.where(np.diag(R) < 0.0, -1.0, 1.0)


def top2_svals(W: np.ndarray) -> tuple[float, float]:
    """Singular values sigma_1 >= sigma_2 of Psi_2^T W (top 2x2 block in eigenbasis)."""
    s = np.linalg.svd(W[:2, :], compute_uv=False)
    return float(s[0]), float(s[1])


def simulate_warmup(
    eigvals: np.ndarray,
    seed: int = 7,
    eta_stage1: float = 0.18,
    eta_stage2: float = 0.25,
    s2_thresh: float = 0.015,
    s1_thresh: float = 1e-3,
):
    """
    Rare-event warmup using actual N(0, A) draws:
      - Stage 1: steer from non-Schubert init (sigma = [0.71, 0.71]) onto D_2^(1) (sigma_2 -> 0)
      - Stage 2: steer from D_2^(1) into N_eps(D_2^(2)) (sigma_1 -> 0)
    """
    rng = np.random.default_rng(seed)
    stds = np.sqrt(eigvals)

    # Non-Schubert initialization: principal angles theta_1 = theta_2 = pi/4
    W = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [0.0, 1.0],
    ], dtype=float) / math.sqrt(2.0)

    s_hist = [0.0]
    s1, s2 = top2_svals(W)
    s1_hist, s2_hist = [s1], [s2]
    s_cur = 0.0

    # Stage 1: Full Rank 2 -> Rank 1 Drop (D_2^(1))
    for _ in range(35):
        cands = rng.standard_normal((16, 4)) * stds
        best_W, best_s1, best_s2 = None, -1.0, np.inf
        fallback = None
        for x in cands:
            W_new = qr_oja_step_np(W, x, eta_stage1)
            ns1, ns2 = top2_svals(W_new)
            if ns1 >= 0.68 and ns2 < best_s2:
                best_W, best_s1, best_s2 = W_new, ns1, ns2
            if fallback is None or (ns2 - 0.5 * ns1) < fallback[0]:
                fallback = (ns2 - 0.5 * ns1, W_new, ns1, ns2)
        if best_W is None:
            _, best_W, best_s1, best_s2 = fallback
        W = best_W
        s_cur += eta_stage1
        s_hist.append(s_cur)
        s1_hist.append(best_s1)
        s2_hist.append(best_s2)
        if best_s2 < s2_thresh:
            break
    s_rank1 = s_cur

    # Stage 2: Rank 1 -> Rank 0 Deep Singularity (N_eps(D_2^(2)))
    for _ in range(45):
        cands = rng.standard_normal((28, 4)) * stds
        best_W, best_s1, best_s2 = None, np.inf, np.inf
        for x in cands:
            W_new = qr_oja_step_np(W, x, eta_stage2)
            ns1, ns2 = top2_svals(W_new)
            if ns1 < best_s1:
                best_W, best_s1, best_s2 = W_new, ns1, ns2
        W = best_W
        s_cur += eta_stage2
        s_hist.append(s_cur)
        s1_hist.append(best_s1)
        s2_hist.append(best_s2)
        if best_s1 < s1_thresh:
            break
    s_rank0 = s_cur

    return W, s_hist, s1_hist, s2_hist, s_rank1, s_rank0


def simulate_unconditioned_recovery(
    W_start: np.ndarray,
    s_start: float,
    eigvals: np.ndarray,
    eta_rec: float = 2.5e-5,
    T_rec: float = 10.5,
    record_every: int = 200,
    seed: int = 2026,
):
    """
    100% unconditioned i.i.d. N(0, A) rank-1 QR-Oja recovery.
    Uses exact unrolled 4x2 modified Gram-Schmidt (identical to R_ii > 0 thin QR)
    so 400k+ iterations complete in under a second.
    """
    rng = np.random.default_rng(seed)
    stds = np.sqrt(eigvals)
    n_steps = int(round(T_rec / eta_rec))
    chunk_size = 20_000

    a0, a1, a2, a3 = W_start[:, 0].tolist()
    b0, b1, b2, b3 = W_start[:, 1].tolist()

    s_rec, s1_rec, s2_rec, W_snaps = [], [], [], []
    step = 0
    sqrt = math.sqrt

    while step < n_steps:
        m = min(chunk_size, n_steps - step)
        X_chunk = (rng.standard_normal((m, 4)) * stds).tolist()
        for x0, x1, x2, x3 in X_chunk:
            # Rank-1 Hebbian update: V = W + eta * x (x^T W)
            c0 = eta_rec * (x0 * a0 + x1 * a1 + x2 * a2 + x3 * a3)
            c1 = eta_rec * (x0 * b0 + x1 * b1 + x2 * b2 + x3 * b3)
            a0 += c0 * x0
            a1 += c0 * x1
            a2 += c0 * x2
            a3 += c0 * x3
            b0 += c1 * x0
            b1 += c1 * x1
            b2 += c1 * x2
            b3 += c1 * x3

            # Exact thin QR with R_11 > 0, R_22 > 0
            inv_n0 = 1.0 / sqrt(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3)
            a0 *= inv_n0
            a1 *= inv_n0
            a2 *= inv_n0
            a3 *= inv_n0

            proj = a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3
            b0 -= proj * a0
            b1 -= proj * a1
            b2 -= proj * a2
            b3 -= proj * a3

            inv_n1 = 1.0 / sqrt(b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3)
            b0 *= inv_n1
            b1 *= inv_n1
            b2 *= inv_n1
            b3 *= inv_n1

            step += 1
            if step % record_every == 0 or step == n_steps:
                W_now = np.array([[a0, b0], [a1, b1], [a2, b2], [a3, b3]])
                ns1, ns2 = top2_svals(W_now)
                s_rec.append(s_start + step * eta_rec)
                s1_rec.append(ns1)
                s2_rec.append(ns2)
                W_snaps.append(W_now)

    return np.array(s_rec), np.array(s1_rec), np.array(s2_rec), W_snaps


def deterministic_overlay(W_start: np.ndarray, s_start: float, s_rec: np.ndarray, eigvals: np.ndarray):
    """Exact continuous-time deterministic Oja flow W(t) = qr(exp(A t) W_start)."""
    s1_det, s2_det = [], []
    for s in s_rec:
        dt = s - s_start
        # Shift exponent by max(eigvals)*dt for numerical stability
        scale = np.exp((eigvals - eigvals[0]) * dt)
        Q, R = np.linalg.qr(scale[:, None] * W_start, mode="reduced")
        Q *= np.where(np.diag(R) < 0.0, -1.0, 1.0)
        ns1, ns2 = top2_svals(Q)
        s1_det.append(ns1)
        s2_det.append(ns2)
    return np.array(s1_det), np.array(s2_det)


def dominant_plucker_subset(W: np.ndarray) -> tuple[int, int]:
    """Return 1-indexed coordinate pair {i, j} with largest Plucker coordinate |omega_{i,j}|."""
    combos = list(itertools.combinations(range(4), 2))
    best_S = max(combos, key=lambda S: abs(np.linalg.det(W[list(S), :])))
    return best_S[0] + 1, best_S[1] + 1


def main():
    # Distinct eigenvalues: Delta_1 = 8.0 - 0.8 = 7.2 (1<->4), Delta_2 = 2.8 - 2.2 = 0.6 (2<->3)
    eigvals = np.array([8.0, 2.8, 2.2, 0.8])
    eta_rec = 2.5e-5
    T_rec = 11.5

    W_hit, s_w, s1_w, s2_w, s_rank1, s_rank0 = simulate_warmup(eigvals, seed=7)
    s_rec, s1_rec, s2_rec, W_snaps = simulate_unconditioned_recovery(
        W_hit, s_rank0, eigvals, eta_rec=eta_rec, T_rec=T_rec, record_every=200, seed=2026
    )
    s1_det, s2_det = deterministic_overlay(W_hit, s_rank0, s_rec, eigvals)

    s_all = np.concatenate([s_w, s_rec])
    s1_all = np.concatenate([s1_w, s1_rec])
    s2_all = np.concatenate([s2_w, s2_rec])
    s_end = float(s_all[-1])

    # Detect recovery milestones directly from simulated data
    idx_escape = int(np.argmax(s1_rec >= 0.05))
    idx_j1 = int(np.argmax(s1_rec >= 0.50))
    idx_j2 = int(np.argmax(s2_rec >= 0.50))
    s_escape = float(s_rec[idx_escape])
    s_j1 = float(s_rec[idx_j1])
    s_j2 = float(s_rec[idx_j2])

    # Identify active saddle at the midpoint of the Rank-1 plateau
    s_mid = 0.5 * (s_j1 + s_j2)
    idx_mid = int(np.argmin(np.abs(s_rec - s_mid)))
    p_i, p_j = dominant_plucker_subset(W_snaps[idx_mid])
    drop_idx = 4 if p_j == 3 else 3  # which of {3, 4} was swapped out first
    keep_idx = p_j                    # which of {3, 4} remained on the plateau

    print(f"Rank-1 hit at s = {s_rank1:.2f} | Rank-0 hit at s = {s_rank0:.2f}")
    print(f"Jump 1 (sigma_1=0.5) at s = {s_j1:.2f} | Jump 2 (sigma_2=0.5) at s = {s_j2:.2f}")
    print(f"Active Rank-1 plateau saddle: {{{p_i}, {p_j}}} "
          f"(sigma_1={s1_rec[idx_mid]:.4f}, sigma_2={s2_rec[idx_mid]:.4f})")

    # --- Plot matching Diagram A aesthetic ---
    fig, ax = plt.subplots(figsize=(13.5, 6.8), dpi=180)

    # Four pastel vertical shaded regions
    ax.axvspan(0.0, s_rank1, color="#d8f0d8", alpha=0.65, zorder=0)       # Full Rank 2
    ax.axvspan(s_rank1, s_rank0, color="#fde6c4", alpha=0.65, zorder=0)   # Rank 1 Drop
    ax.axvspan(s_rank0, s_escape, color="#f9d6df", alpha=0.65, zorder=0)  # Rank 0 Singularity
    ax.axvspan(s_escape, s_end, color="#d7ecfa", alpha=0.65, zorder=0)    # Two-Stage Recovery

    # Faint dashed deterministic flow overlay for reference
    ax.plot(s_rec, s1_det, color="#1f77b4", ls=":", lw=1.3, alpha=0.55, zorder=2)
    ax.plot(s_rec, s2_det, color="#d62728", ls=":", lw=1.3, alpha=0.55, zorder=2)

    # Simulated stochastic QR-Oja curves
    ax.plot(s_all, s1_all, color="#1471b8", lw=2.6, zorder=3)
    ax.plot(s_all, s2_all, color="#d62728", lw=2.6, zorder=3)

    # Milestone markers
    ax.scatter([s_rank1], [s2_w[-1] if s_rank1 == s_rank0 else s2_w[s_w.index(s_rank1)]],
               s=85, facecolor="#ff7f0e", edgecolor="black", lw=1.3, zorder=5)
    ax.scatter([s_rank0], [s1_w[-1]],
               s=85, facecolor="#d62728", edgecolor="black", lw=1.3, zorder=5)
    ax.scatter([s_end * 0.94], [s2_rec[np.argmin(np.abs(s_rec - s_end * 0.94))]],
               s=95, facecolor="#1471b8", edgecolor="#d62728", lw=2.0, zorder=5)

    # Vertical dashed lines at Jump 1 and Jump 2
    ax.axvline(s_j1, color="#333333", ls="--", lw=1.3, zorder=2)
    ax.axvline(s_j2, color="#333333", ls="--", lw=1.3, zorder=2)

    # Callout boxes
    ax.annotate(
        f"Jump 1 ($s_1={s_j1:.2f}$): Swap ${p_i}\\leftrightarrow {drop_idx}$\n(Rank $0 \\to 1$)",
        xy=(s_j1, 0.50), xytext=(s_j1 + 0.45, 0.50),
        va="center", fontsize=9.5, fontweight="bold", color="#111111",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#eef6fc", edgecolor="#1471b8", lw=1.2),
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.1),
    )
    ax.annotate(
        f"Jump 2 ($s_2={s_j2:.2f}$): Swap $2\\leftrightarrow {keep_idx}$\n(Rank $1 \\to 2$)",
        xy=(s_j2, 0.50), xytext=(s_j2 + 0.45, 0.50),
        va="center", fontsize=9.5, fontweight="bold", color="#111111",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fdf2f2", edgecolor="#d62728", lw=1.2),
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.1),
    )
    ax.text(
        s_mid, 0.14,
        f"Rank-1 Plateau at $\\{{{p_i}, {p_j}\\}} \\in \\mathcal{{D}}_2^{{(1)}}$\n"
        f"($\\sigma_1 \\approx {s1_rec[idx_mid]:.2f},\\; \\sigma_2 \\approx {s2_rec[idx_mid]:.2f}$)",
        ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1471b8",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#eef6fc", edgecolor="#1471b8", lw=1.3),
    )

    # Phase headers along the top border
    regions = [
        (0.0, s_rank1, "Full Rank 2", "#1e6f2c"),
        (s_rank1, s_rank0, r"Rank 1 Drop $\mathcal{D}_2^{(1)}$", "#c85a00"),
        (s_rank0, s_escape, r"Rank 0 $\mathcal{D}_2^{(2)}$", "#a1104a"),
        (s_escape, s_end, "Two-Stage Recovery", "#0b3d75"),
    ]
    for x0, x1, label, col in regions:
        ax.text(0.5 * (x0 + x1), 1.075, label, ha="center", va="bottom",
                fontsize=9.5, fontweight="bold", color=col)

    ax.set_xlim(0.0, s_end)
    ax.set_ylim(-0.06, 1.06)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel(r"Cumulative Effective Time $s_t = \sum_{m < t} \eta_m$", fontsize=11, fontweight="bold")
    ax.set_ylabel(r"Singular Values $\sigma_j(\Psi_2^\top W_t)$", fontsize=11, fontweight="bold")
    ax.set_title(
        r"Simulated Evolution of Singular Values $\sigma_j(\Psi_2^\top W_t)$ in $\mathrm{Gr}(2, 4)$: "
        r"Rank Drops and Two-Stage Recovery",
        fontsize=12.5, fontweight="bold", pad=28,
    )
    ax.grid(ls="--", alpha=0.35)

    # Boxed legend outside to the right
    handles = [
        Line2D([0], [0], color="#1471b8", lw=2.6, label=r"$\sigma_1$ (Largest Singular Value)"),
        Line2D([0], [0], color="#d62728", lw=2.6, label=r"$\sigma_2$ (Smallest Singular Value)"),
        Line2D([0], [0], color="#444444", lw=1.4, ls=":", label=r"Deterministic flow (from hit)"),
        Patch(facecolor="#d8f0d8", label=rf"Full Rank 2 ($s \in [0, {s_rank1:.1f}]$)"),
        Patch(facecolor="#fde6c4", label=rf"Rank 1 Drop $\mathcal{{D}}_2^{{(1)}}$ ($s \in [{s_rank1:.1f}, {s_rank0:.1f}]$)"),
        Patch(facecolor="#f9d6df", label=rf"Rank 0 Singularity $\mathcal{{D}}_2^{{(2)}}$ ($s \in [{s_rank0:.1f}, {s_escape:.1f}]$)"),
        Patch(facecolor="#d7ecfa", label=rf"Two-Stage Recovery ($s \in [{s_escape:.1f}, {s_end:.1f}]$)"),
    ]
    ax.legend(handles=handles, title="Legend", title_fontproperties={"weight": "bold"},
              loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=True, fontsize=8.8)

    fig.tight_layout()
    out_file = "oja_gr24_rank_drops_simulated.png"
    fig.savefig(out_file, dpi=180, bbox_inches="tight")
    print(f"Saved figure to {out_file}")


if __name__ == "__main__":
    main()
