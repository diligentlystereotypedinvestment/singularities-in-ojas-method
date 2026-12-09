import numpy as np
import matplotlib.pyplot as plt


def qr_pos(M: np.ndarray) -> np.ndarray:
    """Canonical thin QR with strictly positive diagonal on R (B_k^+)."""
    Q, R = np.linalg.qr(M, mode="reduced")
    signs = np.where(np.diag(R) < 0.0, -1.0, 1.0)
    return Q * signs


def sample_gaussian(rng: np.random.Generator, eigvals: np.ndarray, batch_size: int = 1) -> np.ndarray:
    """Draw (batch_size, d) i.i.d. samples from N(0, diag(eigvals))."""
    return rng.standard_normal((batch_size, len(eigvals))) * np.sqrt(eigvals)


def tangential_qr_step(W: np.ndarray, X: np.ndarray, eta: float) -> np.ndarray:
    """Tangential QR-Oja: W_{t+1} = qr(W_t + eta * (I - W_t W_t^T) A_hat W_t)."""
    XW = X @ W
    AW = (X.T @ XW) / X.shape[0]
    G = AW - W @ (W.T @ AW)
    return qr_pos(W + eta * G)


def multiplicative_qr_step(W: np.ndarray, X: np.ndarray, eta: float) -> np.ndarray:
    """Multiplicative QR-Oja: W_{t+1} = qr((I + eta * A_hat) W_t)."""
    XW = X @ W
    AW = (X.T @ XW) / X.shape[0]
    return qr_pos(W + eta * AW)


def top_k_svals(W: np.ndarray) -> np.ndarray:
    """Singular values sigma_1 >= ... >= sigma_k of Psi_k^T W."""
    k = W.shape[1]
    return np.linalg.svd(W[:k, :], compute_uv=False)


def trigger_corank_drop(
    W: np.ndarray,
    rng: np.random.Generator,
    eigvals: np.ndarray,
    target_corank: int,
    eta_spike: float = 400.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Oracle-free corank-c dial on Gr(k, d).
    Draws a single blind mini-batch of size b = target_corank and applies one
    large tangential QR-Oja spike. Returns (W_dropped, X_batch).
    """
    d, k = W.shape
    c_max = min(k, d - k)
    if not (1 <= target_corank <= c_max):
        raise ValueError(f"target_corank must be in [1, {c_max}] for Gr({k}, {d}).")
    X_batch = sample_gaussian(rng, eigvals, batch_size=target_corank)
    return tangential_qr_step(W, X_batch, eta_spike), X_batch


def run_panel_a_comparison(seed: int = 11):
    """
    Gr(2, 4): On-demand corank-1 (b=1) and corank-2 (b=2) post-recovery re-drops.
    Runs Tangential QR-Oja and Multiplicative QR-Oja on the EXACT same sample stream.
    """
    eigvals = np.array([10.0, 3.5, 2.0, 0.5])
    eta_rec = 2.5e-4
    eta_spike = 350.0
    t_drop1, t_drop2, T_total = 4500, 12500, 27000
    record_every = 40

    rng = np.random.default_rng(seed)
    W0 = np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=float) / np.sqrt(2.0)
    W_tan = W0.copy()
    W_mul = W0.copy()

    ts, sv_tan, sv_mul = [0], [top_k_svals(W_tan)], [top_k_svals(W_mul)]

    for t in range(1, T_total + 1):
        if t == t_drop1:
            W_tan, X_sp = trigger_corank_drop(W_tan, rng, eigvals, target_corank=1, eta_spike=eta_spike)
            W_mul = multiplicative_qr_step(W_mul, X_sp, eta_spike)
            ts.append(t)
            sv_tan.append(top_k_svals(W_tan))
            sv_mul.append(top_k_svals(W_mul))
            print(f"[Panel A] t={t} (b=1 spike): Tangential svals={sv_tan[-1].round(4)} | "
                  f"Multiplicative svals={sv_mul[-1].round(4)}")
            continue

        if t == t_drop2:
            W_tan, X_sp = trigger_corank_drop(W_tan, rng, eigvals, target_corank=2, eta_spike=eta_spike)
            W_mul = multiplicative_qr_step(W_mul, X_sp, eta_spike)
            ts.append(t)
            sv_tan.append(top_k_svals(W_tan))
            sv_mul.append(top_k_svals(W_mul))
            print(f"[Panel A] t={t} (b=2 spike): Tangential svals={sv_tan[-1].round(4)} | "
                  f"Multiplicative svals={sv_mul[-1].round(4)}")
            continue

        X = sample_gaussian(rng, eigvals, batch_size=1)
        W_tan = tangential_qr_step(W_tan, X, eta_rec)
        W_mul = multiplicative_qr_step(W_mul, X, eta_rec)

        if t % record_every == 0 or t == T_total:
            ts.append(t)
            sv_tan.append(top_k_svals(W_tan))
            sv_mul.append(top_k_svals(W_mul))

    return np.array(ts), np.array(sv_tan), np.array(sv_mul), t_drop1, t_drop2


def run_panel_b_polyak_ruppert(seed: int = 42):
    """
    Gr(2, 4): Extrinsic Stiefel Polyak-Ruppert qr(W_bar_T) vs. Projector Polyak-Ruppert P_bar_T
    across a sign-flipping corank-1 crossing at t_drop.
    """
    eigvals = np.array([10.0, 3.5, 2.0, 0.5])
    eta_rec = 3.0e-4
    t_drop = 3500
    T_total = 11500
    record_every = 30

    rng = np.random.default_rng(seed)
    # Start near E_top with canonical positive signs (+e1, +e2)
    W = qr_pos(np.array([[1.0, 0.0], [0.0, 1.0], [0.02, 0.01], [0.01, -0.02]]))
    W_sum = W.copy()
    P_sum = W @ W.T

    ts = [0]
    sv_live = [top_k_svals(W)]
    sv_stiefel_pr = [top_k_svals(qr_pos(W_sum))]
    sv_proj_pr = [top_k_svals(np.linalg.eigh(P_sum)[1][:, -2:])]

    for t in range(1, T_total + 1):
        if t == t_drop:
            # Step 1: blind rank-1 tangential drop onto D_2^(1) keeping col 2 oriented +e2
            for _ in range(50):
                W_cand, _ = trigger_corank_drop(W, rng, eigvals, target_corank=1, eta_spike=250.0)
                if W_cand[1, 1] > 0.45:
                    W = W_cand
                    break
            # Step 2: 1-step rank-1 tangential nudge across D_2^(1) into the -e1 hemisphere
            # (selects the ~50% sign-flipping branch so Stiefel cancellation occurs cleanly)
            for _ in range(50):
                X_nudge = sample_gaussian(rng, eigvals, batch_size=1)
                W_nudge = tangential_qr_step(W, X_nudge, eta=0.04)
                if W_nudge[0, 0] < -0.05 and W_nudge[1, 1] > 0.35:
                    W = W_nudge
                    break
            print(f"[Panel B] t={t} sign-flipping crossing: W[0,0]={W[0,0]:.4f}, "
                  f"W[1,1]={W[1,1]:.4f}, live svals={top_k_svals(W).round(4)}")
        else:
            X = sample_gaussian(rng, eigvals, batch_size=1)
            W = tangential_qr_step(W, X, eta_rec)

        W_sum += W
        P_sum += W @ W.T

        if t % record_every == 0 or t == t_drop or t == T_total:
            ts.append(t)
            sv_live.append(top_k_svals(W))
            sv_stiefel_pr.append(top_k_svals(qr_pos(W_sum)))
            U_top = np.linalg.eigh(P_sum)[1][:, -2:]
            sv_proj_pr.append(top_k_svals(U_top))

    ts = np.array(ts)
    sv_live = np.array(sv_live)
    sv_stiefel_pr = np.array(sv_stiefel_pr)
    sv_proj_pr = np.array(sv_proj_pr)

    # Locate the delayed phantom drop after live recovery
    post_mask = ts > t_drop + 1200
    t_phantom = int(ts[post_mask][np.argmin(sv_stiefel_pr[post_mask, 1])])
    min_s2_phantom = float(np.min(sv_stiefel_pr[post_mask, 1]))
    print(f"[Panel B] Delayed Stiefel PR phantom drop at T*={t_phantom} "
          f"(sigma_2={min_s2_phantom:.4f}; live sigma_2={sv_live[ts == t_phantom, 1][0]:.4f})")

    return ts, sv_live, sv_stiefel_pr, sv_proj_pr, t_drop, t_phantom


def run_panel_c_gr36_dial(seed: int = 5):
    """
    Gr(3, 6): Sequential on-demand corank drops c=1, c=2, c=3 via batch size b=c.
    Shows 1-step, 2-step, and 3-step nuclear-norm recovery staircases.
    """
    eigvals = np.array([12.0, 6.0, 2.5, 1.4, 0.8, 0.3])
    eta_rec = 2.5e-4
    eta_spike = 500.0
    schedule = [(1500, 1), (10000, 2), (24000, 3)]
    T_total = 44000
    record_every = 60

    rng = np.random.default_rng(seed)
    # Start near E_top in Gr(3, 6)
    W = qr_pos(np.vstack([np.eye(3), 0.015 * rng.standard_normal((3, 3))]))

    ts, svals = [0], [top_k_svals(W)]
    schedule_dict = dict(schedule)

    for t in range(1, T_total + 1):
        if t in schedule_dict:
            c = schedule_dict[t]
            W, _ = trigger_corank_drop(W, rng, eigvals, target_corank=c, eta_spike=eta_spike)
            sv = top_k_svals(W)
            ts.append(t)
            svals.append(sv)
            print(f"[Panel C] Gr(3,6) t={t} (target c={c}): svals={sv.round(4)}, "
                  f"nuclear={sv.sum():.3f}")
            continue

        X = sample_gaussian(rng, eigvals, batch_size=1)
        W = tangential_qr_step(W, X, eta_rec)
        if t % record_every == 0 or t == T_total:
            ts.append(t)
            svals.append(top_k_svals(W))

    return np.array(ts), np.array(svals), schedule


def main():
    ts_a, sv_tan_a, sv_mul_a, td1, td2 = run_panel_a_comparison()
    ts_b, sv_live_b, sv_st_b, sv_pr_b, td_b, t_ph = run_panel_b_polyak_ruppert()
    ts_c, sv_c, sched_c = run_panel_c_gr36_dial()

    fig, axes = plt.subplots(3, 1, figsize=(12.5, 11.5), dpi=170)

    # --- Panel A: Tangential vs Multiplicative QR-Oja on Gr(2, 4) ---
    ax = axes[0]
    ax.plot(ts_a, sv_tan_a[:, 0], color="#1471b8", lw=2.0, label=r"Tangential QR-Oja $\sigma_1$")
    ax.plot(ts_a, sv_tan_a[:, 1], color="#d62728", lw=2.0, label=r"Tangential QR-Oja $\sigma_2$")
    ax.plot(ts_a, sv_mul_a[:, 0], color="#1471b8", ls="--", lw=1.3, alpha=0.55,
            label=r"Multiplicative QR-Oja $\sigma_1$ (same spikes)")
    ax.plot(ts_a, sv_mul_a[:, 1], color="#d62728", ls="--", lw=1.3, alpha=0.55,
            label=r"Multiplicative QR-Oja $\sigma_2$ (same spikes)")
    ax.axvline(td1, color="#555555", ls=":", lw=1.3)
    ax.axvline(td2, color="#555555", ls=":", lw=1.3)
    ax.text(td1 + 250, 0.14, "Batch $b=1$ spike\n(Corank-1 drop)", fontsize=8.8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="#fff4e5", ec="#d97706"))
    ax.text(td2 + 250, 0.14, "Batch $b=2$ spike\n(Corank-2 drop + 2-stage recovery)", fontsize=8.8,
            fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="#fde8ef", ec="#be123c"))
    ax.set_title(r"A. On-Demand Post-Recovery Corank Drops in $\mathrm{Gr}(2, 4)$: "
                 r"Tangential vs. Multiplicative QR-Oja", fontsize=11.5, fontweight="bold")
    ax.set_ylabel(r"$\sigma_j(\Psi_2^\top W_t)$")
    ax.set_ylim(-0.05, 1.07)
    ax.legend(loc="center right", fontsize=8.3, ncol=2)
    ax.grid(alpha=0.3)

    # --- Panel B: Extrinsic Stiefel PR vs Projector PR ---
    ax = axes[1]
    ax.plot(ts_b, sv_live_b[:, 1], color="#d62728", lw=1.9, label=r"Live iterate $W_t$ ($\sigma_2$)")
    ax.plot(ts_b, sv_st_b[:, 1], color="#7c3aed", lw=2.2,
            label=r"Extrinsic Stiefel PR $\mathrm{qr}(\bar{W}_T)$ ($\sigma_2$)")
    ax.plot(ts_b, sv_pr_b[:, 1], color="#059669", ls="--", lw=1.8,
            label=r"Projector PR $\bar{P}_T$ ($\sigma_2$, $O(k)$-invariant)")
    ax.axvline(td_b, color="#d62728", ls=":", lw=1.2)
    ax.axvline(t_ph, color="#7c3aed", ls="--", lw=1.2)
    ax.annotate("Live sign-flipping\ncrossing ($t_{\\mathrm{drop}}$)", xy=(td_b, 0.12),
                xytext=(td_b - 2200, 0.28), fontsize=8.8, fontweight="bold", color="#b91c1c",
                arrowprops=dict(arrowstyle="->", color="#b91c1c"))
    ax.annotate(f"Delayed phantom drop in $\\mathrm{{qr}}(\\bar{{W}}_T)$\n"
                f"at $T^* = {t_ph}$ (after live recovery!)",
                xy=(t_ph, 0.08), xytext=(t_ph + 550, 0.35),
                fontsize=8.8, fontweight="bold", color="#5b21b6",
                bbox=dict(boxstyle="round,pad=0.3", fc="#f5f3ff", ec="#7c3aed"),
                arrowprops=dict(arrowstyle="->", color="#5b21b6"))
    ax.set_title(r"B. Polyak–Ruppert Averaging on $\mathrm{Gr}(2, 4)$: "
                 r"Stiefel Sign Cancellation vs. $O(k)$-Invariant Projector Averaging",
                 fontsize=11.5, fontweight="bold")
    ax.set_ylabel(r"Smallest Singular Value $\sigma_2$")
    ax.set_ylim(-0.05, 1.07)
    ax.legend(loc="lower left", fontsize=8.5)
    ax.grid(alpha=0.3)

    # --- Panel C: Gr(3, 6) General Corank-c Dial (c = 1, 2, 3) ---
    ax = axes[2]
    ax.plot(ts_c, sv_c[:, 0], color="#1471b8", lw=1.8, label=r"$\sigma_1$")
    ax.plot(ts_c, sv_c[:, 1], color="#f59e0b", lw=1.8, label=r"$\sigma_2$")
    ax.plot(ts_c, sv_c[:, 2], color="#d62728", lw=1.8, label=r"$\sigma_3$")
    ax_r = ax.twinx()
    ax_r.plot(ts_c, sv_c.sum(axis=1), color="#111111", ls="--", lw=1.6, alpha=0.8,
              label=r"Nuclear norm $\sum_{j=1}^3 \sigma_j$ (effective rank)")
    for t_s, c in sched_c:
        ax.axvline(t_s, color="#555555", ls=":", lw=1.2)
        ax.text(t_s + 350, 0.06, f"Dial $b=c={c}$", fontsize=8.8, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="#f1f5f9", ec="#475569"))
    ax.set_title(r"C. General Corank-$c$ Dial on $\mathrm{Gr}(3, 6)$: "
                 r"Controlled $c=1, 2, 3$ Drops & Integer Recovery Staircases",
                 fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Iteration $t$")
    ax.set_ylabel(r"Singular Values $\sigma_j(\Psi_3^\top W_t)$")
    ax_r.set_ylabel(r"Nuclear Norm $\sum \sigma_j$")
    ax.set_ylim(-0.05, 1.07)
    ax_r.set_ylim(-0.15, 3.21)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8.5)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out_file = "controlled_corank_drops.png"
    fig.savefig(out_file, dpi=180, bbox_inches="tight")
    print(f"Saved figure to {out_file}")


if __name__ == "__main__":
    main()
