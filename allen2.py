"""
Same experiment as allen.py (same seed, W0 and samples), but runs in which the
Allen-Zhu--Li schedule gets stuck are removed from every curve, so all methods are averaged over the same runs.
A run is "stuck" if its Allen-Zhu--Li error exceeds 1/2 at t = 2^stuck_log2 (default 2^16).
Produces allen2.png, and allen_combined.png: mean over all runs (left) next to the
median over all runs (right), with no runs removed.
"""

import torch

import allen
from allen import (sin_theta_sq, top_k_eigvecs, anderson_constant,
                   plain_oja_constant, oja_step, allen_zhu_eta)


def run(lam, k=2, log2_T=16, R=500, a=1.0, t0=None,
        c=1.0, alpha=0.6, burn_log2=4, p=0.5, seed=0, stuck_tol=0.5, stuck_log2=16,
        device="cpu", dtype=torch.float64):
    g = torch.Generator(device=device).manual_seed(seed)
    lam_t = torch.tensor(lam, dtype=dtype, device=device)
    n = len(lam)
    sqrt_lam = lam_t.sqrt()
    if t0 is None:
        t0 = 5.0 * a * lam[0]

    gap = lam[k - 1] - lam[k]
    Lam = sum(lam[:k])
    T0 = k * Lam / (gap ** 2 * p ** 2)
    T1 = Lam / gap ** 2

    G = torch.randn(R, n, k, generator=g, dtype=dtype, device=device)
    W0, _ = torch.linalg.qr(G)
    W_plain, W_avg, W_az = W0.clone(), W0.clone(), W0.clone()

    S = torch.zeros(R, n, n, dtype=dtype, device=device)
    P_cum = torch.zeros(R, n, n, dtype=dtype, device=device)
    snapshots = {0: P_cum.clone()}

    checkpoints = {2 ** j for j in range(1, log2_T + 1)}
    ts, per_run = [], {"plain": [], "averaged": [], "offline": [], "allen_zhu": []}

    for t in range(1, 2 ** log2_T + 1):
        x = torch.randn(R, n, generator=g, dtype=dtype, device=device) * sqrt_lam

        W_plain = oja_step(W_plain, x, a / (t + t0))
        W_avg = oja_step(W_avg, x, c / (t + t0) ** alpha)
        W_az = oja_step(W_az, x, allen_zhu_eta(t, gap, T0, T1))

        S += x[:, :, None] * x[:, None, :]
        P_cum += W_avg @ W_avg.transpose(1, 2)

        if t in checkpoints:
            V_off = top_k_eigvecs(S / t, k)
            start = t >> burn_log2
            if start < 2:
                start = 0
            P_bar = (P_cum - snapshots[start]) / (t - start)
            V_avg = top_k_eigvecs(P_bar, k)
            ts.append(t)
            per_run["plain"].append(sin_theta_sq(W_plain, k))
            per_run["averaged"].append(sin_theta_sq(V_avg, k))
            per_run["offline"].append(sin_theta_sq(V_off, k))
            per_run["allen_zhu"].append(sin_theta_sq(W_az, k))
            snapshots[t] = P_cum.clone()

    stuck = per_run["allen_zhu"][ts.index(2 ** stuck_log2)] > stuck_tol
    keep = ~stuck
    out = {"t": ts, "stuck": torch.nonzero(stuck).flatten().tolist(), "kept": int(keep.sum()),
           "stuck_log2": stuck_log2, "all": {}, "median": {}}
    for name, errs in per_run.items():
        out[name] = [t * e[keep].mean().item() for t, e in zip(ts, errs)]
        out["all"][name] = [t * e.mean().item() for t, e in zip(ts, errs)]
        out["median"][name] = [t * e.median().item() for t, e in zip(ts, errs)]

    out["anderson"] = anderson_constant(lam, k)
    out["plain_predicted"] = plain_oja_constant(lam, k, a)
    out["az_predicted"] = plain_oja_constant(lam, k, 1.0 / gap)
    out["T0"], out["T1"], out["gap"] = T0, T1, gap
    return out


def plot_combined(out, lam, k, path="allen_combined.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    styles = [("offline", "o-", "C0", "offline (sample covariance)"),
              ("plain", "s-", "C1", "Oja, $\\eta_t=a/(t+t_0)$"),
              ("averaged", "^-", "C2", "Oja + Polyak–Ruppert averaging"),
              ("allen_zhu", "D-", "C3",
               f"Oja, Allen-Zhu–Li schedule ($T_0\\approx{out['T0']:.0f}$, $T_1\\approx{out['T1']:.0f}$)")]
    n_runs = out["kept"] + len(out["stuck"])
    for ax, key, title in [(axes[0], "all", f"mean over all {n_runs} runs"),
                           (axes[1], "median", f"median over all {n_runs} runs")]:
        for name, fmt, col, lab in styles:
            ax.plot(out["t"], out[key][name], fmt, color=col, label=lab)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("number of samples $t$")
        ax.set_title(title)
    # The predicted limits are for the mean, so draw them on the left panel only.
    axes[0].axhline(out["anderson"], color="k", ls="--", label=f"Anderson's limit = {out['anderson']:.2f}")
    axes[0].axhline(out["plain_predicted"], color="C1", ls=":",
                    label=f"predicted plain-Oja limit = {out['plain_predicted']:.2f}")
    axes[0].axhline(out["az_predicted"], color="C3", ls=":",
                    label=f"predicted Allen-Zhu limit = {out['az_predicted']:.2f}")
    axes[0].set_ylabel("$t\\cdot\\|\\sin\\Theta\\|_F^2$")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"n={len(lam)}, k={k}, spectrum {lam[:k+1]}...")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return path


if __name__ == "__main__":
    lam = [4.0, 2.5, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]
    k = 2
    out = run(lam, k=k, log2_T=18, R=500, a=1.0, c=1.0, alpha=0.6, seed=0)

    print(f"removed runs stuck at t=2^{out['stuck_log2']}: {out['stuck']}; averaging over {out['kept']} runs")
    print(f"Anderson: {out['anderson']:.3f}  plain-Oja pred: {out['plain_predicted']:.3f}  "
          f"Allen-Zhu pred: {out['az_predicted']:.3f}")
    print(f"{'t':>7} {'offline':>9} {'Oja':>9} {'Oja+avg':>9} {'AZ':>9}")
    for row in zip(out["t"], out["offline"], out["plain"], out["averaged"], out["allen_zhu"]):
        print(f"{row[0]:>7} " + " ".join(f"{v:>9.3f}" for v in row[1:]))

    path = allen.plot(out, lam, k, path="allen2.png")
    print("saved", path)
    print(f"{'t':>7} {'med off':>9} {'med Oja':>9} {'med avg':>9} {'med AZ':>9}   {'all AZ':>9}")
    for i, t in enumerate(out["t"]):
        m = out["median"]
        print(f"{t:>7} " + " ".join(f"{m[n][i]:>9.3f}" for n in ("offline", "plain", "averaged", "allen_zhu"))
              + f"   {out['all']['allen_zhu'][i]:>9.3f}")
    print("saved", plot_combined(out, lam, k))
