"""
Adds Oja's method with the Allen-Zhu--Li step schedule (Theorem 1, gap-dependent)
to the experiment in ojas.py, using the same seed, the same random orthonormal start W0,
and the same sample stream x_1, x_2, ...  Produces allen.png.

Allen-Zhu--Li schedule (all Theta-tilde constants and polylog factors set to 1):
    T0 = k * Lambda / (gap^2 p^2),  T1 = Lambda / gap^2,   Lambda = l_1 + ... + l_k
    eta_t = 1 / (gap * T0)          for 1 <= t <= T0
            1 / (gap * T1)          for T0 < t <= T0 + T1
            1 / (gap * (t - T0))    for t > T0 + T1
The schedule is invariant under rescaling Sigma (eta * lambda is dimensionless), so their
normalization ||x|| <= 1 is not needed to compare step sizes.
"""

import pathlib
import types
import torch

# ojas.py begins with a stray space before its docstring, so load it with that stripped.
_src = (pathlib.Path(__file__).with_name("ojas.py")).read_text().lstrip()
ojas = types.ModuleType("ojas")
exec(compile(_src, "ojas.py", "exec"), ojas.__dict__)
sin_theta_sq, top_k_eigvecs = ojas.sin_theta_sq, ojas.top_k_eigvecs
anderson_constant, plain_oja_constant, oja_step = (
    ojas.anderson_constant, ojas.plain_oja_constant, ojas.oja_step)


def allen_zhu_eta(t, gap, T0, T1):
    if t <= T0:
        return 1.0 / (gap * T0)
    if t <= T0 + T1:
        return 1.0 / (gap * T1)
    return 1.0 / (gap * (t - T0))


def run(lam, k=2, log2_T=16, R=500, a=1.0, t0=None,
        c=1.0, alpha=0.6, burn_log2=4, p=0.5, seed=0,
        device="cpu", dtype=torch.float64):
    """Same as ojas.run (identical RNG calls in identical order), plus an Allen-Zhu run."""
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
    W_plain = W0.clone()
    W_avg = W0.clone()
    W_az = W0.clone()

    S = torch.zeros(R, n, n, dtype=dtype, device=device)
    P_cum = torch.zeros(R, n, n, dtype=dtype, device=device)
    snapshots = {0: P_cum.clone()}

    checkpoints = {2 ** j for j in range(1, log2_T + 1)}
    out = {"t": [], "plain": [], "averaged": [], "offline": [], "allen_zhu": []}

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
            out["t"].append(t)
            out["plain"].append(t * sin_theta_sq(W_plain, k).mean().item())
            out["averaged"].append(t * sin_theta_sq(V_avg, k).mean().item())
            out["offline"].append(t * sin_theta_sq(V_off, k).mean().item())
            out["allen_zhu"].append(t * sin_theta_sq(W_az, k).mean().item())
            snapshots[t] = P_cum.clone()

    out["anderson"] = anderson_constant(lam, k)
    out["plain_predicted"] = plain_oja_constant(lam, k, a)
    # For t > T0 + T1 the Allen-Zhu step is (1/gap)/(t - T0), i.e. a = 1/gap asymptotically.
    out["az_predicted"] = plain_oja_constant(lam, k, 1.0 / gap)
    out["T0"], out["T1"], out["gap"] = T0, T1, gap
    return out


def plot(out, lam, k, path="allen.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(out["t"], out["offline"], "o-", label="offline (sample covariance)")
    ax.plot(out["t"], out["plain"], "s-", label="Oja, $\\eta_t=a/(t+t_0)$")
    ax.plot(out["t"], out["averaged"], "^-", label="Oja + Polyak–Ruppert averaging")
    ax.plot(out["t"], out["allen_zhu"], "D-", color="C3",
            label=f"Oja, Allen-Zhu–Li schedule ($T_0\\approx{out['T0']:.0f}$, $T_1\\approx{out['T1']:.0f}$)")
    ax.axhline(out["anderson"], color="k", ls="--", label=f"Anderson's limit = {out['anderson']:.2f}")
    ax.axhline(out["plain_predicted"], color="C1", ls=":",
               label=f"predicted plain-Oja limit = {out['plain_predicted']:.2f}")
    ax.axhline(out["az_predicted"], color="C3", ls=":",
               label=f"predicted Allen-Zhu limit = {out['az_predicted']:.2f}")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("number of samples $t$")
    ax.set_ylabel("$t\\cdot\\mathbb{E}\\,\\|\\sin\\Theta\\|_F^2$")
    ax.set_title(f"n={len(lam)}, k={k}, spectrum {lam[:k+1]}...")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return path


if __name__ == "__main__":
    lam = [4.0, 2.5, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]
    k = 2
    out = run(lam, k=k, log2_T=18, R=500, a=1.0, c=1.0, alpha=0.6, seed=0)

    print(f"gap={out['gap']}, T0={out['T0']:.2f}, T1={out['T1']:.2f}")
    print(f"Anderson: {out['anderson']:.3f}  plain-Oja pred: {out['plain_predicted']:.3f}  "
          f"Allen-Zhu pred: {out['az_predicted']:.3f}")
    print(f"{'t':>7} {'offline':>9} {'Oja':>9} {'Oja+avg':>9} {'AZ':>9}")
    for row in zip(out["t"], out["offline"], out["plain"], out["averaged"], out["allen_zhu"]):
        print(f"{row[0]:>7} " + " ".join(f"{v:>9.3f}" for v in row[1:]))
    print("saved", plot(out, lam, k))
