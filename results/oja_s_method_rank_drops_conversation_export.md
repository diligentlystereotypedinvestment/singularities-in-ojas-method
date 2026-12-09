# Oja's Method on the Grassmannian: Rank Drops & Corank Control

---

**User:** i want to visual the rank drops

**Assistant:** *[Generated figure: `VISUALIZING RANK DROPS IN OJA'S METHOD ON THE GRASSMANNIAN Gr(2, 4)`]*

---

**User:** what is Psi_2^T?

**Assistant:**

$\Psi_2^\top \in \mathbb{R}^{2 \times d}$ is the transpose of $\Psi_2 = [v_1,\, v_2] \in \mathbb{R}^{d \times 2}$, the matrix whose columns are the top two orthonormal eigenvectors of the data second-moment matrix $A = \mathbb{E}[x x^\top]$. Equivalently, its rows are those two eigenvectors:
$$\Psi_2^\top = \begin{pmatrix} v_1^\top \\ v_2^\top \end{pmatrix}.$$

More generally, $\Psi_k \in \mathbb{R}^{d \times k}$ denotes an orthonormal basis for the target top-$k$ eigenspace $E_{\mathrm{top}} = \operatorname{span}\{v_1, \dots, v_k\}$, so $\Psi_k \Psi_k^\top$ is the orthogonal projector onto $E_{\mathrm{top}}$ while $\Psi_k^\top : \mathbb{R}^d \to \mathbb{R}^k$ maps vectors directly into their coordinates inside $E_{\mathrm{top}}$.

### In the Eigenbasis of $A$
When we work in coordinates where $A = \mathrm{diag}(\lambda_1, \lambda_2, \lambda_3, \lambda_4)$ is diagonal (as in the $\mathrm{Gr}(2, 4)$ example), $v_1 = e_1$ and $v_2 = e_2$, so
$$\Psi_2^\top = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \end{pmatrix}.$$
Multiplying $W_t \in \mathbb{R}^{4 \times 2}$ on the left by $\Psi_2^\top$ simply extracts the **top two rows** of $W_t$.

### Why $\Psi_2^\top W_t$ Measures Alignment and Rank Drops
For an orthonormal iterate $W_t = [w_{t,1},\, w_{t,2}] \in \mathrm{St}(2, d)$, the $2 \times 2$ overlap matrix
$$\Psi_2^\top W_t = \begin{pmatrix} v_1^\top w_{t,1} & v_1^\top w_{t,2} \\ v_2^\top w_{t,1} & v_2^\top w_{t,2} \end{pmatrix}$$
captures the entire relative geometry between the learned subspace $\mathcal{V}_t = \operatorname{col}(W_t)$ and $E_{\mathrm{top}}$ (illustrated in Panel C of the figure, with rows indexed by $e_1, e_2$ and columns by $\mathrm{col}\,1, \mathrm{col}\,2$):

* **Singular values:** The singular values $\sigma_1(\Psi_2^\top W_t) \ge \sigma_2(\Psi_2^\top W_t) \in [0, 1]$ are $\cos\theta_1$ and $\cos\theta_2$, the cosines of the **principal angles** between $\mathcal{V}_t$ and $E_{\mathrm{top}}$. They are invariant under any orthogonal change of basis $W_t \mapsto W_t Q$ ($Q \in O(2)$), so they depend only on the subspace $\mathcal{V}_t \in \mathrm{Gr}(2, d)$.
* **Determinant:** $|\det(\Psi_2^\top W_t)| = \sigma_1 \sigma_2 = \cos\theta_1 \cos\theta_2$ is both the area-contraction factor of orthogonally projecting $\mathcal{V}_t$ onto $E_{\mathrm{top}}$ and the magnitude of the top Plücker coordinate $|\omega_{\{1,2\}}(t)|$.
* **Rank and Schubert strata:** The corank $c = 2 - \operatorname{rank}(\Psi_2^\top W_t) = \dim(\mathcal{V}_t \cap E_{\mathrm{top}}^\perp)$ directly identifies which Schubert stratum $\mathcal{V}_t$ occupies:
  * **Rank $2$** ($\sigma_2 \gt 0$, $\det \neq 0$): generic position outside $\mathcal{D}_2$.
  * **Rank $1$** ($\sigma_1 \gt 0, \sigma_2 = 0$): $\mathcal{V}_t$ has one direction orthogonal to $E_{\mathrm{top}}$, placing it on the corank-$1$ Schubert divisor $\mathcal{D}_2^{(1)}$.
  * **Rank $0$** ($\Psi_2^\top W_t = 0$, $\sigma_1 = \sigma_2 = 0$): $\mathcal{V}_t \perp E_{\mathrm{top}}$, placing it in the corank-$2$ singular stratum $\mathcal{D}_2^{(2)}$.

---

**User:** what are the stair cases in the recovery phase?

**Assistant:**

The **staircases in the recovery phase** are meant to depict the **rank-by-rank saddle-to-saddle cascade** (the Tropical Plücker Newton-polygon law from Theorem 5) as a trajectory climbs out of a corank-$c$ Schubert singularity back to full rank. However, it is important to flag a **visual distortion in the generated diagram**: the image generator interpreted "staircase" too literally and drew a schematic 6-step ladder rather than the exact mathematical staircase for $\mathrm{Gr}(2, 4)$.

---

## 1. What the Real Mathematical Staircase Looks Like

When a trajectory escapes an $\varepsilon$-neighborhood of a corank-$c$ saddle in $\mathrm{Gr}(k, d)$ under small-$\eta$ recovery, its singular values $\sigma_j(\Psi_k^\top W_t) = \cos\theta_j$ do **not** rise together in small fractional increments. Instead, they jump from $\approx 0$ to $\approx 1$ **one at a time**, producing a staircase of **exact integer plateaus** in effective rank and nuclear norm $\sum_{j=1}^k \sigma_j$, with at most $c$ jumps.

For $\mathrm{Gr}(2, 4)$ recovering from a generic $\varepsilon$-perturbation of the corank-$2$ saddle $\{3, 4\} \in \mathcal{D}_2^{(2)}$ ($\lambda_1 \gt \lambda_2 \gt \lambda_3 \gt \lambda_4$), the true staircase has **exactly two jumps** separated by a flat rank-$1$ plateau:

| Stage & Time Window | Active Saddle | $\sigma_1$ | $\sigma_2$ | Nuclear Norm $\sigma_1 + \sigma_2$ | Determinant $|\det(\Psi_2^\top W_t)| = \sigma_1\sigma_2$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1. Trapped at corank $2$** ($t \lt t_1$) | $\{3, 4\} \in \mathcal{D}_2^{(2)}$ | $\approx 0$ | $\approx 0$ | $\approx 0$ | $\approx 0$ |
| **Jump 1** at $t_1 \approx \frac{\ln(1/\varepsilon)}{\lambda_1 - \lambda_4}$ | Swap $1 \leftrightarrow 4$ | $0 \to 1$ | stays $\approx 0$ | **$0 \to 1$** | stays $\approx 0$ |
| **2. Rank-$1$ plateau** ($t_1 \lt t \lt t_2$) | $\{1, 3\} \in \mathcal{D}_2^{(1)}$ | $\approx 1$ | $\approx 0$ | $\approx 1$ | $\approx 0$ |
| **Jump 2** at $t_2 \approx \frac{\ln(1/\varepsilon)}{\lambda_2 - \lambda_3}$ | Swap $2 \leftrightarrow 3$ | stays $\approx 1$ | $0 \to 1$ | **$1 \to 2$** | **$0 \to 1$** |
| **3. Recovered** ($t \gt t_2$) | $\{1, 2\} = E_{\mathrm{top}}$ | $\approx 1$ | $\approx 1$ | $\approx 2$ | $\approx 1$ |

**Why the plateau happens:**
At the corank-$2$ saddle $\{3, 4\}$, the Plücker coordinate of the $1$-swap saddle $\{1, 3\}$ starts at order $O(\varepsilon)$, while the target coordinate $\omega_{\{1, 2\}}$ starts suppressed by $O(\varepsilon^2)$. Because $\lambda_1 - \lambda_4 \gt \lambda_2 - \lambda_3$, $\omega_{\{1, 3\}}$ overtakes $\omega_{\{3, 4\}}$ first at $t_1$, snapping $\sigma_1$ from $0$ to $1$ over an $O(1)$ window. Once on the plateau $t_1 \lt t \lt t_2$, we have $\sigma_1 \approx 1$ and
$$\sigma_2(t) \approx \frac{|\omega_{\{1, 2\}}(t)|}{|\omega_{\{1, 3\}}(t)|} \asymp \varepsilon\, e^{(\lambda_2 - \lambda_3)t} \ll 1,$$
so $\mathcal{V}_t$ lingers near the rank-$1$ Schubert divisor $\mathcal{D}_2^{(1)}$ until $t$ reaches $t_2 = \frac{\ln(1/\varepsilon)}{\lambda_2 - \lambda_3}$, when $\sigma_2$ finally snaps to $1$.

In general $\mathrm{Gr}(k, d)$, recovering from corank $c$ produces a **$c$-step staircase** where the nuclear norm climbs in unit steps $k - c \to k - c + 1 \to \dots \to k$ at times $t_r = \frac{\ln(1/\varepsilon)}{\lambda_{i_r} - \lambda_{j_{c+1-r}}}$, while the determinant $|\det(\Psi_k^\top W_t)| = \prod_{j=1}^k \sigma_j$ remains pinned near $0$ across all $c - 1$ intermediate plateaus and only lifts off $0$ at the final $c$-th jump.

---

## 2. What Is Inaccurate in the Generated Graphic

The cartoon staircase in Panels A and B of the earlier illustration deviates from true $\mathrm{Gr}(2, 4)$ dynamics in four concrete ways:
* **Too many steps:** It draws roughly 6–7 uniform steps during recovery instead of at most $c = 2$ steps for $\mathrm{Gr}(2, 4)$.
* **Fractional plateaus:** The curves flatten at arbitrary intermediate values ($\sigma \approx 0.2, 0.3, 0.4, 0.6, \dots$) and finish at $\sigma_2 = 0.85$, whereas real saddle plateaus sit at $\sigma_j \in \{0, 1\}$ and converge to $\sigma_1 = \sigma_2 = 1$ (up to an $O(\sqrt{\eta})$ stochastic noise floor).
* **Lockstep rise of $\sigma_1$ and $\sigma_2$:** Panel A shows $\sigma_1$ and $\sigma_2$ climbing almost together, whereas in actual recovery $\sigma_1$ saturates near $1$ first while $\sigma_2$ stays near $0$ until the second transition fires.
* **Premature determinant growth:** Because $\sigma_1$ and $\sigma_2$ rise together in Panel A, Panel B shows $|\det(\Psi_2^\top W_t)|$ stepping upward simultaneously with the nuclear norm from the start of recovery, instead of staying flat near $0$ until the final rank $1 \to 2$ jump.

Running Experiment 2 in the Python script (`oja_schubert_sim.py`) from earlier will plot the exact data-driven curves—in particular, Panel 2 shows $\sigma_1$ snapping up to $1$ well before $\sigma_2$, and Panel 4 shows the Plücker handoff $|\omega_{\{3,4\}}| \to |\omega_{\{1,3\}}| \to |\omega_{\{1,2\}}|$ at the predicted times $t_1, t_2$.

---

**User:** redraw the figure with just diagram A and the corrections

**Assistant:**

Here is the redrawn standalone Diagram A for $\mathrm{Gr}(2, 4)$ with the corrected two-stage recovery dynamics—showing $\sigma_1$ snapping cleanly from $0$ to $1$ first, followed by a flat rank-$1$ plateau at $\{1, 3\} \in \mathcal{D}_2^{(1)}$ before $\sigma_2$ rises to $1$. *[Generated figure: `Evolution of Singular Values sigma_j(Psi_2^T W_t) in Gr(2, 4): Rank Drops and Two-Stage Recovery`]*

---

**User:** why does it snap directly to the singular values of 1? write me code to do a simulation and generate this graph

**Assistant:**

Two separate mechanisms produce the "snap directly to $1$" behavior in the recovery phase of Diagram A: **binary saddle geometry** forces every plateau to sit at $0$ or $1$, and **exponential-vs.-logarithmic timescale separation** compresses each transition into a narrow S-curve.

---

## 1. Why the Target Values Are Strictly $0$ and $1$

The singular values $\sigma_j(\Psi_2^\top W_t) = \cos\theta_j$ measure the cosines of the principal angles between the iterate $\mathcal{V}_t = \operatorname{col}(W_t)$ and $E_{\mathrm{top}} = \operatorname{span}\{e_1, e_2\}$. When the eigenvalues $\lambda_1 \gt \lambda_2 \gt \lambda_3 \gt \lambda_4 \gt 0$ are distinct, every equilibrium (minimum, saddle, or maximum) of the Rayleigh loss is a coordinate $2$-plane $\mathcal{V}_I = \operatorname{span}\{e_i : i \in I\}$.

Because coordinate axes are mutually orthonormal, each basis vector of $\mathcal{V}_I$ lies either strictly inside $E_{\mathrm{top}}$ ($\theta = 0 \implies \cos\theta = 1$) or strictly orthogonal to it ($\theta = \pi/2 \implies \cos\theta = 0$). There are **no critical points with intermediate singular values** (such as $0.4$ or $0.8$):

* At the corank-$2$ saddle $\{3, 4\}$, both directions are orthogonal to $E_{\mathrm{top}}$ $\implies (\sigma_1, \sigma_2) = (0, 0)$.
* At the intermediate corank-$1$ saddle $\{1, 3\}$, $e_1 \in E_{\mathrm{top}}$ and $e_3 \perp E_{\mathrm{top}}$ $\implies (\sigma_1, \sigma_2) = (1, 0)$.
* At the global optimum $\{1, 2\}$, both directions lie in $E_{\mathrm{top}}$ $\implies (\sigma_1, \sigma_2) = (1, 1)$.

Any trajectory lingering near a saddle must therefore hold its singular values pinned near $0$ or $1$, never at a fractional level.

---

## 2. Why the Transition Is a Sharp "Snap"

Near the corank-$2$ saddle $\{3, 4\}$, suppose the Plücker coordinates have generic perturbation scale $\varepsilon \ll 1$: $|\omega_{\{3,4\}}| \approx 1$, $|\omega_{\{1,3\}}| \approx \varepsilon$, and $|\omega_{\{1,2\}}| \approx \varepsilon^2$. Under the deterministic mean flow with effective time $s = \sum \eta_m$, the dominant $1$-swap ratio $r_1(s) := |\omega_{\{1,3\}}(s) / \omega_{\{3,4\}}(s)| = \varepsilon e^{\Delta_1 s}$ ($\Delta_1 = \lambda_1 - \lambda_4$) drives $\sigma_1(s)$ along an exact algebraic sigmoid:
$$\sigma_1(s) = \frac{r_1(s)}{\sqrt{1 + r_1(s)^2}} = \frac{1}{\sqrt{1 + e^{-2\Delta_1 (s - s_1)}}}, \qquad s_1 = \frac{\ln(1/\varepsilon)}{\Delta_1}.$$

Comparing the **waiting time** to the **transition width** explains the snap:
* **Waiting time** to reach the midpoint $\sigma_1 = 1/\sqrt{2}$ grows with depth: $s_1 = \frac{\ln(1/\varepsilon)}{\Delta_1}$.
* **Transition width** to climb from $\sigma_1 = 0.10$ ($r_1 \approx 0.10$) to $\sigma_1 = 0.95$ ($r_1 \approx 3.04$) is completely independent of $\varepsilon$:
  $$\Delta s_{\mathrm{snap}, 1} = \frac{\ln(3.04 / 0.10)}{\Delta_1} \approx \frac{3.41}{\Delta_1}.$$

As $\varepsilon \to 0$, the ratio $\Delta s_{\mathrm{snap}, 1} / s_1 \approx 3.41 / \ln(1/\varepsilon) \to 0$, so the smooth S-curve compresses into a near-vertical step straight from $0$ to $1$. While this happens, $\sigma_2(s_1) \approx \varepsilon e^{\Delta_2 s_1} = \varepsilon^{1 - \Delta_2/\Delta_1} \ll 1$ remains pinned near $0$ because $\Delta_2 = \lambda_2 - \lambda_3 \lt \Delta_1$; it executes its own sigmoid snap $\sigma_2(s) \approx \big(1 + e^{-2\Delta_2(s - s_2)}\big)^{-1/2}$ later at $s_2 = \frac{\ln(1/\varepsilon)}{\Delta_2}$.

**Stochastic finite-$\eta$ caveat:** Under genuine rank-$1$ stochastic QR-Oja $W_{t+1} = \mathrm{qr}(W_t + \eta_t x_t x_t^\top W_t)$ at constant small $\eta_{\mathrm{rec}}$, Ornstein–Uhlenbeck fluctuations around an unstable saddle set an effective noise floor $\varepsilon_{\mathrm{eff}} = O(\sqrt{\eta_{\mathrm{rec}}})$ and hold the final converged singular values at $1 - O(\eta_{\mathrm{rec}})$ rather than exact $1.0$. Decreasing $\eta_{\mathrm{rec}}$ lowers $\varepsilon_{\mathrm{eff}}$, making both snaps sharper and the rank-$1$ plateau flatter.

---

## 3. Simulation Code to Generate Diagram A

The script below runs exact rank-$1$ QR-Oja $W_{t+1} = \mathrm{qr}(W_t + \eta_t x_t x_t^\top W_t)$ with canonical positive-diagonal QR ($R_{ii} \gt 0$) on $\mathrm{Gr}(2, 4)$:
1. **Warmup (rare-event conditioning on $\mathcal{N}(0, A)$ draws):** Steers from $\sigma_1 = \sigma_2 = 1/\sqrt{2}$ into $\mathcal{D}_2^{(1)}$ ($\sigma_2 \lt 0.015$) and then into $N_\varepsilon(\mathcal{D}_2^{(2)})$ ($\sigma_1 \lt 10^{-3}$) using actual $\mathcal{N}(0, A)$ samples.
2. **Recovery (100% unconditioned i.i.d. $\mathcal{N}(0, A)$ QR-Oja):** Switches to small $\eta_{\mathrm{rec}} = 2.5 \times 10^{-5}$ with zero selection bias so both jumps and the rank-$1$ plateau emerge organically from stochastic dynamics (overlaid with the exact deterministic mean flow from the same hit point for comparison).
3. **Effective-time x-axis ($s_t = \sum_{m \lt t} \eta_m$):** Plots against the intrinsic ODE clock so both the ~25-step large-$\eta$ warmup and the ~400,000-step small-$\eta$ recovery appear clearly on the same figure (runs in ~1 second using unrolled $4 \times 2$ Gram–Schmidt).

Run with `python sim_rank_drops_gr24.py` (or `uv run --with numpy --with matplotlib python sim_rank_drops_gr24.py`).

```python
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
```

**Tuning knobs to experiment with once you run it:**
* **Sharper snaps / wider plateau:** Lower `eta_rec` from `2.5e-5` to `5e-6` (and increase `record_every` to `1000`). Lowering $\eta_{\mathrm{rec}}$ shrinks the stochastic escape floor $\varepsilon_{\mathrm{eff}} = O(\sqrt{\eta_{\mathrm{rec}}})$, delaying $s_1$ and $s_2$ logarithmically while keeping the transition widths $3.41/\Delta_r$ fixed—making the curves visually converge to the sharp step functions of Diagram A.
* **Stochastic speedup vs. deterministic flow:** Compare the solid curves against the dotted deterministic overlay—because Ornstein–Uhlenbeck noise around $\{3, 4\}$ has amplitude $O(\sqrt{\eta_{\mathrm{rec}}}) \approx 4 \times 10^{-3}$ (larger than the $10^{-3}$ hit threshold), the stochastic trajectory typically snaps upward *ahead* of the deterministic curve.

---

**User:** if n or k were bigger, would we see steps in the recovery phase?

**Assistant:**

It depends on **which curve** you are looking at: **individual singular values $\sigma_j(t)$ never develop multi-step fractional ladders**, no matter how large $k$ or the ambient dimension $n$ ($d = n$) becomes—each suppressed $\sigma_j$ still snaps directly from $0$ to $1$ in a single S-curve. However, the **collective recovery** (nuclear norm $\sum_{j=1}^k \sigma_j$, effective rank, and Rayleigh loss $L(\mathcal{V}_t)$) **does** develop a multi-step staircase, and making $n$ and $k$ larger controls both the **number of steps** and whether the staircase appears **generically** from a random initialization.

---

## 1. Why Individual $\sigma_j$ Never Staircase (For Any $k, n$)

For distinct eigenvalues $\lambda_1 \gt \lambda_2 \gt \dots \gt \lambda_n \gt 0$, every critical point of the Rayleigh loss on $\mathrm{Gr}(k, n)$ is a coordinate $k$-plane $\mathcal{V}_I = \operatorname{span}\{e_i : i \in I\}$. Because coordinate axes are mutually orthonormal, the overlap matrix $\Psi_k^\top W_I$ has only $0$s and $1$s as its singular values:
$$\sigma(\Psi_k^\top W_I) = (\underbrace{1, \dots, 1}_{k - c},\, \underbrace{0, \dots, 0}_{c}),$$
where $c = k - |I \cap \{1, \dots, k\}|$ is the corank. There are no intermediate saddles at fractional heights (like $0.3$ or $0.7$). Consequently, when escaping a corank-$c$ saddle, the curves $\sigma_1, \dots, \sigma_k$ split into:
* $\sigma_1, \dots, \sigma_{k-c}$ staying pinned at $\approx 1$, and
* $\sigma_{k-c+1}, \dots, \sigma_k$ snapping **one by one** from $0 \to 1$ at distinct times $t_1 \lt t_2 \lt \dots \lt t_c$.

The "staircase" lives in the **nuclear norm** $\sum_{j=1}^k \sigma_j$ (which climbs in exact integer steps $k - c \to k - c + 1 \to \dots \to k$) and in the **Rayleigh loss** $L(\mathcal{V}_t)$ (which drops in $c$ discrete plateaus of height $\frac{1}{2}(\lambda_{i_r} - \lambda_{j_{c+1-r}})$).

---

## 2. Effect of Increasing $k$ vs. Ambient Dimension $n$ on $\mathrm{Gr}(k, n)$

### Increasing $k$ (with $n - k \ge k$) increases the number of steps
The maximum possible corank on $\mathrm{Gr}(k, n)$ is
$$c_{\max} = \min(k,\, n - k).$$
To see more than $2$ recovery steps, **both $k$ and $n - k$ must grow**:
* For $\mathrm{Gr}(2, 4)$ ($k = 2, n = 4$), $c_{\max} = 2$, so at most $2$ rank jumps can occur.
* For $\mathrm{Gr}(5, 10)$ ($k = 5, n = 10$), $c_{\max} = 5$, so recovering from a corank-$5$ saddle produces **5 staggered $0 \to 1$ snaps** across $\sigma_1, \dots, \sigma_5$ and a **5-step staircase** in effective rank and loss.
* For $\mathrm{Gr}(2, 100)$ ($k = 2, n = 100$), $c_{\max}$ is still $2$: increasing $n$ alone does not add extra rank-recovery steps. (The only exception is a *non-generic* initialization with exact zero leading-order overlap on $E_{\mathrm{top}}$, which can step between saddles inside $E_{\mathrm{top}}^\perp$—creating extra steps in loss while $\sigma_1 = \sigma_2 = 0$.)

### Increasing ambient dimension $n \gg k$ makes the staircase *generic* (no rare event needed)
In low dimension ($n = 4$), a random initialization starts far from $\mathcal{D}_2$ ($\sigma_j \sim 0.7$), so you need a rare large-noise excursion to reach $\mathcal{D}_2^{(2)}$ and observe a staircase. In high ambient dimension ($n \gg k$), **concentration of measure flips this completely**:

For a Haar-random $k$-plane $W_0 = \binom{U}{V} \in \mathrm{St}(k, n)$, the top $k \times k$ block $U = \Psi_k^\top W_0$ has entries of scale $O(n^{-1/2})$, so **every singular value starts near $0$**:
$$\sigma_j(\Psi_k^\top W_0) = O\!\left(\sqrt{\frac{k}{n}}\right) \xrightarrow{n \to \infty} 0.$$
A generic random initialization is therefore automatically planted inside an $O(n^{-1/2})$-neighborhood of the deepest Schubert stratum $\mathcal{D}_k^{(k)}$.

Under a spiked covariance model $A = \mathrm{diag}(\lambda_1, \dots, \lambda_k, \lambda_0, \dots, \lambda_0)$ with distinct spikes $\lambda_1 \gt \dots \gt \lambda_k \gt \lambda_0$, writing $B(t) = e^{(A_1 - \lambda_0 I) t} U V^+$ gives singular values $s_i(B(t)) = \Theta\big(n^{-1/2} e^{(\lambda_i - \lambda_0) t}\big)$ and $\sigma_i(t) = \frac{s_i}{\sqrt{1 + s_i^2}}$. As a result:
* Each $\sigma_i(t)$ executes a single $0 \to 1$ snap at
  $$t_i = \frac{\ln n}{2(\lambda_i - \lambda_0)} + O(1), \qquad i = 1, \dots, k.$$
* The spacing between consecutive jumps grows as $\Theta(\ln n)$, while each jump's transition width stays $O\big(1/(\lambda_i - \lambda_0)\big)$—so the relative sharpness improves as $O(1/\ln n)$.

Thus, when $n$ is large and $k \ge 3$, **even ordinary random-initialization Oja** produces a crisp $k$-step staircase in nuclear norm and loss, recovering the top-$k$ eigenvectors strictly one at a time.

---

## 3. If $n$ Means Mini-Batch Size (or Sample Size)

If by $n$ you meant the **batch size** in mini-batch QR-Oja, $W_{t+1} = \mathrm{qr}\!\big(W_t + \frac{\eta}{n}\sum_{m=1}^n x_{t,m} x_{t,m}^\top W_t\big)$, increasing $n$ does **not** add new steps, but it **sharpens existing steps** by reducing the stochastic escape floor $\varepsilon_{\mathrm{eff}} \propto \sqrt{\eta / n}$ around intermediate saddles—stretching each rank-$r$ plateau logarithmically by $\sim \frac{\ln n}{2\Delta_r}$ while keeping the jump widths fixed.

---

## Scaling Summary

| Scaling Change | Effect on Individual $\sigma_j(t)$ | Effect on Nuclear Norm $\sum \sigma_j$ & Loss |
| :--- | :--- | :--- |
| **Larger $k$** (with $n - k \ge k$) | Still one $0 \to 1$ snap per curve; up to $k$ staggered curves | Up to $k$ discrete integer steps ($0 \to 1 \to \dots \to k$) |
| **Larger ambient dim $n \gg k$** | Starts at $\sigma_j \sim \sqrt{k/n} \to 0$; relative snap width shrinks as $1/\ln n$ | $k$-step staircase emerges **generically** from random init at $t_i \approx \frac{\ln n}{2(\lambda_i - \lambda_0)}$ |
| **Larger batch size $n$** | Sharper snaps (lower noise floor $\varepsilon_{\mathrm{eff}} \propto \sqrt{\eta/n}$) | Same number of steps ($c$), longer & flatter intermediate plateaus |

---

**User:** can one modify the steps with polya ruppert averaging to make it more like to enter a schubert divisor? E.g. can one accelerate the initial drops with different gradient steps or make it drop again after recovery?

**Assistant:**

**Standard Grassmannian Polyak–Ruppert averaging makes entering a Schubert divisor *less* likely**, because averaging reduces variance by $O(1/T)$—with one striking exception: **extrinsic matrix averaging on the Stiefel cover $\mathrm{St}(k, d)$** can create a *delayed, post-recovery* rank drop into $\mathcal{D}_k^{(1)}$ via antipodal sign cancellation. By contrast, to actively **accelerate initial drops** or **trigger genuine post-recovery re-drops** of the iterate $W_t$ itself, the right levers are **changing the gradient step from multiplicative to tangential/geodesic**, adding **underdamped Heavy-Ball momentum**, or **preconditioning away the spectral gap**.

---

## 1. Polyak–Ruppert Averaging: The Cover-vs.-Quotient Twist

Because $\mathrm{Gr}(k, d) = \mathrm{St}(k, d)/O(k)$ is non-convex, Polyak–Ruppert averaging depends sharply on *where* you average:

* **Projector averaging ($\bar{P}_T = \frac{1}{T}\sum_{t=0}^{T-1} W_t W_t^\top$, then top-$k$ eigenspace) and intrinsic Fréchet averaging on $\mathrm{Gr}(k, d)$:** Both are strictly $O(k)$-invariant. Once $W_t$ is inside the basin of $E_{\mathrm{top}}$, averaging cancels stochastic fluctuations and drives $\operatorname{Var}(\bar{P}_T) = O(1/T)$ instead of $O(\eta)$, **suppressing** excursions into $\mathcal{D}_k^{(c)}$. The only singularity they can hit is the **cut locus** (when $\bar{P}_T$ has equal $k$-th and $(k+1)$-th eigenvalues because $W_t$ spent balanced time on orthogonal subspaces like $\{1,2\}$ and $\{3,4\}$).
* **Extrinsic Stiefel averaging ($\bar{W}_T = \frac{1}{T}\sum_{t=0}^{T-1} W_t$, projected via $\mathrm{qr}(\bar{W}_T)$) — post-recovery phantom drops:** Because $\mathrm{St}(k, d)$ remembers signs and $O(k)$-rotations, averaging in $\mathbb{R}^{d \times k}$ can force $\operatorname{col}(\bar{W}_T)$ straight into $\mathcal{D}_k^{(1)}$ **after $W_t$ itself has completely recovered**:
  1. Suppose $W_t$ starts with $e_1^\top w_{0,1} \gt 0$, crosses $\mathcal{D}_k^{(1)}$ once at $t_0$ (flipping $e_1^\top w_{t,1} \lt 0$ while passing through the $+e_3$ hemisphere), and recovers cleanly to $w_{t,1} \to -e_1$ for $t \ge t_1$.
  2. The running sum $S_1(T) = \sum_{t=0}^{T-1} e_1^\top w_{t,1}$ is strictly positive at $T = t_0$ and diverges to $-\infty$ as $T \to \infty$. By the discrete intermediate value theorem, there is a **post-recovery time** $T^* \gt t_1$ (when $W_t$ is already sitting at $\sigma_1 \approx \sigma_2 \approx 1$) where $e_1^\top \bar{w}_{T^*, 1} \approx 0$.
  3. Meanwhile, the accumulated transverse transient $\frac{1}{T^*}\sum_{t=0}^{T^*-1} e_3^\top w_{t,1}$ stays strictly positive. When $\mathrm{qr}(\bar{W}_{T^*})$ normalizes column $1$, the surviving $e_3$ residual takes over and $\sigma_k(\Psi_k^\top \mathrm{qr}(\bar{W}_{T^*}))$ **collapses to $\approx 0$**, dropping the averaged subspace back onto $\mathcal{D}_k^{(1)}$.
  4. The same cancellation happens even *without* an initial crossing if the top-$k$ eigenspace is degenerate ($\lambda_1 = \dots = \lambda_k$), since $O(k)$ drift inside $E_{\mathrm{top}}$ can drive $\Psi_k^\top \bar{W}_T$ near rank deficiency while $E_{\mathrm{top}}^\perp$ noise residuals survive.

Note that this is a *passive* readout effect (Polyak–Ruppert averaging does not feed back into $W_{t+1}$). To make the actual trajectory $W_t$ drop faster or drop again after recovery, you have to modify the update rule itself.

---

## 2. Gradient-Step Modifications That Accelerate Drops and Trigger Re-Drops

### A. Switch from Multiplicative QR-Oja to Tangential or Geodesic Riemannian GD (Catapult Re-Drops)
The standard QR-Oja step $W_{t+1} = \mathrm{qr}((I_d + \eta_t x_t x_t^\top) W_t)$ has built-in implicit damping that **protects $E_{\mathrm{top}}$ after recovery**. Compare it directly against **explicit tangential QR-GD**,
$$W_{t+1} = \mathrm{qr}\!\Big(W_t + \eta_t (I_d - W_t W_t^\top) x_t x_t^\top W_t\Big),$$
for $k = 1$, $A = \mathrm{diag}(\lambda_1, \lambda_2)$, $\Delta = \lambda_1 - \lambda_2 \gt 0$, and $w_t = (\cos\theta_t, \sin\theta_t)^\top$:

* **Deterministic flow (all $\eta \gt 0$):**
  * *Multiplicative QR-Oja:* $\tan\theta_{t+1} = \frac{1 + \eta\lambda_2}{1 + \eta\lambda_1}\tan\theta_t$. Strictly contractive for **every** $\eta \gt 0$; it can never overshoot $E_{\mathrm{top}}$ or re-drop.
  * *Tangential QR-GD:*
    $$\tan\theta_{t+1} = \tan\theta_t \cdot \frac{1 - \eta\Delta\cos^2\theta_t}{1 + \eta\Delta\sin^2\theta_t}.$$
    Whenever $\eta \gt \frac{2}{\Delta}$ (the Edge-of-Stability / catapult threshold), the global minimum $\theta = 0$ becomes **linearly unstable** ($|1 - \eta\Delta| \gt 1$). Starting arbitrarily close to $E_{\mathrm{top}}$, $\theta_t$ amplifies exponentially until $\tan\theta_t \sim (\eta\Delta)^{-1/2}$, at which point a single step **catapults** $\tan\theta_{t+1} \approx -\frac{1}{2}\sqrt{\eta\Delta}$, dropping $\sigma_1 = \cos\theta_{t+1}$ down to $O\big((\eta\Delta)^{-1/2}\big)$ right against $\mathcal{D}_1$.
  * *Geodesic (Exp-map) Riemannian GD:* $\theta_{t+1} = \theta_t - \frac{\eta\Delta}{2}\sin(2\theta_t)$. Because the angle wraps around $\mathbb{RP}^1$, taking $\eta\Delta \ge \frac{3\pi}{2}$ lets a trajectory **deterministically cross and hit $\mathcal{D}_1$** ($\theta = \pm\pi/2$) and enter a chaotic regime of repeated post-recovery drops.
* **Stochastic vulnerability right at $E_{\mathrm{top}}$ ($\theta_t = \delta \ll 1$, $x_t = (u_t, v_t)^\top$):**
  * *Multiplicative QR-Oja:* $\tan\theta_{t+1} \approx \frac{\delta + \eta u_t v_t}{1 + \eta u_t^2}$. Large signal draws $u_t$ **damp** the kick via the $1 + \eta u_t^2$ denominator (even at $\delta = 0$, $|\tan\theta_{t+1}| \le \frac{1}{2}\sqrt{\eta}|v_t|$).
  * *Tangential QR-Oja:* $\tan\theta_{t+1} \approx \delta(1 - \eta u_t^2) + \eta u_t v_t$. There is **no denominator damping**: at $\delta = 0$ the kick grows linearly without bound in $\eta u_t v_t$, and even with **zero transverse noise** ($v_t \equiv 0$), $E_{\mathrm{top}}$ loses linear stability and ejects $W_t$ back toward $\mathcal{D}_1$ whenever the Lyapunov exponent $\mathbb{E}[\ln|1 - \eta u_t^2|] \gt 0$.

### B. Underdamped Heavy-Ball Momentum (Feedback Averaging of Gradients)
Replacing passive Polyak–Ruppert averaging with **feedback momentum** on $\mathrm{Gr}(k, d)$—
$$V_{t+1} = \beta\, \mathcal{T}_{W_t \leftarrow W_{t-1}}(V_t) + \eta G_t, \qquad W_{t+1} = \mathrm{Retr}_{W_t}(V_{t+1}), \qquad \beta \in (0, 1)$$
—accelerates drops and enables re-drops through two distinct mechanisms:

1. **Barrier reduction by $(1 - \beta)$:** In the small-$\eta$ underdamped Langevin limit, momentum inflates the effective noise temperature from $T_{\mathrm{eff}} = \frac{\eta\sigma^2}{2}$ to
   $$T_{\mathrm{eff}} = \frac{\eta \sigma^2}{2(1 - \beta)}.$$
   This slashes the Freidlin–Wentzell action $V_c / T_{\mathrm{eff}}$ linearly in $(1 - \beta)$, making both initial excursions and post-recovery re-drops into $N_\varepsilon(\mathcal{D}_k^{(c)})$ **exponentially more likely** as $\beta \to 1$.
2. **Deterministic cross-mode slingshot ($k \ge 2$):** From a generic non-Schubert initialization $W_0$ with $\theta_1 = \theta_2 = \pi/4$ in $\mathrm{Gr}(2, 4)$, the initial excess potential energy is $L(W_0) - L(E_{\mathrm{top}}) = \frac{1}{4}(\Delta_1 + \Delta_2)$, which is **strictly larger** than the barrier height of the corank-$1$ Schubert saddle $\{1, 3\} \in \mathcal{D}_2^{(1)}$ ($\frac{1}{2}\Delta_2$, since $\Delta_1 \gt \Delta_2$). Overdamped Oja immediately dissipates this excess energy, whereas underdamped momentum ($\beta \approx 1$) converts the steep $\Delta_1$ drop into kinetic energy that—coupled through the curvature of $\mathrm{Gr}(2, 4)$—can sling the shallow $\Delta_2$ mode straight over the $\{1, 3\}$ barrier into $\mathcal{D}_2^{(1)}$.

### C. Adaptive / Sign Preconditioning and Step-Size Schedules
* **Adam / RMSProp / Sign-like preconditioning:** Scaling each coordinate by its inverse RMS gradient (or data variance $D^{-1} = \mathrm{diag}(A)^{-1}$) flattens the eigenvalue ratios $\lambda_i / \lambda_j \to 1$. Near $E_{\mathrm{top}}$, normalizing small noisy gradients equalizes step sizes across eigenmodes, stripping away the spectral-gap protection that keeps $W_t$ away from $\mathcal{D}_k^{(1)}$ and allowing post-recovery wandering back toward low-rank saddles.
* **Cyclical step sizes / warm restarts:** Under constant $\eta \gt 0$, stochastic QR-Oja is ergodic and visits $N_\varepsilon(\mathcal{D}_k^{(c)})$ infinitely often a.s. A warm restart (spiking $\eta_t$ back up after decay) immediately re-enters that ergodic regime, producing repeated drop-and-recovery cycles—especially fast when combined with tangential updates or $\beta \to 1$.

---

## Summary Comparison

| Modification | Accelerates Initial Drop into $\mathcal{D}_k$? | Causes Post-Recovery Re-Drop into $\mathcal{D}_k$? | Underlying Mechanism |
| :--- | :--- | :--- | :--- |
| **Projector / Fréchet Polyak–Ruppert** | No (suppresses noise) | No (except cut-locus jumps) | $O(1/T)$ variance reduction |
| **Extrinsic Stiefel Polyak–Ruppert** ($\mathrm{qr}(\bar{W}_T)$) | Only if $W_t$ oscillates across signs early | **Yes (in $\bar{W}_T$, not $W_t$)** | Antipodal sign cancellation in $\mathrm{St}(k, d)$ after a crossing |
| **Tangential / Geodesic Riemannian GD** | **Yes** (unbounded $\eta u v$ kicks) | **Yes** (even deterministically!) | Removes $(1+\eta u^2)^{-1}$ damping; $E_{\mathrm{top}}$ destabilizes at $\eta \gt 2/\Delta$ or $\mathbb{E}[\ln|1-\eta u^2|] \gt 0$ |
| **Heavy-Ball Momentum ($\beta \to 1$)** | **Yes** (integrates noise bursts) | **Yes** (stochastic & cross-mode slingshot) | Inflates $T_{\mathrm{eff}} \propto \frac{\eta}{1-\beta}$; transfers steep-mode kinetic energy into shallow modes |
| **Adaptive / Variance Preconditioning** | **Yes** (flattens spectral gap) | **Yes** (at non-vanishing $\eta$) | Equalizes gradient scales across $E_{\mathrm{top}}$ and $E_{\mathrm{top}}^\perp$ |

---

**User:** yes. i want to be able to control corank drops

**Assistant:**

You can dial **exact corank-$c$ drops** on $\mathrm{Gr}(k, d)$ for any $c \in \{1, \dots, \min(k, d - k)\}$—both on demand and repeatedly after recovery—**without any oracle knowledge of $E_{\mathrm{top}}$ or $A$**, by pairing the **mini-batch size $b = c$** with a single large **tangential QR-Oja spike**.

---

## 1. The Exact Batch-Rank Corank-$c$ Control Law

Suppose $W_t \in \mathrm{St}(k, d)$ has converged within distance $\delta := \sin\theta_k(\mathcal{V}_t, E_{\mathrm{top}}) \ll 1$ of $E_{\mathrm{top}}$. Draw an i.i.d. mini-batch of **exact size $b = c \in \{1, \dots, \min(k, d-k)\}$** from a continuous distribution with $A \succ 0$, form $\hat{A}_t = \frac{1}{c}\sum_{m=1}^c x_m x_m^\top$, and compare one large-$\eta_{\mathrm{spike}}$ step of the two rules:

1. **Tangential QR-Oja spike** ($W_{t+1} = \mathrm{qr}\big(W_t + \eta_{\mathrm{spike}} (I_d - W_t W_t^\top)\hat{A}_t W_t\big)$):
   Let $G_t := (I_d - W_t W_t^\top)\hat{A}_t W_t$. Because $\operatorname{rank}(\hat{A}_t) = c$ a.s., we have $\operatorname{rank}(G_t) = c$ a.s. and $W_t^\top G_t = 0$. Therefore:
   * The $(k - c)$-dimensional subspace $\mathcal{V}_t \cap \ker(G_t)$ is fixed **pointwise** for every $\eta_{\mathrm{spike}} \in (0, \infty)$, keeping $k - c$ singular values pinned at $\ge \sqrt{1 - \delta^2}$.
   * The remaining $c$-dimensional subspace rotates into $\operatorname{col}(G_t) \subset \mathcal{V}_t^\perp$. Since every unit vector $v \in \mathcal{V}_t^\perp$ satisfies $\|\Psi_k^\top v\| \le \sin\theta_k(\mathcal{V}_t, E_{\mathrm{top}}) = \delta$, the thin SVD $G_t = U_G \Sigma_G V_G^\top$ yields exact operator bounds on the $c$ dropped singular values:
     $$\sigma_j(\Psi_k^\top W_{t+1}) = 1 - O(\delta^2) \quad (j \le k-c), \qquad \sigma_j(\Psi_k^\top W_{t+1}) \le \delta + \frac{1}{\sqrt{1 + \eta_{\mathrm{spike}}^2 \sigma_c(G_t)^2}} \quad (j \gt k-c).$$
   **Convergence-amplified depth:** The better converged $W_t$ is ($\delta \to 0$), the closer $\mathcal{V}_t^\perp$ aligns with $E_{\mathrm{top}}^\perp$, so the *deeper* a single batch-$c$ tangential spike plunges $W_{t+1}$ into $N_\varepsilon(\mathcal{D}_k^{(c)})$—and the sharper the subsequent $c$-stage Newton-polygon recovery staircase.

2. **Multiplicative QR-Oja spike** ($W_{t+1} = \mathrm{qr}((I_d + \eta_{\mathrm{spike}} \hat{A}_t) W_t)$) on the **identical** mini-batch:
   As $\eta_{\mathrm{spike}} \to \infty$, $\operatorname{col}((I_d + \eta_{\mathrm{spike}} \hat{A}_t)W_t) \to (\mathcal{V}_t \cap \ker \hat{A}_t) \oplus \operatorname{span}\{x_1, \dots, x_c\}$. Because $\hat{A}_t$ does not project out $W_t$, the random span $\{x_1, \dots, x_c\}$ is weighted toward the *largest* eigenvalues $\lambda_1, \dots, \lambda_k$ and retains $O(1)$ overlap with $E_{\mathrm{top}}$, blocking systematic corank-$c$ drops.

### Control-Dial Reference

| Desired Behavior | Exact Control Lever | Quantitative Scaling |
| :--- | :--- | :--- |
| **Target corank $c$** | Mini-batch size $b = c$ in tangential spike | Drops exactly $c$ singular values; preserves $k - c$ at $\approx 1$ |
| **Drop depth $\varepsilon$** | Spike step size $\eta_{\mathrm{spike}}$ & pre-spike accuracy $\delta$ | $\varepsilon \approx \max\big(\delta,\, (\eta_{\mathrm{spike}}\sigma_c(G_t))^{-1}\big)$ |
| **Repeated post-recovery drops** | Schedule periodic tangential spikes during small-$\eta$ recovery | Works identically at any $t_{\mathrm{drop}}$ once $\delta \ll 1$ |
| **Delayed phantom drop (readout only)** | Extrinsic Stiefel Polyak–Ruppert $\mathrm{qr}(\bar{W}_T)$ after a sign-flipping crossing | Drops to $\mathcal{D}_k^{(1)}$ at $T^* \approx 2 t_{\mathrm{drop}} + \Delta t_{\mathrm{rec}}$; projector average $\bar{P}_T$ stays flat |

---

## 2. Python Control Lab (`control_corank_drops.py`)

This self-contained script implements the general oracle-free dial `trigger_corank_drop(W, rng, eigvals, target_corank, eta_spike)` for any $\mathrm{Gr}(k, d)$ and produces a three-panel diagnostic figure:
* **Panel A ($\mathrm{Gr}(2, 4)$):** Converges from a non-Schubert initialization, then fires a **batch-$1$ spike** (corank-$1$ drop) followed after recovery by a **batch-$2$ spike** (corank-$2$ drop + two-stage staircase), comparing **Tangential QR-Oja** against **Multiplicative QR-Oja** on the exact same random draws.
* **Panel B ($\mathrm{Gr}(2, 4)$):** Compares the live iterate $W_t$, **Projector Polyak–Ruppert** ($\bar{P}_T = \frac{1}{T}\sum W_m W_m^\top$), and **Extrinsic Stiefel Polyak–Ruppert** ($\mathrm{qr}(\bar{W}_T)$) across a sign-flipping crossing, displaying the delayed post-recovery phantom drop at $T^* \approx 2 t_{\mathrm{drop}} + \Delta t_{\mathrm{rec}}$.
* **Panel C ($\mathrm{Gr}(3, 6)$):** Demonstrates the general corank dial by triggering $c = 1$, $c = 2$, and $c = 3$ drops sequentially on $\mathrm{Gr}(3, 6)$, plotting all three singular values and the $1$-, $2$-, and $3$-step nuclear-norm recovery staircases.

Run with `python control_corank_drops.py` (or `uv run --with numpy --with matplotlib python control_corank_drops.py`).

```python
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
```

---

## 3. Practical Knobs to Customize Your Experiments

* **Arbitrary Grassmannian $\mathrm{Gr}(k, d)$:** Change `eigvals` and the initial $W$ shape in `run_panel_c_gr36_dial` (e.g., $k = 5, d = 12$); calling `trigger_corank_drop(W, rng, eigvals, target_corank=c)` works verbatim for every $c \in \{1, \dots, \min(k, d-k)\}$.
* **Making plateaus longer and flatter:** Lower `eta_rec` (for example from `2.5e-4` to `5e-5`) and increase `eta_spike` (e.g., `1000.0`). Both lower the residual $\delta$ and $\eta_{\mathrm{spike}}^{-1}$, pushing dropped singular values closer to $10^{-3}$ and stretching each plateau logarithmically as $\ln(1/\varepsilon)/\Delta_r$.
* **Inducing continuous chaotic re-drops without manual scheduling:** Replace the one-step spike with a sustained step size above the deterministic stability threshold $\eta \gt \frac{2}{\lambda_1 - \lambda_d}$ in `tangential_qr_step`, or use a cyclical learning-rate schedule that alternates between $\eta_{\mathrm{spike}}$ and $\eta_{\mathrm{rec}}$.