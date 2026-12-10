# Collateral-Free Rank-Drop Techniques on $\mathrm{Gr}(k, d)$

On the Grassmannian $\mathrm{Gr}(k, d)$, a rank-drop update leaves the other $k - c$ overlap singular values $\sigma_1(\Psi_k^\top W_t), \dots, \sigma_{k-c}(\Psi_k^\top W_t)$ untouched if and only if it obeys the **kernel-invariance principle**: the perturbation must have rank $c$ and fix a $(k - c)$-dimensional subspace $\mathcal{V}_{\mathrm{keep}} \subset \mathcal{V}_t$ pointwise.

Assume $W_t \in \mathrm{St}(k, d)$ has converged within distance $\delta := \sin\theta_k(\mathcal{V}_t, E_{\mathrm{top}}) \ll 1$ of $E_{\mathrm{top}} = \operatorname{col}(\Psi_k)$. Because every unit vector $q \in \mathcal{V}_{\mathrm{keep}}$ is unmoved, the Courant–Fischer minimax theorem guarantees
$$\sigma_1(\Psi_k^\top W_{t+1}), \dots, \sigma_{k-c}(\Psi_k^\top W_{t+1}) \ge \cos\theta_k(\mathcal{V}_t, E_{\mathrm{top}}) = \sqrt{1 - \delta^2} = 1 - O(\delta^2).$$
Four techniques satisfy this principle, trading off **oracle knowledge**, **drop depth**, and whether the live iterate $W_t$ itself is modified.

---

### 1. Blind Batch-$c$ Tangential QR-Oja Spike (Oracle-Free Control)
Draw $c \in \{1, \dots, \min(k, d - k)\}$ i.i.d. samples $x_1, \dots, x_c$ from a continuous distribution with $A \succ 0$, form $\hat{A}_t = \frac{1}{c}\sum_{m=1}^c x_m x_m^\top$, and take one large tangential step:
$$W_{t+1} = \mathrm{qr}\big(W_t + \eta_{\mathrm{spike}} G_t\big), \qquad G_t := (I_d - W_t W_t^\top)\hat{A}_t W_t.$$
* **Why the other $k - c$ survive:** Since $\operatorname{rank}(\hat{A}_t) = c$ almost surely, $\operatorname{rank}(G_t) = c$ and $W_t^\top G_t = 0$. The $(k - c)$-plane $\mathcal{V}_{\mathrm{keep}} = \mathcal{V}_t \cap \ker(G_t)$ is fixed identically, keeping $\sigma_1, \dots, \sigma_{k-c} = 1 - O(\delta^2)$ with zero internal rotation.
* **Why the remaining $c$ plunge into $\mathcal{D}_k^{(c)}$:** The orthogonal $c$-plane rotates into $\operatorname{col}(G_t) \subset \mathcal{V}_t^\perp$. Because every unit vector in $\mathcal{V}_t^\perp$ satisfies $\|\Psi_k^\top v\| \le \delta$, the dropped singular values obey
  $$\sigma_j(\Psi_k^\top W_{t+1}) \le \delta + \frac{1}{\sqrt{1 + \eta_{\mathrm{spike}}^2 \sigma_c(G_t)^2}} \qquad (j = k - c + 1, \dots, k).$$
* **Tradeoff:** Requires zero knowledge of $E_{\mathrm{top}}$ or $A$ and works even at exact convergence ($\delta = 0$), but knocks out a *random* $c$-plane inside $E_{\mathrm{top}}$ (biased toward large eigenvalues).

### 2. Targeted Probe Tangential QR-Oja Spike (Surgical Feature Disabling)
Use the same tangential update as Technique 1, but replace the random batch with a structured $c$-column probe $X = U + V$, where $\operatorname{col}(U) = \mathcal{F}_{\mathrm{drop}} \subset E_{\mathrm{top}}$ is the exact $c$-dimensional feature subspace to disable and $\operatorname{col}(V) \subset E_{\mathrm{top}}^\perp$ is any full-rank $c$-plane (for $c = 1$: $x = f_{\mathrm{bad}} + v_\perp$).
* **Exact surgical guarantee:** At $\delta = 0$, $G_t = \frac{1}{c} V U^\top$ in the $E_{\mathrm{top}} \oplus E_{\mathrm{top}}^\perp$ decomposition, so $\ker(G_t) = \mathcal{F}_{\mathrm{drop}}^\perp \cap E_{\mathrm{top}}$. Every feature orthogonal to $\mathcal{F}_{\mathrm{drop}}$ is preserved identically—neither its singular value nor its direction inside $E_{\mathrm{top}}$ changes—while $\mathcal{F}_{\mathrm{drop}}$ rotates cleanly into $\operatorname{col}(V) \subset E_{\mathrm{top}}^\perp$.
* **Caveat:** Requires knowing $\mathcal{F}_{\mathrm{drop}}$ and relies on feature orthogonality; any non-orthogonal (superposed) feature at angle $\alpha$ to $\mathcal{F}_{\mathrm{drop}}$ is attenuated by $\sin\alpha$.

### 3. Single Rank-$c$ Multiplicative QR-Oja Step (Tilted or Crossing Perturbation)
Apply one rank-$c$ multiplicative QR-Oja update $W_{t+1} = \mathrm{qr}\big((I_d + \eta \hat{A}_t) W_t\big)$ (for $c = 1$: $W_{t+1} = \mathrm{qr}(W_t + \eta x x^\top W_t)$).
* **Why the other $k - c$ survive:** The matrix $I_d + \eta \hat{A}_t$ acts as the identity on $(\operatorname{span}\{x_1, \dots, x_c\})^\perp$, so it fixes the $(k - c)$-dimensional subspace $\mathcal{V}_t \cap (\operatorname{span}\{x_1, \dots, x_c\})^\perp$ pointwise. Hence $\sigma_1, \dots, \sigma_{k-c} \ge 1 - O(\delta^2)$ unconditionally.
* **Why dropping $\sigma_{k-c+1}, \dots, \sigma_k$ is stricter:** Because $W_t$ is not projected out, a random sample $x = u + v \in E_{\mathrm{top}} \oplus E_{\mathrm{top}}^\perp$ at $\delta = 0$ maps $u$ to $(1 + \eta\|u\|^2)u + \eta\|u\|^2 v$, whose overlap with $E_{\mathrm{top}}$ stays bounded below by $\|u\| / \|x\|$. Achieving a deep corank-$1$ drop therefore requires either:
  1. **Heavy transverse tilt:** $\|u\| \ll \|v\|$ with $\eta\|u\|\|v\| \gg 1$ (so $\|u\|/\|x\| \to 0$), or
  2. **Sign-flipping crossing ($\delta \gt 0$):** Writing $\mathcal{V}_t = \operatorname{col}\binom{I_k}{Z_t}$, choosing $x$ satisfying the Matrix Determinant Lemma threshold $1 + \eta(\|u\|^2 + v^\top Z_t u) \le 0$ crosses $\mathcal{D}_k^{(1)}$ while leaving the other $k - 1$ singular values untouched.

### 4. Extrinsic Stiefel Polyak–Ruppert Averaging (Passive Readout Drop)
Maintain the raw matrix average $\bar{W}_T = \frac{1}{T}\sum_{t=0}^{T-1} W_t$ on $\mathbb{R}^{d \times k}$ and project via $\mathrm{qr}(\bar{W}_T)$ after a trajectory undergoes a sign-flipping corank-$1$ crossing in one column (e.g., $w_{t,1}$ flips from $+e_1$ to $-e_1$ and recovers, while $w_{t,2}, \dots, w_{t,k}$ keep fixed signs).
* **Why the other $k - 1$ survive:** At the post-recovery time $T^*$ where pre-crossing $+e_1$ and post-crossing $-e_1$ contributions cancel in $\bar{W}_{T^*}$, only column $1$ collapses onto its surviving $E_{\mathrm{top}}^\perp$ transient (dropping $\sigma_k(\Psi_k^\top \mathrm{qr}(\bar{W}_{T^*})) \to 0$). The remaining $k - 1$ columns never experience sign cancellation, and the live iterate $W_t$ is completely unaffected because $\bar{W}_T$ has no feedback into the update loop.
* **Caveat:** Readout-only; disappears completely under $O(k)$-invariant projector averaging $\bar{P}_T = \frac{1}{T}\sum W_t W_t^\top$.

---

### Comparison of Collateral-Free Rank-Drop Techniques

| Technique | Max Drop Corank | Preserved $k - c$ Singular Values | Dropped $c$ Singular Values | Needs $E_{\mathrm{top}}$ Knowledge? | Modifies Live $W_t$? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Blind batch-$c$ tangential spike** | Any $c \le \min(k, d-k)$ | $1 - O(\delta^2)$ (zero rotation on $\ker G_t$) | $\le \delta + (\eta \sigma_c(G_t))^{-1}$ | No (random $c$-plane) | Yes |
| **2. Targeted tangential probe** | Any $c \le \min(k, d-k)$ | $1 - O(\delta^2)$ (exact $\mathcal{F}_{\mathrm{drop}}^\perp$ preserved) | $\le \delta + (\eta \sigma_c(G_t))^{-1}$ | Yes ($\mathcal{F}_{\mathrm{drop}}$) | Yes |
| **3. Single rank-$c$ multiplicative step** | Any $c \le \min(k, d-k)$ | $1 - O(\delta^2)$ (via interlacing) | $O(\|u\|/\|x\|)$ or $0$ at crossing | Only for tilt / crossing | Yes |
| **4. Extrinsic Stiefel Polyak–Ruppert** | $c = 1$ per flipped col | $1 - O(\delta^2)$ (unflipped cols intact) | $\approx 0$ at cancellation time $T^*$ | No (requires prior flip) | No (readout) |

By contrast, multi-step global instabilities—such as sustained tangential catapults ($\eta \gt 2/\Delta$), underdamped Heavy-Ball momentum ($\beta \to 1$), or adaptive preconditioning—do not restrict perturbations to a fixed rank-$c$ subspace and therefore degrade all $k$ singular values together. All four collateral-free techniques above produce weight-space drops near the unstable Schubert divisor $\mathcal{D}_k^{(c)}$; under continued small-$\eta$ training with $\lambda_{\mathrm{bad}} \gt \lambda_{k+1}$, the disabled singular values eventually snap back to $1$ in descending order of spectral gap unless the data variance $\lambda_{\mathrm{bad}}$ is itself removed into $\ker A$.