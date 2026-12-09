---
title: "Which direction does Oja’s method select near an eigenvalue collision?"
date: "8 December 2026"
header-includes: |
  <style>
  body { max-width: 54rem; padding: 2rem 1.4rem 5rem; line-height: 1.55; color: #1f2933; }
  h1, h2, h3 { line-height: 1.2; }
  h2 { margin-top: 2.5rem; }
  math[display="block"] { overflow-x: auto; overflow-y: hidden; padding: .4em 0; }
  table { display: block; max-width: 100%; overflow-x: auto; font-variant-numeric: tabular-nums; }
  th, td { padding: .35rem .6rem; }
  a { color: #145a74; }
  @media print { body { max-width: none; padding: 0; } figure, tr { break-inside: avoid; } }
  </style>
---

## More squared projection on the lower-variance axis

Consider a streaming PCA problem in which the first coordinate captures slightly more variance than the second. Most observations are small and favor the second axis. A few large observations tilt the population covariance toward the first. With a constant learning rate, normalized Oja can favor the second axis in its long-run mean squared alignment. In a bounded example below, 62.50% of the squared projection falls on the lower-variance axis. The effect persists in a three-dimensional model with a curved direction transverse to a manifold of minima.

The mechanism can be calculated exactly for a family of planar data distributions. At the population eigenvalue collision, different angular data laws can produce the same loss and the same stochastic-gradient covariance at every parameter value. They can nevertheless select opposite directions. In the constructed family, the order of the first moment that distinguishes the data laws determines how small the effect is and how long an opposing initialization can conceal it.

### The loss and the observable

The samples $x$ are independent, identically distributed and centered, with $\Sigma=\mathbb E[xx^\top]$. The constant-step normalized Oja update and the population loss are

$$
w_{j+1}=\frac{(I+\eta x_jx_j^\top)w_j}{\|(I+\eta x_jx_j^\top)w_j\|},
\qquad L(w)=-\tfrac12 w^\top\Sigma w,\qquad \|w\|=1,\quad \eta>0 .
$$

Opposite vectors represent the same line. In the plane write $w=(\cos\theta,\sin\theta)$, with $\theta$ modulo $\pi$. For diagonal $\Sigma$ let $\Delta=\Sigma_{11}-\Sigma_{22}$. Then $L(\theta)=-\operatorname{tr}(\Sigma)/4-(\Delta/4)\cos 2\theta$. At $e_1$, the angular curvature is $\Delta$. At $\Delta=0$ the population cannot distinguish any two lines. Along the deterministic Oja flow, $\tan\theta(t)=e^{-\Delta t}\tan\theta(0)$ wherever this coordinate is finite. Every initial line is stationary at the tie.

For the stochastic iteration, denote the stationary angular law by $\pi_\eta$. Measure directional preference by

$$
D_\eta=\mathbb E_{\pi_\eta}[w_1^2-w_2^2]=\mathbb E_{\pi_\eta}\cos 2\theta .
$$

Thus $D_\eta=-0.25$ gives mean squared projections $0.375$ and $0.625$. A masked population preference has a direct loss interpretation. The expected loss under $\pi_\eta$ minus its value under a uniform line equals $-\Delta D_\eta/4$. Individual paths keep fluctuating. All stationary alignment claims below concern their distribution.

### A two-radius experiment

At squared radius $S=\|x\|^2=s$, draw the sample angle $\phi$ on $[0,2\pi)$ with density $(1+b_s\cos 2\phi)/(2\pi)$. Positive $b_s$ favors the first axis. The density is positive at every angle in both rows.

| Squared radius $s$ | Probability | Angular coefficient $b_s$ |
|---:|---:|---:|
| 1 | $9/10$ | $-4/5$ |
| 25 | $1/10$ | $3/10$ |

The population gap is $3/200$ and the trace is $17/5$. The exact reversal occurs at $\eta=2/575$. Below that rate $D_\eta>0$, at the rate the angular law is uniform, and above it $D_\eta<0$. Already at $\eta=0.01$, where $\eta S\leq 0.25$ for every sample, $D_\eta$ is approximately $-0.09830$. At $\eta=0.1$, a rational calculation gives $-0.250055946<D_\eta<-0.250055943$. The direct simulation gives $-0.24726$ with standard error $0.00121$. The discrepancy is 2.30 standard errors. Both estimates resolve the direction.

![Stationary alignment, repeated sign reversals, moment matching and delayed selection in normalized Oja iteration.](results/selection.png)

**Figure 1.** A and B show $D_\eta$ at fixed data laws. Both populations favor $e_1$. Negative values favor $e_2$ in stationary squared projection. Vertical dotted lines mark exact uniformity. Simulation error bars use independent paths. C shows the magnitude of the preference at a population tie for laws matched through degree $2m-1$. D shows when an ensemble starting at $e_1$ first acquires a negative mean contrast. Its vertical axis is iteration count times $d_1=\mathbb E[(\eta S/(2+\eta S))^2]$. Dots give midpoints of analytical bounds, with widths smaller than the symbols. The dashed lines include the constant term in the small-step prediction. Colors in C and D refer to the same moment order.

## An exact finite-step selection rule

Allow each of finitely many positive radii to favor its own direction. Encode that direction by a complex number $b_s$ with $|b_s|<1$. Use the conditional density

$$
p(\phi\mid s)=\frac{1+\operatorname{Re}(b_s e^{-2i\phi})}{2\pi}.
$$

This stipulates a single angular harmonic at each radius. It allows anisotropy to rotate or reverse with radius. Let $t=\eta/2$ and define the radially weighted scatter matrix

$$
C_\eta=\mathbb E\!\left[\frac{xx^\top}{1+t\|x\|^2}\right].
$$

**Stationary orientation theorem.** For every finite $\eta>0$, the projective chain has a unique stationary law. If $C_\eta$ has distinct eigenvalues, the principal eigenline of $\mathbb E_{\pi_\eta}[ww^\top]$ is exactly the principal eigenline of $C_\eta$. If $C_\eta$ is scalar, the entire stationary angular law is uniform. For these data laws, uniformity, isotropy of the stationary second moment and isotropy of $C_\eta$ are equivalent.

Large observations contribute in proportion to $s$ to the population covariance. Their directional effect on a uniformly distributed input line is proportional to $q_s=ts/(1+ts)$. This bounded response explains the shift. For a fixed nonzero population gap, the selected line approaches the population eigenline as $\eta\downarrow0$. Near a tie, a small change of weight can reverse their order. Appendix A proves that repeated updates from a nonuniform angular law multiply the one-step anisotropy by a positive real factor. This step establishes the stationary orientation.

For real coefficients the sign reduces to that of

$$
F(t)=\sum_i\frac{p_i b_i s_i}{1+t s_i}.
$$

For the two-radius experiment the numerator over the common denominator is $(3/100)-(69/4)t$. An arbitrarily small positive curvature can show this effect by adjusting the last angular coefficient toward $36/125$. At that value the population ties exactly while every $\eta>0$ favors $e_2$.

### Any finite sequence of reversals

Keep a single data law while changing the learning rate. With three equally probable squared radii $(1,2,4)$ and coefficients $(2/3,-9/10,1/3)$,

$$
F(t)=\frac{4}{15}\frac{(t-1/4)(t-1)}
{(1+t)(1+2t)(1+4t)} .
$$

The population gap stays $1/30$. The algorithm favors $e_2$ throughout $1/2<\eta<2$ and $e_1$ on either side. The effect here is small, with $D_1\simeq-0.003448$. Its two changes of sign make this example informative.

With $r$ distinct positive radii, a nonzero $F$ can change sign at most $r-1$ times. Any prescribed list of up to $r-1$ distinct positive switching rates is attainable. Choose a real polynomial $P(t)$ with simple roots at half those rates. For arbitrary masses $p_i>0$ summing to one, set

$$
b_i=\frac{c P(-1/s_i)}{p_i s_i\prod_{j\ne i}(1-s_j/s_i)} .
$$

The partial fractions give $F(t)=cP(t)/\prod_j(1+t s_j)$. Choose the sign of $c$ to favor $e_1$ in the population and its magnitude small enough to keep every conditional density positive. Scaling $c$ brings the loss as close to the eigenvalue collision as desired while preserving all switching rates.

### What a uniform snapshot conceals

At either switching rate in the three-radius example, every angular histogram at stationarity is uniform. The order of consecutive observations still carries directional information. With $\alpha_j=2\theta_j$, measure the lag-one asymmetry

$$
J=\mathbb E\!\left[\cos\alpha_0\cos(2\alpha_1)-
                         \cos(2\alpha_0)\cos\alpha_1\right].
$$

A reversible process has $J=0$. At the two uniform points the exact values and direct simulations are

| $\eta$ | Exact $J$ | Cartesian simulation, mean ± one SE |
|---:|---:|---:|
| $1/2$ | $-41/12000$ | $-0.003415\ \pm\ 0.000016$ |
| $2$ | $19/6000$ | $0.003184\ \pm\ 0.000066$ |

The rotationally symmetric control gives $0.000014\pm0.000037$ at $\eta=1$. More generally, at a uniform point in the real-coefficient family, the chain is reversible exactly when every radius has zero angular coefficient. For $r$ radii, some pair of adjacent angular harmonics of order at most $r$ detects the asymmetry whenever it is present. Appendix B gives the test.

## How many moments determine the direction?

Fix $m\ge3$, $0<\rho<1$, a sign $\sigma\in\{-1,1\}$ and a small complex perturbation $h$. Let $K$ be binomial with parameters $(m,1/2)$ and set

$$
S=1+K,\qquad b_S=h+\sigma\rho(-1)^K,\qquad |h|+\rho<1 .
$$

The two choices of $\sigma$ have identical Cartesian moment tensors of every degree through $2m-1$, also when $h\ne0$. In particular their population losses and pointwise stochastic-gradient covariances agree. For the tangent gradient $(I-ww^\top)xx^\top w$, these quantities only use the second and fourth sample moments. At $h=0$ all matched moments also agree with a rotationally symmetric sample law with the same radii.

One can see what a diffusion approximation would predict here. Let $a=x^\top w$ and $b=x^\top w_\perp$, where $w_\perp=(-\sin\theta,\cos\theta)$. The angular increment is $\arctan(\eta ab/(1+\eta a^2))=\eta ab-\eta^2a^3b+O(\eta^3)$. At the tie, moment matching gives $\mathbb E[ab]=\mathbb E[a^3b]=0$ and $\mathbb E[a^2 b^2]=\mathbb E[S^2]/8$ for every $\theta$. The one-step generator divided by $\eta^2$ therefore tends to $(\mathbb E[S^2]/16)\partial_\theta^2$ on smooth tests. Both streams have the same leading Brownian dynamics and uniform limiting stationary law. The next result resolves the directional difference that vanishes in this limit.

Define the complex anisotropy of a symmetric $2\times2$ matrix $C$ by $G(C)=C_{11}-C_{22}+2iC_{12}$. Its eigengap is $|G(C)|$ and its principal line has angle $\arg G(C)/2$ when the gap is nonzero. In this family $G(\Sigma)=h\,\mathbb E[S]/2$. The population singularity is at $h=0$. The stationary orientation theorem places the singularity of the algorithm at $h=\sigma h_*(t)$, where

$$
h_*(t)=\frac{\rho\,m!\,t^m}
{2^m\,\mathbb E[q_S]\prod_{j=0}^m(1+t(1+j))}.
$$

Specifically, the selected angle is $\arg(h-\sigma h_*)/2$. For real $0<h<h_*$, the two data laws have the same positive population gap and favor opposite axes. In the complex $h$ plane, this formula gives the full rotation of the selected line around the displaced collision. With $m=3,\ \rho=4/5,\ \eta=1,\ h=h_*/2=2/645$, the common population gap is $1/258$. The stationary contrasts are $-0.002795$ and $+0.008383$. Their first differing sample moment has degree six.

At the displaced collision the positive population eigengap is asymptotic to $\rho m! t^{m-1}/2^{m+1}$. At the original collision the stationary preference has magnitude of order $t^{m-2}$. More precisely, for $h=t^{m-1}z$ with fixed complex $z$ and $M_1=\mathbb E_{\pi_\eta}e^{2i\theta}$,

$$
\lim_{t\downarrow0}\frac{M_1}{t^{m-2}}=
H=\frac{\mathbb E[S]\,z-\sigma\rho m!/2^m}{2\mathbb E[S^2]} .
$$

Consequently, specifying any finite number of sample moments in advance does not determine the direction of selection for all these laws. Increasing the matching order makes the resulting preference progressively harder to measure. The result concerns a family indexed by $m$.

### When the preference becomes visible

For a uniform initial line and $j=\lfloor T/t^2\rfloor$, the same scaled moment tends to $H(1-e^{-\mathbb E[S^2]T})$. A biased initialization leaves a larger transient. Start at $e_1$ with real $H<0$. If $T_\times$ is the first iteration for which the **ensemble mean** of $w_1^2-w_2^2$ is nonpositive, then

$$
d_1 T_\times=(m-2)\log(1/t)-\log |H|+o(1),
\qquad d_1=\mathbb E[q_S^2]\sim t^2\mathbb E[S^2].
$$

The initial alignment must decay below a stationary signal of size $t^{m-2}$. This produces a logarithmic delay beyond the $t^{-2}$ relaxation scale. For $m=3,\rho=4/5,\sigma=1,h=0,\eta=1/128$, the first nonpositive mean occurs at iteration **83,490**. At $\eta=1/512$ it occurs at **1,519,696**. Exact-recursion bounds certify both integers without simulating paths of those lengths. Individual paths can cross the diagonal much earlier.

## A circle of minima with transverse curvature

The planar tie flattens the whole planar parameter space. To obtain a genuine manifold of minima, embed each base sample as $(x_1,x_2,0)$ in three dimensions. With probability $\epsilon$ replace it by an independent uniform point in the three-dimensional unit ball. On the remaining samples add independent uniform-ball noise multiplied by $\delta$. For $\epsilon,\delta>0$ this is an absolutely continuous, bounded, centered data law. Its covariance is

$$
(1-\epsilon)\operatorname{diag}(\Sigma,0)
+\frac{\epsilon+(1-\epsilon)\delta^2}{5}I_3 .
$$

At a planar tie $\Sigma=\lambda I_2$, the equatorial projective circle minimizes the loss. Its tangent Hessian eigenvalue is zero and its normal Hessian eigenvalue is $(1-\epsilon)\lambda>0$. This is a Morse–Bott minimum manifold. Changing the signed planar gap splits the circle into isolated eigenlines. The example captures a loss of identifiable direction at an eigenvalue collision. Ordinary Rayleigh-quotient losses have smooth projective eigenspaces as critical sets, which limits their use as models of intersecting critical branches.

**Persistence theorem.** Fix a base law and a finite learning rate giving a strict planar alignment contrast. For all sufficiently small positive $\epsilon$, and then all sufficiently small positive $\delta$ depending on $\epsilon$, the unique three-dimensional stationary law gives the same sign to $\mathbb E[w_1^2-w_2^2]$. Adding the same mixture and noise to two moment-matched base laws preserves their moment matching. Appendix D proves the persistence by analyzing recovery between isotropic samples.

At $\epsilon=1/16,\ \delta=0.1$, the following finite perturbations were tested directly. The contrast uses the original three-dimensional unit vector without rescaling its planar projection. Normal mass is $\mathbb E[w_3^2]$.

| Base law | $\eta$ | Planar population gap, signed | Simulated contrast ± one SE | Normal mass |
|---|---:|---:|---:|---:|
| Two radii, adjusted to the exact tie | 0.1 | 0 | $-0.26043\pm0.00144$ | 0.000184 |
| Two radii, positive gap | 0.1 | 0.0140625 | $-0.24862\pm0.00146$ | 0.000184 |
| Same tied covariance, uniform input angles | 0.1 | 0 | $-0.00233\pm0.00158$ | 0.000189 |
| Matched $m=3$, $\sigma=+1$ | 1 | 0.003634 | $-0.00221\pm0.00049$ | 0.002003 |
| Matched $m=3$, $\sigma=-1$ | 1 | 0.003634 | $+0.00793\pm0.00050$ | 0.002008 |

The first and third rows have the same loss everywhere and the same normal curvature, $1.59375$. The last two rows also match the fourth-moment tensor. The theorem proves existence for sufficiently small perturbations. The table supplies empirical estimates at the stated perturbation sizes.

## A boundary of the radial explanation

Higher angular harmonics can interact even when every sample has the same norm. Set $S=2$, $\eta=1$ and $\psi=2\phi$. Give $\psi$ density proportional to $1+(2/5)\cos(3\psi)+(2/5)\cos(4\psi)$. The covariance and fourth moments are rotationally invariant, as is every radially reweighted covariance. Yet

$$
-0.000681112 < D_\eta < -0.000681110 .
$$

Reversing the coefficient of $\cos(3\psi)$ rotates the sample law by $\pi/2$ in the physical plane and changes the sign of $D_\eta$. These distributions have identical Cartesian moments through degree five. Appendix E gives a rational residual certificate for the strict inequality. Thus the one-harmonic hypothesis in the stationary orientation theorem has observable consequences.

## Relation to prior work and status of the claims

Li, Wang, Liu and Zhang study the same normalized iteration using diffusion approximation. Their Assumption 2.1 imposes $\lambda_1>\lambda_2$, and their analysis describes convergence toward a leading eigenvector. Liu and Liu derive diffusion approximations for Oja-type algorithms, including a two-dimensional angular SDE and a stationary Fokker–Planck calculation. Li, Wang and Arora develop slow stochastic dynamics along manifolds of minimizers. Angular diffusion, fourth-moment noise and motion along a minimum manifold all have prior theory. [Li et al., NeurIPS 2017](https://proceedings.neurips.cc/paper/2017/file/13f3cf8c531952d72e5847c4183e6910-Paper.pdf) · [Liu and Liu, §4.2](https://arxiv.org/html/2301.01339) · [Li, Wang and Arora, ICLR 2022](https://arxiv.org/abs/2110.06914)

Projective stationary measures, circle transfer operators and perturbations of nearly identity random matrices also have a substantial history. Schulz-Baldes studies anomalies using a circle Fokker–Planck operator. Comtet and collaborators study continuum limits and representation-theoretic transfer operators. Radial reweighting of scatter matrices is established in robust PCA. Raymaekers and Rousseeuw give results on the eigenstructure of such matrices under distributional assumptions. [Schulz-Baldes](https://arxiv.org/abs/math-ph/0607026) · [Comtet, Luck, Texier and Tourigny](https://arxiv.org/abs/1208.6430) · [Comtet, Texier and Tourigny](https://arxiv.org/abs/1911.00117) · [Raymaekers and Rousseeuw](https://arxiv.org/abs/1805.01417)

The candidate contributions here are the exact finite-step stationary orientation for shell-dependent angular anisotropy, the prescribed reversals, and the matched-moment displacement and transient laws. The lag-one test and the fixed-radius counterexample delimit what one can infer from a stationary histogram or a reweighted covariance. Targeted searches across online PCA, normalized Hebbian learning, random projective products, angular stationary measures and radial scatter did not locate these specific statements. Publication priority remains unverified. The proofs apply to the update displayed above. The unnormalized biological Oja rule, decreasing steps and general neural-network losses require separate analysis.

## Appendix A. Proof of the stationary orientation theorem

**Exact projective map.** Put $u=e^{2i\theta}$ and $v=e^{2i\phi}$. In complex notation the unnormalized update on $w=e^{i\theta}$ is $(1+tS)w+tS v\bar w$. Dividing this expression by its conjugate gives

$$
u'=\frac{u+qv}{1+q\bar v u},\qquad q=\frac{tS}{1+tS}.
$$

For every sample this is an automorphism of the unit disk acting on its boundary. If $u$ is initially uniform, the mean-value property applied to the $n$th power of this map gives $\mathbb E[(u')^n\mid q,v]=(qv)^n$. In the one-harmonic model $\mathbb E[v\mid S]=b_S/2$ and $\mathbb E[v^n\mid S]=0$ for $n\ge2$. Hence uniform measure remains uniform exactly when $\mathbb E[q b_S]=0$.

**Existence, uniqueness and convergence.** At any fixed positive radius the displacement of $\arg u$ is $2\arg(1+q e^{i(\arg v-\arg u)})$. Its derivative with respect to the relative angle at zero is $2q/(1+q)>0$. The sample angular density is bounded below, so the transition kernel dominates a positive constant times Lebesgue measure on an arc of fixed width around every starting point. A finite convolution power of this arc kernel has continuous, strictly positive density on the circle. Compactness gives a uniform positive lower bound. This minorization implies uniqueness of the invariant probability and geometric convergence in total variation at each fixed $\eta$. The constants can depend on $\eta$.

**Moment recurrence.** Let $M_n=\mathbb E_{\pi_\eta}u^n$, $M_0=1$. For $n\ge1$ define the real Taylor coefficients

$$
c_{n,k}(q)=[z^k]\left(\frac{z+q}{1+qz}\right)^n,\quad
d_n=1-\mathbb E[c_{n,n}(q)],\quad
a_n=\tfrac12\mathbb E[b_S c_{n,n-1}(q)] .
$$

Each coefficient has magnitude at most one by its boundary integral. For $q>0$, $c_{n,n}(q)<1$ because the phase of the boundary integrand is nonconstant. Thus $d_n>0$. To relate two coefficients, let $g_q$ be the increasing lift of the boundary angle map for $v=1$. In the integral of $\exp(i n g_q(\alpha)-i k\alpha)$, integration of the derivative over one period replaces the factor $k$ by $n g'_q(\alpha)$. Change variable to $g_q(\alpha)$ and use $g_q^{-1}=g_{-q}$ modulo $2\pi$. This proves, for $n,k\ge1$,

$$
k c_{n,k}(q)=n c_{k,n}(-q)
             =n(-1)^{n-k}c_{k,n}(q).
$$

The coefficient of $u^k$ in the conditional expectation of $(u')^n$ is $\mathbb E[c_{n,k}(q)v^{n-k}]$. Only $k=n-1,n,n+1$ survive. In particular, the stationary equations are

$$
d_n M_n=a_n M_{n-1}-\frac{n}{n+1}\overline{a_{n+1}}M_{n+1}.
\tag{1}
$$

**Positivity.** Choose $\chi_0=0$ and $\chi_n-\chi_{n-1}=\arg a_n$, choosing zero phase for a vanishing coefficient. Then $Y_n=e^{-i\chi_n}M_n$ solves (1) with all $a_n$ replaced by $|a_n|$. For either the real or imaginary part $y_n$ of $Y_n$, multiply the $n$th equation by $y_n/n$ and sum from $k$ through $N$. The interior terms cancel. The final boundary term has magnitude at most $1/(N+1)$, since the moments and couplings are bounded. Therefore

$$
\sum_{n=k}^\infty d_n\,y_n^2/n=|a_k|\,y_{k-1}y_k/k .
\tag{2}
$$

The imaginary part has $y_0=0$ and hence vanishes identically. For the real part, $y_0=1$. If $a_1=0$, all nonconstant moments vanish. If $a_1\ne0$, (2) gives $y_1>0$, since $y_1=0$ would force all higher moments to vanish and violate (1) at $n=1$. Thus $M_1$ is a positive real multiple of $a_1=\mathbb E[q b_S]/2=t\,G(C_\eta)$. For the stationary scatter, $G(\mathbb E_{\pi_\eta}ww^\top)=M_1$. This proves the theorem, including the orientation for complex $b_S$.

**Magnitude bounds.** If $a_1\ne0$, (1) and (2) at $k=2$ yield

$$
\frac{|a_1|}{d_1+|a_2|^2/(2d_2)}
\ \le\ |M_1|\ \le\ \frac{|a_1|}{d_1},\qquad
d_1=\mathbb E q^2,\quad d_2=\mathbb E[4q^2-3q^4].
\tag{3}
$$

Indeed the tail has $0\le |a_2|y_2/y_1\le |a_2|^2/d_2$. Repeating the elimination gives effective diagonals $H_n=|a_n|y_{n-1}/y_n$ obeying

$$
H_n=d_n+\frac{n|a_{n+1}|^2}{(n+1)H_{n+1}},\qquad H_n\ge d_n .
$$

A zero coupling disconnects its tail and terminates the fraction. At finite depth $N$, start with $d_N\le H_N\le d_N+N|a_{N+1}|^2/((N+1)d_{N+1})$ and propagate both bounds backward. For rational real inputs this encloses $M_1$ in exact rational arithmetic. It avoids assuming that a truncation has converged.

**A mechanism control.** In a bounded one-harmonic model one can undo the radial saturation. Choose $0<c<1/\max S$ and replace the step by $2c/(1-cS)$ on that sample. This gives $q=cS$, so the stationary and population eigenlines coincide for every such law, and a population tie has an exactly uniform stationary law. Conversely, uniformity at every population tie on every two-radius mixture requires $q(s_1)/s_1=q(s_2)/s_2$ by choosing opposite angular coefficients that cancel in the covariance. This characterizes the radial step correction up to $c$ within this class.

## Appendix B. Uniformity and time reversal

At a uniform point with real $b_S$, integrate two cosines against one transition. Orthogonality and (1)'s transition coefficients give, for $n\ge2$,

$$
\begin{aligned}
J_{n-1,n}
&=\mathbb E[\cos((n-1)\alpha_0)\cos(n\alpha_1)
           -\cos(n\alpha_0)\cos((n-1)\alpha_1)]\\
&=\frac{2n-1}{2n} a_n .
\end{aligned}
$$

In particular $J=3a_2/4$ with $a_2=\mathbb E[b_S q(1-q^2)]$. If all these tests vanish up to $n=r$ at a uniform point, then $a_1=\cdots=a_r=0$. The polynomials $c_{n,n-1}$ have only odd powers and have degree $2n-1$ with leading coefficient $(-1)^{n-1}\binom{2n-2}{n-1}$. They span $q,q^3,\ldots,q^{2r-1}$. The $r$ resulting equations are a Vandermonde system in the distinct $q_i^2$ with unknowns $p_i b_i q_i$. Each $b_i$ must vanish. Conversely, when every $b_i=0$, the angle kernel is a convolution with a symmetric increment distribution and satisfies detailed balance with uniform measure.

## Appendix C. Moment matching and finite observation times

The signed binomial sum of $S^j=(1+K)^j$ vanishes for $j<m$ by the $m$th finite-difference identity. A Cartesian monomial of total degree $2j$ has radial factor $S^j$, and its conditional angular mean is affine over the reals in $b_S$. Every odd-degree mean vanishes by antipodal symmetry. This proves the stated tensor matching. At degree $2m$, the real part of $(x_1+i x_2)^2 S^{m-1}$ detects the alternating term.

Using $q=1-1/(1+tS)$ and expanding the partial fractions of the product gives

$$
\mathbb E[(-1)^K q]=
-\frac{m!}{2^m}\frac{t^m}{\prod_{j=0}^m(1+t(1+j))}.
$$

Solving $2a_1=h\mathbb E q+\sigma\rho\mathbb E[(-1)^K q]=0$ gives $h_*$. For $h=t^{m-1}z$, each fixed $a_n=O(t^m)$. This follows by expanding $c_{n,n-1}(q(tS))$ in $tS$, which has no constant term, and canceling the first $m-1$ powers in the alternating sum. Also $d_n=n^2t^2\mathbb E[S^2]+O(t^3)$ from $c_{n,n}=1-n^2 q^2+O(q^4)$. Substitution into (3), with the exact phase from Appendix A, proves the limit $H$. These are limits with fixed $m,\rho,z$.

Let $M_{n,j}=\mathbb E[u_j^n]$. Equation (1) before imposing stationarity reads

$$
M_{n,j+1}=(1-d_n)M_{n,j}+a_n M_{n-1,j}
-\frac{n}{n+1}\bar a_{n+1} M_{n+1,j}.
$$

For small $t$, $0<d_1<d_2<1$. Since every moment has modulus at most one,

$$
|M_{2,j}|\le (1-d_2)^j |M_{2,0}|+B,\qquad
B=\frac{|a_2|+2|a_3|/3}{d_2}=O(t^{m-2}).
$$

Let $v_0=1-d_1$ and $p=a_1/d_1$. Iterating the first-moment recurrence gives

$$
M_{1,j}=p+(M_{1,0}-p)v_0^j+R_j,\qquad
|R_j|\le C |M_{2,0}|v_0^j+E ,
$$

$$
C=\frac{|a_2|}{2(d_2-d_1)}=O(t^{m-2}),\qquad
E=\frac{|a_2|B}{2d_1}=O(t^{2m-4}).
\tag{4}
$$

Here the geometric convolution of $v_0$ and $1-d_2$ is at most $v_0^j/(d_2-d_1)$. For uniform initialization both initial moments vanish. Dividing (4) by $t^{m-2}$ gives the stated time profile. For $w_0=e_1$ both initial moments equal one. With real $H<0$, the upper and lower envelopes $p\pm E+(1-p\pm C)v_0^j$ are decreasing for small $t$. At $d_1 j=(m-2)\log(1/t)+y+o(1)$ both scaled envelopes tend to $H+e^{-y}$. Their crossings squeeze the first nonpositive mean to the claimed asymptotic. For the tabulated integer bounds, exact rational inequalities with outward-rounded powers verify the signs of the two envelopes. The small-step formula alone was not used to assign integer crossings.

## Appendix D. Persistence under three-dimensional noise

Let $P$ denote the kernel for samples supported in the plane and $K$ the kernel for a uniform-ball sample. Under $P$, the normalized planar projection follows the two-dimensional chain exactly. For any initial line with a nonzero planar component, put $R=|w_3|/\|(w_1,w_2)\|$ and let $v$ be its planar unit direction. One step divides $R$ by $\|(I+\eta xx^\top)v\|$. The conditional expectation of the reciprocal is strictly less than one for each $v$. It is continuous on a compact circle, so its maximum $\gamma$ is strictly less than one. Therefore $\mathbb E R_j\le R_0\gamma^j$. Together with planar mixing this gives convergence of $P^j f$ to the planar stationary mean for continuous $f$, uniformly on sets bounded away from the normal line $e_3$.

The kernel $K$ gives zero mass to $e_3$ from every starting line. The set of ball points mapping a given line to $e_3$ lies in the zero set of a nontrivial polynomial and has volume zero. The claim remains true starting at $e_3$, where generic samples tilt the line. Moreover $\sup_w K(w,B_r(e_3))\to0$ as $r\downarrow0$. Otherwise choose a converging sequence of starting lines and use continuity of the update and dominated convergence. It follows that $KP^j f$ converges to the planar mean uniformly over all starting lines.

For $\epsilon>0$ the kernel $(1-\epsilon)P+\epsilon K$ has a unique stationary law. To see the minorization, at any starting unit vector $w$ take ball samples near $a w$ for $a$ in a fixed positive interval inside the ball. Varying their two transverse coordinates gives a nonsingular derivative onto the tangent plane. Rotation invariance yields a uniform lower density on a small projective neighborhood of every $w$. Finitely many such steps give a global minorization on the compact connected projective plane. The component $\epsilon K$ gives the same property after adding jitter to the planar samples.

At zero jitter, expanding the stationarity equation according to the time of the most recent ball sample gives

$$
\nu_{\epsilon,0} f=\sum_{j\ge0}\epsilon(1-\epsilon)^j
                    \nu_{\epsilon,0} K P^j f .
$$

Uniform convergence of $KP^j f$ makes the right side tend to the planar stationary mean as $\epsilon\downarrow0$. At fixed $\epsilon>0$, the jittered kernels converge uniformly on each continuous test function to the zero-jitter kernel by continuity on compact sets. Every weak limit of their invariant laws is therefore stationary for the zero-jitter kernel and equals its unique invariant law. This proves $\lim_{\epsilon\downarrow0}\lim_{\delta\downarrow0}\nu_{\epsilon,\delta}=\pi_\eta$ embedded in the equator. Applying the result to the continuous contrast $w_1^2-w_2^2$ proves strict sign persistence. Moment matching survives by expanding each polynomial after adding an independent common noise law and then taking the same mixture.

## Appendix E. A certificate outside the one-harmonic family

For a constant $q$ and symmetric doubled-angle law, write $m_\ell=\mathbb E[v^\ell]=m_{-\ell}\in\mathbb R$. The coefficient of $\cos(k\alpha)$ in $P\cos(n\alpha)$ is $T_{nk}=c_{n,k}(q)m_{n-k}$ for $k\ge0$. When the sample density has finite Fourier degree $L$, $T_{nk}=0$ for $|n-k|>L$. To bound the stationary mean of $g=\cos\alpha$, take a test polynomial $f=\sum_{n=1}^N x_n\cos(n\alpha)$ and solve

$$
\sum_{n=1}^N x_n(\mathbf 1_{n=k}-T_{nk})=\mathbf 1_{k=1},
\qquad 1\le k\le N .
$$

Then $g+Pf-f$ has constant coefficient $c_0=\sum x_n T_{n0}$ and only modes $N<k\le N+L$ remaining. In stationarity, $\mathbb E[g]=\mathbb E[g+Pf-f]$, hence

$$
|D_\eta-c_0|\le \sum_{k=N+1}^{N+L}\left|\sum_{n=1}^N x_n T_{nk}\right|.
$$

Use $q=1/2$, $m_0=1$, $m_{\pm3}=m_{\pm4}=1/5$ and all other $m_\ell=0$. Depth 8 leaves the sign unresolved. Depth 12 gives a strictly negative interval, and depth 24 narrows its width to $2.88\times10^{-11}$. All solves and residuals use rational numbers. The same certificate for the opposite sign is also recorded.

There is a direct explanation for the interaction. Replace both cosine amplitudes by $\xi$ and keep $q$ fixed. For each fixed $n$, the stationary equations give $M_n=O(\xi)$ for $n\ge1$, since $d_n>0$ and every coupling to another mode is $O(\xi)$. Thus $M_4=\xi q^4/(2d_4)+O(\xi^2)$ and $M_5=O(\xi^2)$. The first-moment equation reads

$$
q^2 M_1=(1-q^2)(\xi/2)(-q^3 M_4+q^4 M_5),
$$

giving $M_1=-\xi^2(1-q^2)q^5/(4d_4)+O(\xi^3)$. Either angular harmonic by itself gives zero first moment by rotational symmetry. Their combination feeds the stationary fourth harmonic back into the first.

## Computational record

The stationary bounds were calculated with rational arithmetic. An independent quadrature implemented the normalized Cartesian vector update directly, using up to 512 nodes per angle. For the noncoaxial check the two shell coefficients were $-0.8+0.1i$ and $0.3+0.2i$, with the same radii and masses as the two-radius example and $\eta=0.1$. The population angle was $43.545^\circ$, the predicted stationary angle $69.425^\circ$, and the quadrature gave $69.425^\circ$. The largest tested discrepancy in a one-step Fourier coefficient was below $10^{-12}$.

Each of the nine planar Monte Carlo cases used 4,096 independent paths with 4,096 measured updates per path. Uniform points used uniform initialization. Other runs split initial states between the two coordinate axes and discarded $\max(100,\lceil24/d_1\rceil)$ updates. Each of the five three-dimensional cases used 4,096 paths, 1,024 discarded updates and 3,072 measured updates per path. Half started at the normal line. Standard errors are across independent path averages and incorporate within-path temporal correlation. Seeds, initialization comparisons, measured covariance gaps, stationary bounds and runtimes are retained in the results tables. The first-moment transfer calculation, the test-polynomial bound and the direct simulations use different verification routes.

The workspace handoff contains exact commands for rebuilding the data and figure, the search scope and the remaining priority question. [Replication and handoff](HANDOFF.md)
