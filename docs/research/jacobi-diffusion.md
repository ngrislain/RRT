---
title: "Jacobi diffusion and Beta marginals"
lang: en
---

The **Jacobi diffusion** is a continuous, mean-reverting process on
$[0,1]$ with a Beta stationary law. In a common time normalization
it is also called the neutral Wright–Fisher diffusion with mutation.
If it starts in stationarity, its value at every fixed time has the
same Beta distribution. Those values are correlated, and starting
from a fixed point gives a different finite-time law.

# Dynamics and stationary law

For mean-reversion rate $\kappa>0$, target level $0<\theta<1$, and
noise scale $\sigma>0$, the Itô equation is

$$
dX_t=\kappa(\theta-X_t)\,dt
  +\sigma\sqrt{X_t(1-X_t)}\,dW_t.
$$

The drift pulls toward $\theta$. Noise is largest near $1/2$ and
vanishes at the endpoints, where the drift points inward. The
stationary law is $\operatorname{Beta}(\alpha,\beta)$ with

$$
\alpha=\frac{2\kappa\theta}{\sigma^2},
\qquad
\beta=\frac{2\kappa(1-\theta)}{\sigma^2}.
$$

To see why, write $b(x)=\kappa(\theta-x)$ and
$a(x)=\sigma^2x(1-x)$. The probability current of a stationary
density $\pi$ vanishes: $b\pi-(a\pi)'/2=0$. Hence, for $0<x<1$,

$$
\begin{aligned}
\frac{d}{dx}\log(a(x)\pi(x))
  &=\frac{2b(x)}{a(x)}
    =\frac{\alpha}{x}-\frac{\beta}{1-x},\\
\pi(x)&=\frac{x^{\alpha-1}(1-x)^{\beta-1}}
             {\mathrm B(\alpha,\beta)},
\qquad
\mathrm B(\alpha,\beta)=\int_0^1 z^{\alpha-1}(1-z)^{\beta-1}\,dz.
\end{aligned}
$$

For this diffusion with $\alpha,\beta>0$, the Beta law is invariant
and the distribution converges to it from a fixed interior start.
The [standard boundary classification][boundaries] says that $0$
is unreachable from the interior if $\alpha\geq1$. If $0<\alpha<1$,
$0$ can be hit, and the SDE leaves it instantaneously, with no
holding time or absorbing mass. At $1$ the corresponding criterion
uses $\beta$. Thus a stationary density that diverges near an endpoint
still has no point mass there.

![Three stationary densities of the Jacobi diffusion. The uniform law is flat, the Beta(2, 5) law favors small values, and the Beta(1/2, 1/2) density diverges near both endpoints.](figures/jacobi-beta-shapes.svg)

# Choosing the marginals and the time scale

Given target shapes $\alpha,\beta>0$, choose the rate $\kappa$
separately and set

$$
\theta=\frac{\alpha}{\alpha+\beta},
\qquad
\sigma^2=\frac{2\kappa}{\alpha+\beta}.
$$

For example, $\kappa=1$, $\theta=2/7$, and $\sigma^2=2/7$ give
$\operatorname{Beta}(2,5)$, with density $30x(1-x)^4$. Multiplying
$\kappa$ and $\sigma^2$ by the same factor speeds up the process
by that factor without changing the stationary marginals.

Taking expectations in the SDE gives

$$
\mathbb E[X_t\mid X_0=x]=\theta+(x-\theta)e^{-\kappa t}.
$$

In stationarity, this implies
$\operatorname{Corr}(X_s,X_{s+t})=e^{-\kappa t}$. The shapes
control the distribution of a single observation; $\kappa$
sets the rate at which dependence decays.

# The transition law

The name comes from the [Jacobi polynomial expansion][transition]
of the transition density. Let $\psi_n$ be the degree-$n$ shifted
Jacobi polynomial proportional to
$P_n^{(\beta-1,\alpha-1)}(2x-1)$, normalized to unit norm under
$\pi$, with $\psi_0=1$. For $t>0$ and $0<x,y<1$,

$$
p_t(x,y)=\pi(y)\sum_{n=0}^{\infty}
  e^{-\lambda_n t}\psi_n(x)\psi_n(y),
\qquad
\lambda_n=\frac{\sigma^2}{2}n(n+\alpha+\beta-1).
$$

The $n=0$ term is the stationary density. The first nonconstant
term represents the centered coordinate $x-\theta$ and decays
at rate $\lambda_1=\kappa$, matching the conditional mean.

# Stopping at a threshold

As with the [stopped linear diffusion](stopped-linear-diffusion.md),
a stationary law and a law sampled at a stopping time answer
different questions. Start at $X_0=x$ with $0<x<r<1$. For the
first passage $\tau_r=\inf\{t\geq0:X_t\geq r\}$, continuity pins
$X_{\tau_r}$ to $r$ on a hit. The random quantity is the time,
whose mean is

$$
\mathbb E_x[\tau_r]
  =\frac{2}{\sigma^2}\int_x^r
    \frac{\displaystyle\int_0^z w^{\alpha-1}(1-w)^{\beta-1}\,dw}
         {z^\alpha(1-z)^\beta}\,dz.
$$

The integral is the bounded, nonnegative solution of the backward
equation $\mathcal L m=-1$, where
$\mathcal L f=b f'+a f''/2$, with $m(r)=0$ and
$\lim_{x\downarrow0}x^\alpha(1-x)^\beta m'(x)=0$. Indeed,
multiplying that equation by $x^{\alpha-1}(1-x)^{\beta-1}$ makes
its left side $(\sigma^2/2)[x^\alpha(1-x)^\beta m'(x)]'$.
Itô's formula at $\tau_r\wedge t$ first bounds
$\mathbb E_x[\tau_r\wedge t]$ by $m(x)$, then gives equality in the
limit $t\to\infty$. In particular, the hit occurs almost surely.
For the uniform stationary law ($\alpha=\beta=1$), the mean
simplifies to $(2/\sigma^2)\log((1-x)/(1-r))$.

[boundaries]: https://arxiv.org/abs/2309.16271
[transition]: https://arxiv.org/abs/1003.4650
