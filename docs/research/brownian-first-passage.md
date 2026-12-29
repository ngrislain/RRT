---
title: "Brownian first-passage times and stopped coordinates"
lang: en
---

For driftless Brownian motion, the first time a linear inequality
becomes true has a Lévy distribution. At that time the coordinate
that triggered the stop is at the threshold. The other coordinates,
if independent of the triggering direction, are Gaussian conditional
on the stopping time and jointly Cauchy without that conditioning.

# First crossing of a fixed level

Let $B$ be standard Brownian motion started at zero and let $a>0$.
Define the stopping time

$$
\tau_a=\inf\{t\geq 0:B_t\geq a\}.
$$

Continuity gives $B_{\tau_a}=a$ on a hit. Taking the infimum of the
times with $B_t>a$ gives the same time almost surely: Brownian motion
crosses above the level arbitrarily soon after reaching it.

![Three sampled pairs of Brownian coordinates at level $a=1$. Each pair stops together when its triggering coordinate reaches the threshold. The sample grid has step $0.05$; straight lines interpolate between samples and can miss crossings between grid points.](figures/brownian-sampled-trajectories.svg)

To find $\Pr(\tau_a\leq t)$, count the paths that reach $a$ by time $t$.
Reflect the part of each path after its first hit. By the
[reflection principle](https://ocw.mit.edu/courses/15-070j-advanced-stochastic-processes-fall-2013/aca1518a09539a09ddd37428ab0d0268_MIT15_070JF13_Lec7.pdf),
paths that hit $a$ and finish below it have the same probability as
paths that finish above it. The latter must already have hit $a$.
Thus, with $\Phi$ the standard normal CDF, for $t>0$,

$$
\Pr(\tau_a\leq t)
  =2\Pr(B_t\geq a)
  =2\left[1-\Phi\left(\frac{a}{\sqrt{t}}\right)\right],
\qquad
f_{\tau_a}(t)=\frac{a}{\sqrt{2\pi t^3}}\exp\left(-\frac{a^2}{2t}\right).
$$

Equivalently, $\tau_a\overset{d}{=}a^2/G^2$ for a standard normal $G$:
the event $a^2/G^2\leq t$ is $|G|\geq a/\sqrt{t}$.
The CDF tends to one, so the hit occurs almost surely. But
$\Pr(\tau_a>t)\sim \sqrt{2/\pi}\,a/\sqrt{t}$ as $t\to\infty$,
so the mean time is infinite.

![Analytic density and survival probability for the first crossing of $a=1$. The survival plot uses logarithmic axes and approaches a line of slope $-1/2$.](figures/brownian-first-passage-density.svg)

# The other coordinates

Write a standard $(m+1)$-dimensional Brownian motion as $(B_t,Y_t)$,
where $Y$ is an independent $m$-dimensional Brownian motion. Stop
using only $B$, at $\tau_a$. The entire process $Y$ is independent of
the clock $\tau_a$, so conditioning on $\tau_a=t$ simply evaluates
$Y$ at the fixed time $t$:

$$
Y_{\tau_a}\mid(\tau_a=t)\sim\mathcal N_m(0,tI_m).
$$

In particular $Y_{\tau_a}/\sqrt{\tau_a}$ is standard multivariate
normal and independent of $\tau_a$. The triggering coordinate behaves
differently: $B_{\tau_a}/\sqrt{\tau_a}=a/\sqrt{\tau_a}$ has the
half-normal law $|G|$.

Without conditioning, the variance $t$ is random. With independent
$Z\sim\mathcal N_m(0,I_m)$ and $G\sim\mathcal N(0,1)$,

$$
Y_{\tau_a}\overset{d}{=}\sqrt{\tau_a}\,Z
  \overset{d}{=}\frac{aZ}{|G|},
\qquad
f_{Y_{\tau_a}}(y)
  =\frac{\Gamma((m+1)/2)}{\pi^{(m+1)/2}}
    \frac{a}{(a^2+\|y\|^2)^{(m+1)/2}}.
$$

The density follows by mixing the conditional Gaussian with the
density of $\tau_a$. This is the multivariate Cauchy law (Student's
$t$ with one degree of freedom). Each coordinate is Cauchy with
location zero and scale $a$, so it has no finite mean or variance.
When $m>1$ the coordinates are
conditionally independent given $\tau_a$, but not independent
unconditionally: they share the same random scale.

![For $a=1$, one companion coordinate has normal density given a stop at $t=1$ or $t=4$. The unconditional Cauchy density decays more slowly in the tails.](figures/brownian-stopped-coordinate-density.svg)

# A linear inequality with correlated coordinates

Let $X$ start at $x_0$ with
$\operatorname{Cov}(X_s,X_t)=\min(s,t)\Sigma$. Set
$\tau=\inf\{t\geq0:u^{\mathsf T}X_t\geq b\}$ and assume the initial
gap $h=b-u^{\mathsf T}x_0$ and the variance rate
$\sigma^2=u^{\mathsf T}\Sigma u$ are positive. The projection
$N_t=u^{\mathsf T}(X_t-x_0)/\sigma$ is standard Brownian motion, so
the stopping time has the law of $\tau_a$ with $a=h/\sigma$.

Subtract from $X$ the component that is correlated with this
projection:

$$
X_t=x_0+\frac{\Sigma u}{\sigma}N_t+R_t,
\qquad
\operatorname{Cov}(R_s,R_t)=\min(s,t)C,
\qquad
C=\Sigma-\frac{\Sigma u u^{\mathsf T}\Sigma}{\sigma^2}.
$$

The Gaussian processes $R$ and $N$ are independent: their
cross-covariance is zero at every pair of times. At the stop
$N_\tau=a$, so the conditional and unconditional laws are

$$
\begin{aligned}
X_\tau\mid(\tau=t)&\sim\mathcal N_d(\mu_\ast,tC),
&\mu_\ast&=x_0+\frac{h}{\sigma^2}\Sigma u,\\
X_\tau&\overset{d}{=}\mu_\ast+\frac{a Z_C}{|G|},
&Z_C&\sim\mathcal N_d(0,C),\qquad Z_C\ \text{independent of }G.
\end{aligned}
$$

The full endpoint lies on $u^{\mathsf T}x=b$, so these laws are
singular in the ambient space; the Cauchy law describes the
coordinates along the hyperplane. For example, if two unit-variance
coordinates have correlation $\rho$ and the first hits $a$ from
zero, the second is $\mathcal N(\rho a,(1-\rho^2)t)$ given
$\tau=t$. Without conditioning it is Cauchy with location $\rho a$
and scale $a\sqrt{1-\rho^2}$ (a point mass if $|\rho|=1$).

# What depends on the inequality

These laws describe a fixed, one-sided linear boundary and
continuous observation. A general inequality does not have a
universal hitting-time law. For example, if stopping requires
$\|X_t\|\geq a$ from inside the ball, the endpoint lies on the
sphere even conditional on the time. The Gaussian argument above
works because the stopping event uses only one projection and
leaves an independent residual process.

For state-dependent noise, see [the readout of a stopped linear diffusion](stopped-linear-diffusion.md).
With one shared Brownian driver, a scalar trigger can fix the value
of that driver at the stop, leaving no independent companion noise.

For the [fixed-grid Gaussian score](gaussian-reinforce.md), the
Gaussian variables are the increments on the chosen grid. An
endpoint selected by a first crossing is a different random variable.
