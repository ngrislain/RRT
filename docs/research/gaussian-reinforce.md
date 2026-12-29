---
title: "REINFORCE for Gaussian draws"
lang: en
---

Let $X\sim\mathcal N(\mu,\Sigma)$ in $\mathbb R^d$, with positive
definite covariance $\Sigma$. For a bounded, measurable reward $r$,
the objective is

$$
J(\mu,\Sigma)=\mathbb E_{\mu,\Sigma}[r(X)].
$$

The reward is fixed once $X=x$ is given. The
[likelihood-ratio identity](../report.md#differentiating-an-expected-reward)
therefore differentiates the Gaussian density $p_{\mu,\Sigma}$ while
holding $x$ fixed:

$$
\nabla_{\mu,\Sigma}J
  =\mathbb E_{\mu,\Sigma}\big[
    (r(X)-b)\nabla_{\mu,\Sigma}\log p_{\mu,\Sigma}(X)\big].
$$

The Gaussian density and its local parameter derivatives are dominated
by an integrable Gaussian tail times a polynomial, so bounded $r$
suffices for differentiation under the integral. The baseline $b$ can
be any constant chosen before the draw: the score has mean zero.

The log density is, up to a parameter-independent constant,
$-\tfrac12\log\det\Sigma-\tfrac12(x-\mu)^{\mathsf T}\Sigma^{-1}(x-\mu)$.
Writing $v=\Sigma^{-1}(x-\mu)$, its derivatives are

$$
\nabla_\mu\log p_{\mu,\Sigma}(x)=v,\qquad
\nabla_\Sigma\log p_{\mu,\Sigma}(x)=\tfrac12(vv^{\mathsf T}-\Sigma^{-1}),
$$

where the covariance derivative uses the Frobenius inner product on
symmetric perturbations. At $\mu=0$ and $\Sigma=I_d$, the two
REINFORCE formulas use expectations over $X\sim\mathcal N(0,I_d)$:

$$
\begin{aligned}
\left.\nabla_\mu J\right|_{0,I_d}
  &=\mathbb E\big[(r(X)-b)X\big],\\
\left.\nabla_\Sigma J\right|_{0,I_d}
  &=\tfrac12\mathbb E\big[(r(X)-b)(XX^{\mathsf T}-I_d)\big].
\end{aligned}
$$

Average these products across independent draws to estimate the
gradients. If the covariance is diagonal and the parameters are the
log standard deviations $\alpha_i=\log\sigma_i$, the score for
$\alpha_i$ is $(X_i-\mu_i)^2/\sigma_i^2-1$.
If a parameter also enters $r$ at fixed $x$, the score term covers only
its effect through the sampling law.

# Example: a threshold reward

Fix a unit vector $u$ and use $r(x)=\mathbf 1_{\{u^{\mathsf T}x>1\}}$.
At covariance $I_d$, the expected reward is
$J(\mu,I_d)=\Phi(u^{\mathsf T}\mu-1)$, where $\Phi$ is the standard normal
distribution function. Its mean gradient at zero is $\varphi(1)u$,
with $\varphi$ the standard normal density. At $\mu=0$,
$Y=u^{\mathsf T}X$ is standard normal and $\mathbb E[X\mid Y]=uY$,
so REINFORCE gives

$$
\mathbb E[r(X)X]
  =u\,\mathbb E[Y\mathbf 1_{\{Y>1\}}]
  =u\int_1^\infty y\varphi(y)\,\mathrm dy
  =\varphi(1)u.
$$

![The shaded standard-normal tail is the probability of reward one at zero mean. The density $\varphi(1)$ at the threshold is the derivative along $u$.](figures/gaussian-threshold-reward.svg)

This handles the discontinuous reward without differentiating the
indicator. For a Brownian rollout on a fixed grid, a stopped reward can
similarly be a function of the vector of Gaussian increments, with the
score taken under that vector's sampling law. At a
[first-passage time](brownian-first-passage.md) $\tau$ for $W$ itself,
the normalized endpoint $W_\tau/\sqrt{\tau}$ is generally no longer
standard normal; the fixed-grid Gaussian score does not apply to that
endpoint.
