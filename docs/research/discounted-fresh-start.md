---
title: "Infinite discount and the truncation error"
lang: en
---

Consider a single lane with a fresh boot and no later reboots.
The logits $\theta$ stay fixed, and the source window is drawn
independently of them. Let $r_t^0$ be its reward, with $|r_t^0|\leq R$.
Let $z_t^0$ sum the log-probability scores at tick $t$, including the
initial-state draws at boot, and let $e_t^0=\sum_{s=0}^t z_s^0$
be the prefix score. With at most $D$ Bernoulli draws per tick,
$\|e_t^0\|\leq D(t+1)$.

# Weighted prefix score

For $0\leq\delta<1$, define the fresh-start objective
$J_\delta(\theta)=\sum_{t\geq0}\delta^t\mathbb E_\theta[r_t^0]$.
Each reward weights every score in its prefix by the same
$\delta^t$. This gives the weighted trace

$$
\begin{aligned}
q_{-1} &= 0,\\
q_t &= \delta^t e_t^0
     = \delta q_{t-1}+\delta^t z_t^0.
\end{aligned}
$$

Here $\delta^0=1$, including at $\delta=0$. For example,
$q_2=\delta^2(z_0^0+z_1^0+z_2^0)$. Decaying the raw trace and
then discounting the reward would apply an extra factor of
$\delta^2$ to $z_0^0$.

# Smoothness and the gradient

For a fixed prefix with probability $P$,
$\nabla_\theta P=P e_t^0$. Differentiating again gives

$$
\nabla_\theta^2 P
  = P\left(e_t^0(e_t^0)^{\mathsf T}+\nabla_\theta e_t^0\right).
$$

The score outer product has operator norm $\|e_t^0\|^2$. Each
draw's score derivative has operator norm $p_j(1-p_j)\leq1/4$,
where $p_j$ is its Bernoulli probability. Thus
$\|\nabla_\theta e_t^0\|_{\mathrm{op}}\leq D(t+1)/4$.
Multiplying by the bounded reward and averaging over prefixes
gives the uniform bounds

$$
\begin{aligned}
\|\nabla_\theta\mathbb E_\theta[r_t^0]\| &\leq RD(t+1),\\
\|\nabla_\theta^2\mathbb E_\theta[r_t^0]\|_{\mathrm{op}}
  &\leq R\bigl(D^2(t+1)^2+D(t+1)/4\bigr).
\end{aligned}
$$

Both bounds are summable after multiplication by $\delta^t$.
Consequently $J_\delta$ has a Lipschitz gradient and can be
differentiated term by term:

$$
\nabla_\theta J_\delta
  = \sum_{t\geq0}\delta^t\mathbb E_\theta[r_t^0 e_t^0]
  = \mathbb E_\theta\!\left[\sum_{t\geq0}r_t^0 q_t\right].
$$

# Truncation and random horizons

For $J_{\delta,H}$, retain the first $H$ ticks of this same
fresh-start rollout. Write $t=H+k$ in the omitted tail and sum
the geometric series and its derivative:

$$
\begin{aligned}
\|\nabla J_\delta-\nabla J_{\delta,H}\|
  &\leq RD\sum_{t=H}^{\infty}(t+1)\delta^t\\
  &= RD\,\delta^H
    \left(\frac{H+1}{1-\delta}+\frac{\delta}{(1-\delta)^2}\right).
\end{aligned}
$$

![The analytic truncation bound divided by $RD$. A larger discount $\delta$ requires retaining more ticks for the same bound.](figures/fresh-start-tail-bound.svg)

This bound applies to truncation from a fresh start. The error
from conditioning on carried state is a different quantity; see
the [two-block example](../report.md#why-the-streaming-update-needs-additional-assumptions).

An unbiased alternative draws an independent horizon $U$ with
$\Pr(U=t)=(1-\delta)\delta^t$ and returns the reward at that tick
times its ordinary prefix score, divided by $1-\delta$:

$$
\mathbb E_\theta\!\left[\frac{r_U^0 e_U^0}{1-\delta}\right]
  = \sum_{t\geq0}\delta^t\mathbb E_\theta[r_t^0 e_t^0]
  = \nabla_\theta J_\delta .
$$

Its norm is at most $RD(U+1)/(1-\delta)$, which has a finite second
moment. A fixed cutoff gives predictable work; a random horizon
trades that for an unbiased estimate.
