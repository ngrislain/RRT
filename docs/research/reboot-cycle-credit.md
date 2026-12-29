---
title: "Exact whole-reboot-cycle credit"
lang: en
---

The [online estimator](../report.md#proof-of-unbiasedness) treats state
carried into a block as fixed. A whole-cycle estimator instead keeps
credit for the draws from boot onward. Consider one lane at fixed
logits $\theta$ with a fixed cap $K$ on matrix updates per byte.

Let $r_t$ be tick $t$'s reward. A coefficient bit $X$ drawn with
probability $p_j=\sigma(\theta_j)$ contributes $X-p_j$ to score
coordinate $j$. Let $z_t$ sum these scores for tick $t$, including the
initial-state draws at boot.
The prefix score is $e_t=\sum_{s=0}^t z_s$. Assume $|r_t|\leq R$ and
at most $D=8(5N+KN^2)$ draws per tick at state width $N$, so that
$\|e_t\|\leq D(t+1)$. Draw the source window independently of the
reboot coins and $\theta$.

# Cycle objective

Boot at tick zero and stop the rollout immediately before the next
boot. After tick zero, each tick independently reboots with probability
$0<\rho\leq1$. A timeout leaves the lane idle until the cycle ends.
The cycle length $T$ includes tick zero, and $\Pr(T>t)=(1-\rho)^t$.
For $0\leq\gamma\leq1$, define the expected discounted reward per cycle:

$$
J_{\mathrm{cyc}}(\theta)
  = \mathbb E_\theta\!\left[\sum_{t=0}^{T-1}\gamma^t r_t\right].
$$

Conditional on $T$ and the source window, the likelihood-ratio
identity applies to the sum. Scores of draws after tick $t$ have
zero mean given the reward prefix, so only $e_t$ is needed for
$r_t$. The same identity holds after averaging over the
parameter-independent length and source window:

$$
\nabla J_{\mathrm{cyc}}(\theta)
  = \mathbb E_\theta\!\left[\sum_{t=0}^{T-1}\gamma^t r_t e_t\right].
$$

The estimator's norm is at most $RD\,T(T+1)/2$. Its second moment
is finite because the geometric tail decays faster than any
polynomial grows. The
[discounted rollout bounds](discounted-fresh-start.md#smoothness-and-the-gradient)
justify differentiation through the cycle-length average. With fresh,
independently sampled windows and reboot coins at each update, the
estimator meets the unbiasedness and second-moment assumptions of
the report's [stochastic ascent theorem](../report.md#a-sufficient-convergence-theorem).

# Effective discount and reward per tick

Let $r_t^0$ be the reward in an otherwise identical rollout that
disables reboots after the first boot. While $T>t$, the two rewards
agree under shared coefficient draws. Since $T$ is independent of
the no-reboot rollout,

$$
\begin{aligned}
J_{\mathrm{cyc}}(\theta)
  &= \sum_{t\geq0}\gamma^t
     \mathbb E_\theta[\mathbf 1_{\{T>t\}}r_t^0]\\
  &= \sum_{t\geq0}\delta^t\mathbb E_\theta[r_t^0],
  \qquad \delta=\gamma(1-\rho).
\end{aligned}
$$

The absolute bound $R\sum_{t\geq0}(1-\rho)^t=R/\rho$ justifies
exchanging expectation and sum. At $\gamma=1$ and $\rho=1/4$, a
reward three ticks after boot has weight $(3/4)^3$ in expectation,
even though it has weight one whenever it occurs in a realized cycle.

![With $\rho=1/4$ the survival weights are $(3/4)^t$, so about 42% of cycles reach tick three. For $\gamma=1$ those weights are the effective discount.](figures/reboot-cycle-survival.svg)

For independent identically distributed cycles at $\gamma=1$,
the strong law gives the long-run reward per tick as the ratio of
expected cycle reward to expected length. The tail-sum formula gives
$\mathbb E[T]=\sum_{t\geq0}(1-\rho)^t=1/\rho$, so that ratio is
$\rho J_{\mathrm{cyc}}$. Averaging each cycle's own reward-to-length
ratio generally differs because it gives short and long cycles equal
weight.
