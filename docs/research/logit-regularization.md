---
title: "Diminishing steps and logit regularization"
lang: en
---

For a fixed objective $J$, suppose $\widehat g_n$ is a conditionally
unbiased estimate of its gradient with a pathwise bound
$\|\widehat g_n\|\leq G$. With penalty strength $\mu>0$, optimize
$J_\mu(\theta)=J(\theta)-\mu\|\theta\|^2/2$. The penalty
gradient is $-\mu\theta$ exactly, so the regularized stochastic
ascent step at step size $\eta_n$ is

$$
\theta_{n+1}
  = \theta_n+\eta_n(\widehat g_n-\mu\theta_n)
  = (1-\mu\eta_n)\theta_n+\eta_n\widehat g_n.
$$

When $\mu\eta_n\leq1$, taking norms bounds the next iterate
by a convex combination of $\|\theta_n\|$ and $G/\mu$.
Induction gives $\|\theta_n\|\leq\max(\|\theta_0\|,G/\mu)$.

![For constant $\mu\eta=1/4$, an upper bound starting at $3G/\mu$ contracts one quarter of its remaining distance to $G/\mu$ per step. The points are bounds, not measured iterates.](figures/regularized-logit-envelope.svg)

The penalized objective is bounded above whenever $J$ is, its
gradient has Lipschitz constant at most $L+\mu$ when $J$ has
an $L$-Lipschitz gradient, and the regularized estimate has
bounded second moment on these iterates. The
[stochastic ascent theorem](../report.md#a-sufficient-convergence-theorem)
then applies under its other assumptions. The penalty changes
the objective; a [pre-block baseline](pre-block-baseline.md) changes
the variance of the estimate for a given objective. The pathwise
bound here is stronger than the second-moment bound established
for [whole cycles](reboot-cycle-credit.md).
