---
title: "When a decaying trace gives the same expectation"
lang: en
---

At fixed logits, let $r_t$ be the reward at tick $t$ and let $z_t$
sum that tick's log-probability scores. Assume the joint process
$(r_t,z_t)$ is stationary and both terms are bounded. For a
discount $0\leq\delta<1$, when can an exponentially decaying
trace of past scores replace a discounted sum of future rewards?

For each lag $k$, shift the pair $(z_t,r_{t+k})$ back by $k$
ticks to obtain $\mathbb E[z_t r_{t+k}]=\mathbb E[r_t z_{t-k}]$.
The bounded terms and geometric weights permit summing inside the
expectations:

$$
\mathbb E\!\left[z_t\sum_{k\geq0}\delta^k r_{t+k}\right]
  = \mathbb E\!\left[r_t\sum_{k\geq0}\delta^k z_{t-k}\right].
$$

![Shifting both terms back by $k$ turns a future reward paired with the current score into a current reward paired with a past score. Stationarity preserves the pair's law.](figures/stationary-trace-shift.svg)

The past score weights sum to $1/(1-\delta)$, so a normalized
exponential average multiplies the score sum by $1-\delta$.
The identity concerns expected per-decision terms under stationarity.
The [fresh-start objective](discounted-fresh-start.md) still uses
the tick weights $\delta^t$; the stationary identity alone gives
no undiscounted reward gradient.
