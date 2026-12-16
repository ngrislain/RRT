---
title: "Convergence of online REINFORCE in RRT"
lang: en
---

# What the current trainer guarantees

The [online trainer](../docs/training.md) gives an **unbiased gradient
of the expected reward within the current optimizer block, conditional on the
state it starts with**. Repeated independent estimates of that gradient
converge when the logits and sampling objective are held fixed.
Convergence of the logits is a separate result: below we prove
stationarity for stochastic gradient ascent with diminishing steps on
a fixed objective. The streaming setup with carried lane states and
constant-learning-rate Adam does not satisfy those assumptions in general.

From the repository root, run `make pdf` for `output/convergence.pdf`,
`make html` for `output/convergence.html`, or `make docs` for both.
Both builds require Pandoc; the PDF build also requires a LaTeX engine.
To generate a standalone LaTeX source file instead:

```sh
mkdir -p output
pandoc --from=markdown+tex_math_dollars --to=latex --standalone \
  docs/convergence.md -o output/convergence.tex
```

## The estimator and its objective

Consider a block with $H$ scored bytes and $B$ lanes. Fix the incoming
lane states, including the alive flags and feedback bytes, the observed
byte window, and the block's reboot flags. Denote this conditioning
information by $\mathcal C$. Bytes are supplied externally, the matrix
cap and reboot schedules are prescribed, and the logits $\theta$ stay
fixed during the block. The incoming states in $\mathcal C$ are treated
as constants, even when they were produced by earlier model draws.

Index ticks in the block by $t=0,\ldots,H-1$. For lane $i$, let
$\ell_{i,t}$ be the start of its current credit segment (the latest
reboot in the block, or tick $0$ if there has been none). Let $z_{i,t}$
be the sum of the log-likelihood scores of all active draws at tick $t$.
A Bernoulli draw $X$ with logit $\theta_j$ contributes
$X-\sigma(\theta_j)$ at coordinate $j$. The fresh $S_0$ draw at a reboot
is included. An idle lane has zero new score. With $0^0=1$, write

$$
e_{i,t}=\sum_{s=\ell_{i,t}}^t z_{i,s},
\qquad
w_{i,t}=\gamma^{t-\ell_{i,t}},
\qquad
0\leq\gamma\leq1.
$$

The current trainer passes $-\widehat g$ to the minimizing optimizer,
converting a reward gradient into a loss gradient. Its estimator and
objective are

$$
\begin{aligned}
\widehat g
  &=\frac{1}{BH}\sum_{i,t}w_{i,t}
      \bigl(r_{i,t}e_{i,t}-b_{i,t}z_{i,t}\bigr),\\
J_{\mathcal C}(\theta)
  &=\frac{1}{BH}\sum_{i,t}
      w_{i,t}\,\mathbb E_\theta[r_{i,t}\mid\mathcal C].
\end{aligned}
$$

Here $b_{i,t}$ is the lane's exponential average of immediate rewards,
formed before the current draw and updated only after scoring.
The objective is lane reward: matching bits on emission, a penalty on
timeout, and zero on idle ticks. It does not use ensemble Hamming loss.
See [`OnlineTrainer`](../src/rrt/online.py) for the implementation.

## Proof of unbiasedness

Given $\mathcal C$, the reward $r_{i,t}$ is determined by the draws
from $\ell_{i,t}$ through $t$ in lane $i$. A reboot replaces the previous
state and feedback with a fresh start. If the segment starts at a block
boundary without a reboot, its starting state is fixed by conditioning.
The probability of each possible draw history is the product of the
Bernoulli probabilities along that history. The decision to make another
matrix draw is determined by the draws already made; it adds no
likelihood factor. The finite matrix cap and block length give a finite
sum over histories. Differentiating that sum gives the
[likelihood-ratio identity][williams]

$$
\nabla_\theta\mathbb E_\theta[r_{i,t}\mid\mathcal C]
  =\mathbb E_\theta[r_{i,t}e_{i,t}\mid\mathcal C].
$$

Each bit score has mean zero conditioned on the history just before its
draw. The mask deciding whether that draw is active is known at that
point. Summing these conditional mean-zero increments within the tick
gives $\mathbb E_\theta[z_{i,t}\mid\mathcal F_{i,t}]=0$, where
$\mathcal F_{i,t}$ includes $\mathcal C$ and the history before the
tick's model draws. Thus
$\mathbb E_\theta[w_{i,t}b_{i,t}z_{i,t}\mid\mathcal C]=0$ and

$$
\mathbb E_\theta[\widehat g\mid\mathcal C]
  =\nabla J_{\mathcal C}(\theta).
$$

The same argument does not apply to subtracting $b_{i,t}e_{i,t}$:
the baseline can depend on outcomes of earlier draws in that trace.

# What converges with fixed logits

Let $R=\max(8,\text{timeout penalty})$ and let $D$ bound the number of
active Bernoulli bit draws per lane and tick. For width $N$ and matrix
cap at most $K$, one can take $D=8(5N+KN^2)$. In Euclidean norm,
$\|z_{i,t}\|\le D$, $\|e_{i,t}\|\le HD$, and $|b_{i,t}|\le R$:
the baseline starts at zero and is a convex average of bounded rewards.
Consequently $\|\widehat g\|\le RD(H+1)$.

For a fixed byte window and incoming context, independent lane
replicas have bounded contributions. Averaging $B$ such contributions
gives conditional mean-square error of order $1/B$ around their
conditional mean. With identically initialized independent replicas,
the strong law also gives almost-sure convergence to the gradient as
$B$ grows. Replicas sample model randomness; sharing one window does
not average away uncertainty about which text was sampled.

There is also a time-average statement for consecutive blocks. Write
$\mathcal F_n$ for the history at the start of block $n$ (including the
corpus if it is fixed in advance), and
$g_n=\mathbb E[\widehat g_n\mid\mathcal F_n]$. With uniform bounds
on block length and the cap, the differences $\widehat g_n-g_n$ are
bounded martingale differences. The martingale series
$\sum_{n\geq 0}(\widehat g_n-g_n)/(n+1)$ converges almost surely by
square summability, so Kronecker's lemma gives

$$
\frac{1}{m}\sum_{n=0}^{m-1}(\widehat g_n-g_n)
  \longrightarrow 0
  \qquad\text{almost surely}.
$$

Thus both averages converge to the same value **if the average of the
conditional gradients has a limit**. This controls sampling error;
it supplies neither that limit nor a fixed objective for the updates.

# When the parameter updates converge

## Why the streaming update needs additional assumptions

A lane state can depend on draws in a preceding block whose scores
have been cleared. For example, consider two ticks in different
blocks. On the first tick a draw $X\sim\operatorname{Bernoulli}(p)$
is stored in the state and earns zero. On the second tick the reward is
$X$ if there is no reboot, and zero otherwise; it does not depend
on any second-tick draws. The expected conditional block gradient
is zero on both ticks. Yet the derivative of the start-discounted
two-tick reward with respect to the logit is
$\gamma(1-\rho)p(1-p)$, where $\rho$ is the reboot probability on the
second tick. The missing credit persists in expectation.

The conditional block objective can also change with the corpus
position, the cap or reboot schedule, and the incoming state law.
Even with a fixed objective, the current Adam update uses momentum and
an adaptive scale, and its constant learning rate does not meet the
step-size conditions below. There is no general convergence guarantee
for Adam from unbiased gradient inputs alone; see the counterexample of
[Reddi, Kale and Kumar][adam]. Moreover, even exact ascent can lack a
finite stationary point in logit space: maximizing the reward of a
single Bernoulli bit with reward $X$ gives $J(\theta)=\sigma(\theta)$,
whose derivative is positive for every finite $\theta$.

## A sufficient convergence theorem

Use the current REINFORCE estimator with a sampler that targets one
fixed objective $J$. For example, independently sample a byte window
from a fixed distribution at each update, boot every lane at the
beginning of each window, and use the same window length and the same
within-window schedules. The sampling of fresh $S_0$ remains part of
the policy, and its score is included. Averaging the block identity
over the window and reboot flags gives
$\mathbb E[\widehat g_n\mid\mathcal F_n]=\nabla J(\theta_n)$.
Finite width, cap and horizon give both a bounded second moment and
a Lipschitz gradient: scores and their derivatives are uniformly
bounded on each of the finitely many draw histories.

More generally, assume $J$ is bounded above with an $L$-Lipschitz
gradient, the estimator is conditionally unbiased for $J$, and
$\mathbb E[\|\widehat g_n\|^2\mid\mathcal F_n]\le G^2$ uniformly.
Use stochastic gradient ascent with deterministic steps

$$
\theta_{n+1}=\theta_n+\eta_n\widehat g_n,\qquad
\eta_n>0,\qquad
\sum_n\eta_n=\infty,\qquad
\sum_n\eta_n^2<\infty.
$$

For example, $\eta_n=\eta_0/(n+1)^a$ with $1/2<a\leq1$ meets the
step-size conditions. Smoothness and conditional unbiasedness give

$$
\mathbb E[J(\theta_{n+1})\mid\mathcal F_n]
\geq J(\theta_n)+\eta_n\|\nabla J(\theta_n)\|^2
       -\frac{L G^2}{2}\eta_n^2.
$$

Apply [Robbins--Siegmund][rs] to $J_{\max}-J(\theta_n)$,
where $J_{\max}$ is a finite upper bound. It follows that $J(\theta_n)$
converges almost surely and
$\sum_n\eta_n\|\nabla J(\theta_n)\|^2<\infty$ almost surely.
Since $\sum_n\eta_n=\infty$, the gradient norm has limit inferior zero.

To obtain the full limit, let
$M_n=\sum_{k<n}\eta_k(\widehat g_k-\nabla J(\theta_k))$.
Its martingale differences have summable second moments, so $M_n$
converges almost surely. Also $\|\nabla J(\theta_n)\|\le G$ by the
second-moment bound. For $m>n$, this gives

$$
\|\nabla J(\theta_m)-\nabla J(\theta_n)\|
 \le LG\sum_{k=n}^{m-1}\eta_k+L\|M_m-M_n\|.
$$

For $LG>0$, any sufficiently late passage from gradient norm at least
$\varepsilon$ to below $\varepsilon/2$ therefore consumes step-size
mass at least $\varepsilon/(4LG)$ while the norm is at least
$\varepsilon/2$. Infinitely many disjoint passages would contradict the
finite gradient-square sum. When $LG=0$ the gradient on the iterates
is constant or zero. Thus $\|\nabla J(\theta_n)\|\to0$ almost surely.
Every finite accumulation point is stationary. If the iterates are
bounded and the stationary points in their compact closure are isolated,
the iterates converge to one of them: their successive distances tend
to zero, so they cannot move indefinitely between separated stationary
points without accumulating elsewhere. This gives stationarity,
with no claim of a global optimum or of lower ensemble loss.

# When to apply a partial gradient

**Accumulate as rewards arrive; update the sampling logits once per
block.** The current trainer only needs a running sum of gradient
contributions. It does not need to store the whole trajectory or wait
until the end to compute the sum. For plain gradient ascent, if every
contribution $u_k(\theta_n)$ is computed from the same frozen sampling
policy and the same recorded draws, the following two operations have
the same final result in exact arithmetic:

$$
\theta_n+\eta_n\sum_{k=1}^m u_k(\theta_n)
=\theta_n+\sum_{k=1}^m\eta_n u_k(\theta_n).
$$

Here $u_k$ includes its share of the block normalization. One can add
the increments into a separate parameter buffer as they arrive, as
long as sampling and score calculation continue to read the frozen
logits. One Adam step on the sum and many Adam steps on the pieces
are different algorithms: each partial step updates the moment
estimates, and the scale applied to the next piece depends on them.

**If later draws use partially updated logits, the block samples a
different policy.** For example, let two draws use the same logit and
give terminal reward $r=X_1X_2$. With probability $p$ on both draws,
the derivative is $2p^2(1-p)$. If the probability becomes $q$ before
the second draw, even with a deterministic change independent of
$X_1$, the local scores give

$$
\mathbb E\bigl[r((X_1-p)+(X_2-q))\bigr]
=pq\bigl((1-p)+(1-q)\bigr).
$$

The second expression is generally different. Using the score of
each draw under the probability actually sampled does not restore the
fixed-policy gradient. This also affects one logit sampled repeatedly
in RRT's matrix updates. Updating after every scored byte while
clearing the trace is instead a one-byte block objective; the
two-tick example above shows what delayed credit it can lose.

There is a sufficient small-step case for **additive** partial updates.
Suppose a block still credits the same rewards with the same weights
and trace boundaries, each bit score uses its actual sampling
probability, and the sampling logits never move more than
$\varepsilon_n$ in sup norm from the starting logits during block $n$.
Couple the two block rollouts using the same reboot flags and uniforms.
As long as the histories agree, the sigmoid's derivative bound of
$1/4$ makes the probability of a mismatch at the next bit at most
$\varepsilon_n/4$. There are at most $BHD$ bit draws. On matching
histories the rewards and baseline agree and the scores differ by at
most $\varepsilon_n/4$ per bit. On divergent histories the two
estimators are both bounded. Thus for fixed $B,H,D,R$, the conditional
mean of the resulting block estimate differs from the frozen-logit
gradient by $O(\varepsilon_n)$.

If the total size of the additive steps within a block is
$O(\eta_n)$, then $\varepsilon_n=O(\eta_n)$. Under the fixed-objective
and diminishing-step conditions of the theorem, the resulting drift
errors are $O(\eta_n^2)$ and summable. In the proof, they add a
summable term to the ascent inequality and a convergent drift series
to the martingale argument. Stationarity is therefore still obtained
in this case. This argument gives no such guarantee for repeated
constant-rate Adam steps, or for changing trace boundaries along with
the update timing. If the aim is to use the current block estimator,
the direct choice is to keep one frozen policy per block and apply the
optimizer to the complete sum.

# Alternative estimators and objectives

## 1. Exact summed or discounted returns within a block

On a single credit segment, index ticks locally from $0$ to $h-1$.
Compute returns backward using $G_h=0$ and $G_s=r_s+\gamma G_{s+1}$.
Then the forward score formula and the current reward-time formula
are identical **on each sampled history**:

$$
\sum_{s=0}^{h-1}\gamma^s(G_s-b_s)z_s
=\sum_{t=0}^{h-1}\gamma^t(r_t e_t-b_tz_t),
\qquad
e_t=\sum_{s=0}^t z_s.
$$

Indeed, each pair $s\leq t$ has weight $\gamma^s\gamma^{t-s}=\gamma^t$.
Use $\gamma=1$ for summed rewards and $0\leq\gamma<1$ for discounted
rewards. Rearranging the sum changes storage and when credit can be
computed; it cannot change the estimator's variance or fix credit
truncation at block boundaries.

## 2. Exact whole-reboot-cycle credit

At constant reboot probability $0<\rho\leq1$, start a lane with a boot
and keep the logits fixed until the next reboot. Adopt a fixed matrix
cap and a fixed, parameter-independent distribution of source windows
at boot. Treat timeout as an absorbing idle state within the cycle.
Let $T$ be the number of ticks up to, but excluding, the next boot.
The independent reboot coins give $\Pr(T>t)=(1-\rho)^t$. Define

$$
J_{\mathrm{cyc}}(\theta)=
  \mathbb E_\theta\!\left[\sum_{t=0}^{T-1}\gamma^t r_t\right].
$$

With $e_t=\sum_{s=0}^t z_s$, the complete-cycle sum
$\sum_{t=0}^{T-1}\gamma^t(r_te_t-b_tz_t)$ is unbiased for
$\nabla J_{\mathrm{cyc}}$. To see this, condition on $T$, apply the block
proof to the whole cycle, and average. The estimator is bounded in
norm by a quadratic in $T$, so its second moment is finite uniformly
in the logits. With independently sampled cycles at a fixed objective,
the ascent theorem applies in this setting too.

Write $r_t^0$ for the reward in the otherwise identical rollout with
reboots disabled after the first boot. Independence of the reboot coin
gives an equivalent infinite-horizon objective:

$$
J_{\mathrm{cyc}}(\theta)=\sum_{t=0}^{\infty}
          \delta^t\mathbb E_\theta[r_t^0],
\qquad
\delta=\gamma(1-\rho).
$$

Thus $\gamma=1$ gives an undiscounted sum within each cycle while
the reboot alone discounts distant rewards in expectation. For
independent, identically distributed cycles, the long-run mean reward
per byte at $\gamma=1$ is $\rho J_{\mathrm{cyc}}$, the ratio of expected
cycle reward to expected cycle length. Averaging each cycle's reward
*divided by its own length* generally targets a different objective.
Whole-cycle batching is a proposal: updating in the middle of a sampled
cycle with the same formula does not yield this gradient.

## 3. Infinite discount with a bounded truncation error

For any fixed-start objective
$J_\delta=\sum_{t\geq0}\delta^t\mathbb E_\theta[r_t^0]$ with
$0\leq\delta<1$, let $z_t^0$ be the score at tick $t$ of the rollout
without reboots. An exact streaming form uses the weighted trace

$$
q_{-1}=0,\qquad q_t=\delta q_{t-1}+\delta^t z_t^0,\qquad
\nabla J_\delta=\mathbb E_\theta\sum_{t\geq0}r_t^0 q_t.
$$

The absolute discount weights the reward once:
$q_t=\delta^t\sum_{s=0}^t z_s^0$. Decaying the **raw** scores while
also multiplying their reward by $\delta^t$ would discount older
scores a second time. The score bound gives
$\|\nabla\mathbb E_\theta[r_t^0]\|\le RD(t+1)$, and the second
derivative is bounded by a quadratic in $t+1$ because the log-likelihood
Hessian also grows at most linearly in the number of draws. These
bounds justify termwise differentiation twice for $\delta<1$ and
give the smoothness used in the cycle theorem.

For the same fresh-start objective truncated to $H$ ticks,
$J_{\delta,H}$, the gradient bias satisfies

$$
\|\nabla J_\delta-\nabla J_{\delta,H}\|
\le RD\sum_{t=H}^{\infty}(t+1)\delta^t
= RD\,\delta^H
   \left(\frac{H+1}{1-\delta}+\frac{\delta}{(1-\delta)^2}\right).
$$

This is a bound for stopping a **fresh-start rollout** early, rather
than for resetting traces while carrying state across optimizer
blocks. To obtain an unbiased random-length estimate, draw an
independent $U$ with $\Pr(U=t)=(1-\delta)\delta^t$ and return
$r_U^0\sum_{s=0}^U z_s^0/(1-\delta)$. This requires only a running
score sum and has finite second moment. How it trades off computation
and mean-square error against a deterministic cutoff depends on the
problem.

For a stationary stream at fixed logits, there is a different exact
identity for the **expected per-decision term**, for $\delta<1$:

$$
\mathbb E\!\left[z_t\sum_{k\geq0}\delta^k r_{t+k}\right]
 =\mathbb E\!\left[r_t\sum_{k\geq0}\delta^k z_{t-k}\right].
$$

Shift each pair by $k$ ticks using stationarity. This replaces a
future return with an exponentially weighted sum of past scores.
An ordinary normalized EWMA multiplies the sum by $1-\delta$.
This identity uses stationarity; it cannot replace the $\delta^t$
weight for a given start, and it does not establish a gradient of
undiscounted stationary reward.

## 4. Variance reduction that preserves the objective

**Leave-one-out lane baseline.** With independently sampled lanes
given $\mathcal C$ and $B>1$, define
$b_{i,t}^{\mathrm{peer}}=(B-1)^{-1}\sum_{k\ne i}r_{k,t}$.
The peer reward is independent of the entire current trace of lane
$i$ conditional on $\mathcal C$, and that trace has conditional mean
zero. Hence the contribution
$w_{i,t}(r_{i,t}-b_{i,t}^{\mathrm{peer}})e_{i,t}$ is unbiased for the same
gradient term. This permits centering the full trace. Including lane
$i$ in its own baseline invalidates the independence argument. Peer
noise and covariance across lane contributions matter, so variance
reduction is not universal.

**Per-logit baseline.** At a fixed tick, for one lane and logit $j$,
set $Y=w_t r_t e_{t,j}$ and $S=w_t z_{t,j}$. For a constant scalar
$b$, $\mathbb E[S]=0$, so minimizing $\operatorname{Var}(Y-bS)$ gives

$$
b_j^\star=\frac{\mathbb E[YS]}{\mathbb E[S^2]}
=\frac{\mathbb E[w_t^2 r_t e_{t,j}z_{t,j}]}
       {\mathbb E[w_t^2 z_{t,j}^2]}
\qquad \text{if }\mathbb E[S^2]>0.
$$

This follows by expanding $\mathbb E[(Y-bS)^2]$ as a quadratic in
$b$. For the return-at-draw form, the analogous ratio is
$\mathbb E[w_t^2 G_t z_{t,j}^2]/\mathbb E[w_t^2 z_{t,j}^2]$.
Two EWMAs can track the numerator and denominator per logit. Use the
ratio available before the current draw, with a fallback when the
denominator is zero; update the moments after observing the needed
reward or return. The decay sets the time scale of the variance
estimate. Matching it to $\gamma$ is unnecessary for unbiasedness.
This minimizes variance of one coordinate contribution for a fixed
sampling law, not necessarily of a whole correlated block.

## 5. Diminishing steps and logit regularization

The convergence theorem uses the same score estimator with a different
optimizer. If bounded logits are also needed, a candidate objective is
$J_\mu(\theta)=J(\theta)-\mu\|\theta\|^2/2$ for $\mu>0$. Its unbiased
ascent step uses $\widehat g_n-\mu\theta_n$. When
$\|\widehat g_n\|\le G$ on every sampled block and $\mu\eta_n\le1$,

$$
\|\theta_{n+1}\|\le (1-\mu\eta_n)\|\theta_n\|+\eta_n G
\le \max\bigl(\|\theta_n\|,G/\mu\bigr).
$$

The iterates are bounded, and the theorem applies to the regularized
objective. The penalty changes what is optimized; the baseline
alternatives above preserve the objective.

For a controlled comparison, keep the sampling objective fixed and
compare the current and peer baselines on identical windows and
reboot schedules. To test whether omitted long-range credit matters,
compare with complete cycles at the same $\rho$ and $\gamma$.
Measure lane reward and gradient variation alongside held-out ensemble
loss and coverage; only lane reward is optimized by these formulas.

# References

- R. J. Williams (1992), [Simple statistical gradient-following
  algorithms for connectionist reinforcement learning][williams].
- H. Robbins and D. Siegmund (1971), [A convergence theorem for non
  negative almost supermartingales and some applications][rs].
- S. J. Reddi, S. Kale and S. Kumar (2018),
  [On the convergence of Adam and beyond][adam].

[williams]: https://doi.org/10.1007/BF00992696
[rs]: https://doi.org/10.1016/B978-0-12-604550-5.50015-8
[adam]: https://openreview.net/forum?id=ryQu7f-RZ
