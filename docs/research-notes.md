---
title: "RRT Research Notes"
subtitle: "Long-horizon credit and model extensions"
lang: en
numbersections: true
abstract: |
  These notes derive score estimators for whole reboot cycles and
  discounted fresh-start rollouts. They also examine variance reduction,
  logit regularization, and proposed extensions to the readout, rollout
  policy, and state width.
---

# Scope and notation

The [RRT report](report.md) derives the estimator used by the online
trainer. It gives credit for a buffered block conditional on the state
at block entry. When a lane carries state between blocks, later rewards
can depend on earlier draws whose scores have already been cleared.
The single-lane objectives below keep those scores from boot onward and
assume a fixed cap $K$ on matrix updates per byte. The later sections
return to the joint block objective or describe model proposals.

Let $\theta$ be the fixed logit vector during a rollout. A coefficient
bit $X$ drawn at probability $p_j=\sigma(\theta_j)$ contributes score
$X-p_j$ to coordinate $j$. Let $z_t$ sum the scores of the draws used
at tick $t$, including the initial-state draws at boot, and let
$e_t=\sum_{s=0}^t z_s$ be the prefix score. The reward $r_t$ obeys
$|r_t|\leq R$, and there are at most $D=8(5N+KN^2)$ draws per tick
at width $N$. Thus $\|e_t\|\leq D(t+1)$ in Euclidean norm. Source
windows are sampled from a fixed distribution independent of $\theta$.

# Credit beyond optimizer blocks

## Exact whole-reboot-cycle credit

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
polynomial grows. The derivative bounds in the next section justify
differentiation through the cycle-length average. With fresh,
independently sampled windows and reboot coins at each update, the
estimator meets the unbiasedness and second-moment assumptions of
the report's [stochastic ascent theorem](report.md#a-sufficient-convergence-theorem).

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

For independent identically distributed cycles at $\gamma=1$,
the strong law gives the long-run reward per tick as the ratio of
expected cycle reward to expected length. The tail-sum formula gives
$\mathbb E[T]=\sum_{t\geq0}(1-\rho)^t=1/\rho$, so that ratio is
$\rho J_{\mathrm{cyc}}$. Averaging each cycle's own reward-to-length
ratio generally differs because it gives short and long cycles equal
weight.

## Infinite discount and the truncation error

Use a fresh boot with no later reboots and fix any $0\leq\delta<1$.
Let $z_t^0$ and $e_t^0$ be this rollout's tick and prefix scores.
For $J_\delta(\theta)=\sum_{t\geq0}\delta^t\mathbb E_\theta[r_t^0]$,
each reward weights every score in its prefix by the same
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

For a fixed prefix with probability $P$,
$\nabla_\theta P=P e_t^0$. Differentiating again gives

$$
\nabla_\theta^2 P
  = P\left(e_t^0(e_t^0)^{\mathsf T}+\nabla_\theta e_t^0\right).
$$

The score outer product has operator norm $\|e_t^0\|^2$. Each
draw's score derivative has operator norm $p_j(1-p_j)\leq1/4$,
so $\|\nabla_\theta e_t^0\|_{\mathrm{op}}\leq D(t+1)/4$.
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

This bound applies to truncation from a fresh start. The error
from conditioning on carried state is a different quantity; see
the [two-block example](report.md#why-the-streaming-update-needs-additional-assumptions).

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

## When a decaying trace gives the same expectation

Suppose the joint reward and score process $(r_t,z_t)$ at fixed
logits is stationary. For each lag $k$, shift the pair
$(z_t,r_{t+k})$ back by $k$ ticks to obtain
$\mathbb E[z_t r_{t+k}]=\mathbb E[r_t z_{t-k}]$. The bounded
terms and geometric weights permit summing inside the expectations:

$$
\mathbb E\!\left[z_t\sum_{k\geq0}\delta^k r_{t+k}\right]
  = \mathbb E\!\left[r_t\sum_{k\geq0}\delta^k z_{t-k}\right].
$$

The past score weights sum to $1/(1-\delta)$, so a normalized
exponential average multiplies the score sum by $1-\delta$.
The identity concerns expected per-decision terms under stationarity.
The fresh-start objective still uses the weights $\delta^t$ above;
the stationary identity alone gives no undiscounted reward gradient.

# Variance and optimizer choices

## A variance-minimizing pre-block baseline

Return to the [joint block objective](report.md#proof-of-unbiasedness).
Condition on its pre-block context $\mathcal C$ throughout. Let $F$
be the discounted block return and $S_j$ coordinate $j$ of the
joint score. Subtracting a pre-block constant $a$ from $F$ leaves
the expected contribution unchanged because $\mathbb E[S_j]=0$.
Its variance therefore changes with its second moment:

$$
\mathbb E[((F-a)S_j)^2]
  = \mathbb E[F^2 S_j^2]-2a\mathbb E[F S_j^2]+a^2\mathbb E[S_j^2].
$$

If $\mathbb E[S_j^2]>0$, differentiating the quadratic gives the
unique minimizer

$$
b_j^\star=\frac{\mathbb E[F S_j^2]}{\mathbb E[S_j^2]}.
$$

If $\mathbb E[S_j^2]=0$, the contribution is zero almost surely.
This optimum is for one coordinate; the trainer uses a shared
baseline built from historical lane rewards. A peer's reward in
the current block can depend on the same shared deadline, so it
cannot in general be treated as a pre-block constant.

## Diminishing steps and logit regularization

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
The penalized objective is bounded above whenever $J$ is, its
gradient has Lipschitz constant at most $L+\mu$ when $J$ has
an $L$-Lipschitz gradient, and the regularized estimate has
bounded second moment on these iterates. The
[stochastic ascent theorem](report.md#a-sufficient-convergence-theorem)
then applies under its other assumptions. The penalty changes
the objective; a pre-block baseline changes the variance of the
estimate for a given objective. The pathwise bound here is stronger
than the second-moment bound established for whole cycles.

# Model and rollout extensions

## Exact conditional readout

For a stopped state $S$, bit $\ell$ of readout coefficient $v_i$
adds $d=2^\ell S_i\bmod256$ to the emitted byte when it is one.
Start with a point mass at zero and convolve the byte distribution
$q$ with each bit's two possible contributions:

$$
q_{\mathrm{new}}(y)=(1-p)q(y)+p\,q((y-d)\bmod256).
$$

Then $\sum_y q(y)r(y)$ gives the exact conditional immediate
reward, and differentiating it gives the corresponding readout
gradient. For example, take $S=(3,2)^{\mathsf T}$ with just
the low bits of two coefficients sampled at probabilities $1/4$
and $1/2$. The outputs $0,2,3,5$ have probabilities
$3/8,3/8,1/8,1/8$. Against target 5, their matching-bit
rewards are $6,5,6,8$, yielding an expected reward of $47/8$.
Setting the first bit to one instead of zero raises the conditional
mean from $11/2$ to $7$, so its logit derivative is
$(7-11/2)(3/16)=9/32$.

A proposed estimator would sample the state and average over the
readout for immediate reward. If feedback affects later states,
the return still depends on the realized feedback. Feeding back
its mean generally changes the process. Exact enumeration of the
full rollout would also need to account for the joint state and
stopping histories.

## Reward-conditioned adaptation and rollout reuse

The implemented recurrence can use past rewards through its byte
state while keeping logits fixed for the block. The outer estimator
can credit the resulting state changes through their effects on
later rewards in that block. One proposal is to let each lane adapt
selected readout logits after observing reward while the shared
parameters learn the starting logits. The score would then use the
conditional probabilities at each draw, including their dependence
on the starting logits through the adaptation rule.

[PPO-Clip](ppo-vs-reinforce.md) is a separate proposal for reusing
rollouts. It forms a joint likelihood ratio from the sum of the
per-draw log-likelihood differences. Its gradient agrees with
REINFORCE at the sampling logits for matched advantages and weights.
Later passes optimize the clipped surrogate. This would require
retaining actions or sufficient draw counts, and small changes to
individual bit probabilities can compound into a large joint ratio.

## Growing the state

A proposed checkpoint migration embeds the existing matrix as
the top-left block of $\operatorname{diag}(A,I)$ and extends the
injection columns and the readout and stopping rows by zero.
With coupled old draws, the original coordinates, halt time, and
output are preserved. New coordinates can then be connected
selectively. The [state-growth guide](state-growth.md) gives the
construction and checkpoint considerations.
