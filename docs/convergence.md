---
title: "Convergence of online REINFORCE in RRT"
lang: en
---

# What the current trainer guarantees

RRT reads a byte, samples an internal computation, and predicts the next
byte. A training update must decide which sampled bits deserve credit for
the observed reward, including bits drawn several bytes earlier. This
note derives that update from the probability of a single bit, then asks
what converges when the update is repeated. The
[training guide](../docs/training.md) explains how to run it.

The result is an **unbiased estimator of the reward gradient within one
optimizer block, given the state and data that block starts with**.
Averaging independent estimates reduces sampling error. Convergence of
the **parameters** requires a separate argument: the theorem below uses
diminishing-step ascent on a fixed objective. It does not establish
convergence for streaming RRT with carried states and constant-rate Adam.

Run `make pdf` for `output/convergence.pdf`, `make html` for
`output/convergence.html`, or `make docs` for both. Both builds require
Pandoc; the PDF build also uses a LaTeX engine and `rsvg-convert` for the
figures. To inspect the LaTeX source with figure paths relative to `docs/`:

```sh
mkdir -p output
(cd docs && pandoc --from=markdown+tex_math_dollars --to=latex --standalone \
  convergence.md -o ../output/convergence.tex)
```

## Setup: bytes, lanes, and optimizer blocks

A block has $H\geq1$ **scored targets** and $H+1$ observed bytes
$x_0,\ldots,x_H$. On tick $t=0,\ldots,H-1$, each lane uses the observed
byte $x_t$ to forecast $x_{t+1}$. Only after forecasting does the trainer
score against $x_{t+1}$. That observed byte, rather than the forecast,
becomes the input on the next tick. This is *teacher forcing*.

Run $B\geq1$ copies of the [byte-state machine](../docs/architecture.md) in
parallel. Lane $i\in\{1,\ldots,B\}$ has its own state of $N$ bytes and
its own draws; all lanes see the same byte stream and use the same trainable
parameters. For one live lane on tick $t$, omit the lane index and let
$S^-$ be its state just before receiving $x_t$. The sampled columns $b,c$
inject the observed byte and the feedback byte $f$, respectively.
Feedback is zero by default; if enabled, it is the previous matching-bit
count in that lane, or zero on boot. Form the injected state $W_0$ and
then apply one freshly sampled matrix $A_k$ per inner update $k$:

$$
W_0=S^-+b x_t+c f,\qquad W_k=A_k W_{k-1}\quad(k\geq1).
$$

All state and coefficient arithmetic in this recurrence is modulo 256.
The sampled rows $u,v$ are held fixed for this tick, along with $b,c$.
Check $uW_k$ against the configured stop byte $\tau$, beginning with
$k=0$. At the first hit, keep $W_k$ as the new state and emit
$y_{i,t}=vW_k$. If no hit occurs through the matrix cap $K_t$, the lane
times out and stays idle until it reboots.

The reward $r_{i,t}$ is a real number used for training, distinct from the
feedback byte. On emission, XOR compares corresponding bits; its bit count
$d_H(y,x)=\operatorname{popcount}(y\oplus x)$ is the number of mismatches
between bytes $y$ and $x$. Subtract it from eight to count the matches:

$$
r_{i,t}=
\begin{cases}
8-d_H(y_{i,t},x_{t+1}) & \text{if the lane emits},\\
-\lambda & \text{if it times out on this tick},\\
0 & \text{if it is already idle},
\end{cases}
$$

where $\lambda>0$ is the timeout penalty. For example, forecasting
`0x40` against target `0x42` gives XOR `0x02`, one wrong bit, and reward
$8-1=7$. The next tick receives `0x42`. At evaluation time the ensemble
votes bit by bit among emitting lanes. Its Hamming loss is a separate
metric: training rewards the individual lanes.

![A forecast of 0x40 is scored against 0x42, and the observed 0x42 becomes the next training input.](training/figures/next-byte.svg)

Before each tick after the first stream tick, lane $i$ reboots if its
reboot flag $M_{i,t}$ is one. Flags are independent coins with
$\Pr(M_{i,t}=1)=\rho_t$, where $\rho_t$ is the prescribed reboot
probability. All lanes boot on the first tick of the stream. A boot
samples a fresh initial state $S_0$, clears the feedback, and makes the
lane live even if it was previously idle.

For the derivation, **freeze one block**. Write $\theta$ for the vector of
trainable logits, the real-valued parameters that set bit probabilities.
Keep $\theta$ constant until the end of the block. Fix the byte window,
incoming lane states (including alive flags, feedback bytes, and reward
baselines), and reboot flags. Call this information $\mathcal C$. The
cap and reboot schedules are externally prescribed. Conditioning on
$\mathcal C$ treats incoming states as constants even if earlier blocks
produced them. The remaining randomness is from the model draws,
sampled independently across lanes given this setup.

Let $\ell_{i,t}$ be the start of lane $i$'s current credit segment: the
most recent boot in this block through tick $t$, or $0$ if there has been
none. A reward depends on the draws since that start. A boot discards the
old state; at a block boundary we instead condition on the carried state.
For a discount $0\leq\gamma\leq1$, assign weight one at the segment start
and multiply by $\gamma$ through each following tick. Thus the reward's
weight is $w_{i,t}=\gamma^{t-\ell_{i,t}}$, with $0^0=1$. For example, at
$\gamma=1/2$, a segment starting at tick 2 has weights $1,1/2,1/4$ at
ticks 2, 3, and 4.

![Two lanes in a five-tick block. A boot at tick 2 in the first lane and tick 3 in the second starts a new credit segment and resets its discount age.](convergence/figures/credit-segments.svg)

## From a sampled bit to REINFORCE

### The score of a single draw

Let $j$ identify a bit position in one of the six sampled objects
$S_0,A,b,c,u,v$. A byte has eight bit positions; there are $N^2$ matrix
entries and $5N$ vector or row entries, giving $8(N^2+5N)$ logits. The
same logit $\theta_j$ is reused whenever a lane or update draws that bit.
If $X\in\{0,1\}$ is the result, it has probability $p_j$ of being one.
The sigmoid $\sigma$ maps the logit to that probability:

$$
p_j=\sigma(\theta_j)=\frac{e^{\theta_j}}{1+e^{\theta_j}},
\qquad 1-p_j=\frac{1}{1+e^{\theta_j}}.
$$

For a realized bit $x\in\{0,1\}$, $p_j^x(1-p_j)^{1-x}$ selects $p_j$
if $x=1$ and $1-p_j$ if $x=0$. Substitute the two fractions, take the
logarithm, then differentiate with $x$ held fixed:

$$
\begin{aligned}
\Pr_\theta(X=x)
  &=p_j^x(1-p_j)^{1-x}=\frac{e^{x\theta_j}}{1+e^{\theta_j}},\\
\log\Pr_\theta(X=x)
  &=x\theta_j-\log(1+e^{\theta_j}),\\
\frac{\partial}{\partial\theta_j}\log\Pr_\theta(X=x)
  &=x-\frac{e^{\theta_j}}{1+e^{\theta_j}}=x-p_j.
\end{aligned}
$$

This derivative is the draw's **score**. It enters coordinate $j$ of the
gradient vector, where $\nabla_\theta$ denotes the vector of all logit
derivatives. For $p_j=1/4$, a one gives score $3/4$ and a zero gives
score $-1/4$. The mean is
$p_j(1-p_j)+(1-p_j)(-p_j)=0$. The same calculation applies conditional
on everything observed before the draw. Throughout, $\Pr_\theta$
and $\mathbb E_\theta$ mean probability and expectation under logits
$\theta$; a bar followed by $\mathcal C$ holds the block setup fixed.

### Differentiating an expected reward

Let $\omega$ be a possible draw history, $P_\theta(\omega)$ its
probability, and $F(\omega)$ the reward computed once that history is
fixed. The logits affect the probability of the history; the byte
arithmetic inside $F$ is deterministic given the draws and the fixed
data. For a finite set of histories, use the definition of expectation
and then the chain rule $\nabla_\theta\log P_\theta
=\nabla_\theta P_\theta/P_\theta$:

$$
\begin{aligned}
\nabla_\theta\mathbb E_\theta[F]
 &=\nabla_\theta\sum_\omega P_\theta(\omega)F(\omega)\\
 &=\sum_\omega F(\omega)\nabla_\theta P_\theta(\omega)\\
 &=\sum_\omega P_\theta(\omega)F(\omega)
                 \nabla_\theta\log P_\theta(\omega)\\
 &=\mathbb E_\theta[F(\omega)\nabla_\theta\log P_\theta(\omega)].
\end{aligned}
$$

This is the likelihood-ratio identity used by [REINFORCE][williams].
It converts a derivative into an average of sampled rewards times
scores. As a check, take one bit with probability $p$ and reward $F=X$.
The exact mean reward is $p$, whose logit derivative is $p(1-p)$ by
differentiating the sigmoid. The estimator $X(X-p)$ is $1-p$ with
probability $p$ and zero otherwise, so its mean is also $p(1-p)$.

### Applying the identity to a lane's history

Let $z_{i,t}$ be the vector of scores from tick $t$ in lane $i$. Add
$X-p_j$ to coordinate $j$ for each actual draw, including the $S_0$
bits when the lane boots. An already-idle lane has no new draws, so
$z_{i,t}=0$. Given $\mathcal C$, a realized history from $\ell_{i,t}$
through $t$ has probability equal to the product of its conditional
bit probabilities. `STOP` decides whether to draw another matrix using
the bits already drawn; it contributes no extra probability factor.
Unused draws, such as those masked out by the batched implementation,
do not enter this history. The finite cap and block length bound the
number of draws.

Taking the log turns that product into a sum; differentiating gives
the **eligibility trace** $e_{i,t}$:

$$
e_{i,t}=\sum_{s=\ell_{i,t}}^t z_{i,s}.
$$

Here $s$ indexes earlier ticks in the same segment, including the
current tick. The sum starts over on a reboot or the first tick of a
block. Otherwise, add $z_{i,t}$ to the previous trace. Apply REINFORCE
with $F=r_{i,t}$ and the history ending at $t$ to get

$$
\nabla_\theta\mathbb E_\theta[r_{i,t}\mid\mathcal C]
  =\mathbb E_\theta[r_{i,t}e_{i,t}\mid\mathcal C].
$$

This is why the next-byte reward can credit a draw made several ticks
earlier: that draw may have changed the state that produced the forecast.

## Proof of unbiasedness

### Subtract a baseline that precedes the draw

Use $b_{i,t}$ for a scalar reward baseline, distinct from the input
column $b$. With decay $0\leq\beta<1$, initialize $b_{i,t}$ to zero at
the start of training and carry it across reboots and block boundaries.
After scoring a tick, keep a fraction $\beta$ of the old baseline and
give the remaining weight to the new reward:

$$
b_{i,t+1}=\beta b_{i,t}+(1-\beta)r_{i,t}.
$$

For instance, if the old baseline is 2, the reward is 6, and
$\beta=1/2$, the new baseline is 4. Tick $t$ uses the old value 2.

Let $\mathcal F_{i,t}$ be the information in $\mathcal C$ plus the
lane's history before the model draws on tick $t$. Whether to take
each draw is decided before that draw. Conditional on its own preceding
history, its score has mean zero by the Bernoulli calculation. Taking
expectations back to the start of the tick and summing gives
$\mathbb E_\theta[z_{i,t}\mid\mathcal F_{i,t}]=0$. Both $w_{i,t}$
and the old $b_{i,t}$ are known by then, so

$$
\begin{aligned}
\mathbb E_\theta[w_{i,t}b_{i,t}z_{i,t}\mid\mathcal C]
 &=\mathbb E_\theta\!\left[
      w_{i,t}b_{i,t}\,
      \mathbb E_\theta[z_{i,t}\mid\mathcal F_{i,t}]
      \mid\mathcal C\right]\\
 &=0.
\end{aligned}
$$

The subtraction therefore keeps the expected gradient the same.
It must use the current score $z_{i,t}$: the baseline may depend on
earlier rewards, so it need not be independent of earlier draws in
$e_{i,t}$. For example, if an earlier fair bit $X$ supplied both the
old trace $X-1/2$ and the current baseline $X$, their product has mean
$1/4$, not zero.

### Average the per-tick contributions

Define $J_{\mathcal C}(\theta)$ as the expected discounted lane reward
per lane and scored target. There are $BH$ lane–tick pairs. The
weights $w_{i,t}$ are fixed given $\mathcal C$, so the gradient of
their weighted average is the average of their weighted gradients.
Using the history identity and then the baseline subtraction yields

$$
\begin{aligned}
J_{\mathcal C}(\theta)
 &=\frac{1}{BH}\sum_{i=1}^B\sum_{t=0}^{H-1}
        w_{i,t}\,\mathbb E_\theta[r_{i,t}\mid\mathcal C],\\
\nabla_\theta J_{\mathcal C}(\theta)
 &=\frac{1}{BH}\sum_{i=1}^B\sum_{t=0}^{H-1}
        w_{i,t}\,\mathbb E_\theta[r_{i,t}e_{i,t}\mid\mathcal C]\\
 &=\mathbb E_\theta[\widehat g\mid\mathcal C],
 \qquad
 \widehat g=\frac{1}{BH}\sum_{i=1}^B\sum_{t=0}^{H-1}
       w_{i,t}\bigl(r_{i,t}e_{i,t}-b_{i,t}z_{i,t}\bigr).
\end{aligned}
$$

The trainer adds those contributions as rewards arrive, divides by the
number of lanes and scored targets, and passes $-\widehat g$ to the
minimizing optimizer: decreasing negative reward increases reward.
[`OnlineTrainer`](../src/rrt/online.py) then clears the traces and
discount ages for the next block. Surviving lanes keep their byte state.

![Three draws build a trace of 0.5, 1, then 0.5. On the third tick the reward multiplies the trace and the baseline multiplies only the current score.](training/figures/score-credit.svg)

### Worked example: a reward that depends on two draws

Use one lane, two ticks, no reboot inside the segment, and $\gamma=1$.
Use a width-2 state with a readout register $a$ and a clock. Boot with
both registers at zero. Set $b=(0,1)^{\mathsf T}$ to inject the input
into the clock, $c=0$ to ignore feedback, $u=(0,1)$ to test the clock
against stop byte zero, and $v=(1,0)$ to read the first register.
Only one matrix entry is random: at tick $t$ it is the bit $X_t$.
On a nonzero input $x_t$, the clock test fails after injection. One
matrix update then computes

$$
\begin{pmatrix}1&X_t\\0&0\end{pmatrix}
\begin{pmatrix}a\\x_t\end{pmatrix}
=\begin{pmatrix}a+X_t x_t\\0\end{pmatrix}.
$$

The clock is now zero, so the lane emits the updated first register
and keeps it for the next tick.

On the byte window `1, 1, 2`, the two observed inputs are both 1. If
the sampled bits are $X_0,X_1$, the forecasts are $X_0$ and $X_0+X_1$;
the targets are 1 and 2. For draw pairs `00`, `01`, `10`, and `11`,
the sum of the two matching-bit rewards is respectively 14, 13, 14,
and 16. For instance, `01` produces forecasts 0 and 1: the first
differs from target 1 by one bit and the second from target 2 by two
bits, for total reward $7+6=13$. If both draws share logit $\theta$
with $p=\sigma(\theta)$, weight each reward by its draw-pair
probability and divide by the two targets:

$$
\begin{aligned}
J &= \frac{14(1-p)^2+(13+14)p(1-p)+16p^2}{2}
    =\frac{14-p+3p^2}{2},\\
\frac{\partial J}{\partial\theta}
  &=\frac{-1+6p}{2}\,p(1-p)=\tfrac14
    \qquad\text{at }p=\tfrac12.
\end{aligned}
$$

In the sampled estimator the first reward multiplies $X_0-p$; the
second multiplies $(X_0-p)+(X_1-p)$. Dropping $X_0-p$ from the second
term would lose credit for the first draw's effect on the register.
The [small-state experiment](../LOGBOOK.md#2026-12-16--small-state-online-next-byte-learning)
compares this exact derivative with both sampled estimators.

# What converges with fixed logits

## Bound one gradient sample

Write $\|\cdot\|$ for Euclidean norm and $R=\max(8,\lambda)$ for a
bound on the absolute reward. If $K$ is an upper bound on the matrix
cap, a tick can sample at most $5N$ bytes for $S_0,b,c,u,v$ (including
a possible boot) plus $KN^2$ matrix entries. Thus it uses at most
$D=8(5N+KN^2)$ bit draws. Each draw contributes to one coordinate
with magnitude at most one. The triangle inequality gives
$\|z_{i,t}\|\le D$ and, with at most $H$ terms in a trace,
$\|e_{i,t}\|\le HD$. The baseline starts at zero and its update is
a convex average of numbers in $[-R,R]$, so $|b_{i,t}|\le R$.
Since $0\leq w_{i,t}\leq1$, the triangle inequality again gives

$$
\|\widehat g\|
 \leq\frac1{BH}\sum_{i,t}\bigl(RHD+RD\bigr)=RD(H+1).
$$

Here and below, $\sum_{i,t}$ in a block means all $B$ lanes and all
$H$ scored ticks.

## Average independent lane samples

Let $U_i$ be lane $i$'s contribution averaged over the $H$ ticks, so
$\widehat g=B^{-1}\sum_i U_i$. Write
$V_i=U_i-\mathbb E[U_i\mid\mathcal C]$ for its centered error. Expand
the squared norm of the average. Independence and zero conditional
means make every cross product between distinct lanes vanish:

$$
\begin{aligned}
\mathbb E[\|\widehat g-\nabla_\theta J_{\mathcal C}\|^2\mid\mathcal C]
 &=\frac{1}{B^2}\mathbb E\!\left[
       \sum_i\|V_i\|^2+2\sum_{i<j}V_i^{\mathsf T}V_j\mid\mathcal C\right]\\
 &=\frac{1}{B^2}\sum_i\mathbb E[\|V_i\|^2\mid\mathcal C]
 \leq \frac{[RD(H+1)]^2}{B}.
\end{aligned}
$$

The inequality uses $\mathbb E\|V_i\|^2
=\mathbb E\|U_i\|^2-\|\mathbb E U_i\|^2$ under the conditioning and
the bound just proved for one lane. Four times as many independent
replicas give at most one quarter of this mean-square upper bound.
For independent identically distributed replicas, the strong law
also gives almost-sure convergence to the mean gradient as $B$ grows.
These replicas average over model draws, not over the choice of text.

## Average errors across consecutive blocks

Now let $n=0,1,\ldots$ count optimizer blocks,
$\widehat g_n$ be the gradient estimate from block $n$, and
$\mathcal F_n$ be the history available before that block. Define
$g_n=\mathbb E[\widehat g_n\mid\mathcal F_n]$ and the error
$\xi_n=\widehat g_n-g_n$. By construction
$\mathbb E[\xi_n\mid\mathcal F_n]=0$; such a sequence is called a
*martingale difference*. If the block length and cap are uniformly
bounded, take $C$ to be the resulting uniform bound on
$\|\widehat g_n\|$. The norm of its conditional mean is at most $C$,
so $\|\xi_n\|\leq2C$. The weighted differences are square summable
in mean:

$$
\sum_{n\geq0}\mathbb E\left\|\frac{\xi_n}{n+1}\right\|^2
 \leq 4C^2\sum_{n\geq0}\frac{1}{(n+1)^2}<\infty.
$$

The martingale convergence theorem therefore gives almost-sure
convergence of $\sum_{n\geq0}\xi_n/(n+1)$. Kronecker's lemma converts
these convergent weighted sums to a vanishing time average:

$$
\frac{1}{m}\sum_{n=0}^{m-1}\xi_n
  \longrightarrow 0
  \qquad\text{almost surely}.
$$

Here $m$ is the number of blocks averaged. Thus the estimates and their
conditional means have the same limiting average **if the latter
converges**. This result controls sampling error; the conditional
gradients themselves may change from one block to the next.

# When the parameter updates converge

## Why the streaming update needs additional assumptions

A lane state can depend on draws in a preceding block whose scores have
been cleared. For example, take two ticks in different blocks. Tick 0
stores a Bernoulli bit $X$ with success probability $p$ and earns zero.
Tick 1 earns $X$ if the lane does not reboot and zero otherwise. Let
$M$ be its independent reboot flag with probability $\rho$ of being one.
The expected start-discounted reward across the two ticks is

$$
\mathbb E[\gamma(1-M)X]
   =\gamma\,\mathbb E[1-M]\,\mathbb E[X]
   =\gamma(1-\rho)p.
$$

Differentiating with respect to the Bernoulli logit gives
$\gamma(1-\rho)p(1-p)$. In contrast, the first block has zero
reward, and the second block treats its incoming $X$ as fixed, so
both conditional block gradients are zero. With $\rho=0.1$,
$\gamma=1$ and $p=1/2$, the missing gradient is $0.225$ even with
infinitely many lanes.

The conditional block objective can also change with the corpus
position, the cap or reboot schedule, and the incoming state law.
Even with a fixed objective, the current Adam update uses momentum and
an adaptive scale, and its constant learning rate does not meet the
step-size conditions below. There is no general convergence guarantee
for Adam from unbiased gradient inputs alone; see the counterexample of
[Reddi, Kale and Kumar][adam]. Moreover, even exact ascent can lack a
finite stationary point (a point with zero gradient) in logit space:
with one Bernoulli bit and reward $X$, the objective is
$J(\theta)=\mathbb E[X]=\sigma(\theta)$. The derivative is
$p(1-p)>0$ for every finite $\theta$.

## A sufficient convergence theorem

**Fix the sampling objective.** For example, independently sample a
byte window from the same distribution at every update. Boot every
lane at the start and use the same window length and schedules.
The fresh $S_0$ draw remains part of the policy. Because the window
and reboot flags are sampled independently of the logits, their
average objective is $J(\theta)=\mathbb E_{\mathcal C}
[J_{\mathcal C}(\theta)]$. Differentiating the average and applying
the block identity gives

$$
\mathbb E[\widehat g_n\mid\mathcal F_n]
 =\mathbb E_{\mathcal C}[\nabla_\theta J_{\mathcal C}(\theta_n)]
 =\nabla J(\theta_n).
$$

Here $\theta_n$ is the logit vector before block $n$; the average in
the middle is over the fresh block setup. The bounded horizon, cap and
byte alphabet make that average finite. The uniform estimator bound
above gives a bounded second moment. The objective's second derivative
is also uniformly bounded. As derived in the section on infinite
discount below, it is the expected reward-weighted sum of a score
outer product and the score's derivative. In a fixed-length window
both terms are bounded uniformly, which gives a Lipschitz gradient.

**Choose the optimizer and state the assumptions.** More generally,
assume $J$ has a finite upper bound $J_{\max}$ and an $L$-Lipschitz
gradient: $\|\nabla J(u)-\nabla J(v)\|\leq L\|u-v\|$ for logit vectors
$u,v$. Assume the estimates are conditionally unbiased for $J$ and
that $G$ bounds their conditional root mean square,
$\mathbb E[\|\widehat g_n\|^2\mid\mathcal F_n]\le G^2$.
Use stochastic gradient ascent with deterministic step sizes $\eta_n$:

$$
\theta_{n+1}=\theta_n+\eta_n\widehat g_n,\qquad
\eta_n>0,\qquad
\sum_n\eta_n=\infty,\qquad
\sum_n\eta_n^2<\infty.
$$

For example, take a constant scale $\eta_0>0$ and
$\eta_n=\eta_0/(n+1)^a$ for $1/2<a\leq1$. The step sizes have a
divergent sum because $a\leq1$, but their squares have a convergent
sum because $2a>1$.

**Derive the one-step bound.** For a displacement $d$ from current
logits $\theta$, integrate the directional derivative along the line
$\theta+\alpha d$ for the scalar $0\le\alpha\le1$. Lipschitz
smoothness and Cauchy–Schwarz bound the difference from the derivative
at $\alpha=0$:

$$
\begin{aligned}
J(\theta+d)-J(\theta)
 &=\int_0^1 \nabla J(\theta+\alpha d)^{\mathsf T}d\,\mathrm d\alpha\\
 &\geq \nabla J(\theta)^{\mathsf T}d
         -\int_0^1 L\alpha\|d\|^2\,\mathrm d\alpha\\
 &=\nabla J(\theta)^{\mathsf T}d-\frac{L}{2}\|d\|^2.
\end{aligned}
$$

Substitute $d=\eta_n\widehat g_n$ and take the conditional expectation.
The linear term becomes $\eta_n\nabla J(\theta_n)^{\mathsf T}
\mathbb E[\widehat g_n\mid\mathcal F_n]
=\eta_n\|\nabla J(\theta_n)\|^2$ by unbiasedness. Bound the quadratic
term using $G^2$ to obtain

$$
\mathbb E[J(\theta_{n+1})\mid\mathcal F_n]
 \geq J(\theta_n)+\eta_n\|\nabla J(\theta_n)\|^2
        -\frac{LG^2}{2}\eta_n^2.
$$

**Sum the progress terms.** Set $Y_n=J_{\max}-J(\theta_n)\geq0$.
Subtract the last inequality from $J_{\max}$:

$$
\mathbb E[Y_{n+1}\mid\mathcal F_n]
 \leq Y_n-\eta_n\|\nabla J(\theta_n)\|^2+\frac{LG^2}{2}\eta_n^2.
$$

The [Robbins–Siegmund almost-supermartingale theorem][rs] applies:
the positive error terms are summable, so $Y_n$ converges and
the nonnegative progress terms have a finite sum almost surely.
Thus $J(\theta_n)$ converges and
$\sum_n\eta_n\|\nabla J(\theta_n)\|^2<\infty$. If the gradient norm
were eventually bounded below by a positive number, that sum would
diverge because $\sum_n\eta_n=\infty$. Its limit inferior is therefore
zero.

**Upgrade the limit inferior to a limit.** Write the accumulated
sampling noise as $M_n=\sum_{k=0}^{n-1}\eta_k
(\widehat g_k-\nabla J(\theta_k))$, where $k$ indexes blocks.
The differences of $M_n$ have conditional mean zero. Their second
moments are summable: centering reduces the second moment, so each
is bounded by $G^2\eta_k^2$. Thus $M_n$ converges almost surely.
Jensen's inequality gives
$\|\nabla J(\theta_n)\|=\|\mathbb E[\widehat g_n\mid\mathcal F_n]\|
\le G$. Between blocks $n$ and $m>n$, add the ascent updates and
split each estimate into its conditional mean and noise:

$$
\begin{aligned}
\theta_m-\theta_n
 &=\sum_{k=n}^{m-1}\eta_k\nabla J(\theta_k)+M_m-M_n,\\
\|\nabla J(\theta_m)-\nabla J(\theta_n)\|
 &\leq L\|\theta_m-\theta_n\|\\
 &\leq LG\sum_{k=n}^{m-1}\eta_k+L\|M_m-M_n\|.
\end{aligned}
$$

Fix a threshold $\varepsilon>0$ and suppose the gradient norm reaches
$\varepsilon$ infinitely often. Since its limit inferior is zero,
after any such block $n$ it eventually drops below $\varepsilon/2$;
let $m$ be the first such block. The gradient vector has changed by
at least $\varepsilon/2$ in norm. For sufficiently late passages,
$L\|M_m-M_n\|\leq\varepsilon/4$ by convergence of $M_n$. When
$LG>0$, the preceding bound then gives
$\sum_{k=n}^{m-1}\eta_k\geq\varepsilon/(4LG)$. Each step in this
interval has gradient norm at least $\varepsilon/2$, so each passage
uses at least $(\varepsilon/2)^2\varepsilon/(4LG)$ from the finite
progress sum. Infinitely many disjoint passages are impossible.
If $LG=0$, the gradient is constant or zero and the same finite
progress sum forces it to be zero. This proves
$\|\nabla J(\theta_n)\|\to0$ almost surely.

By continuity, every finite accumulation point is stationary. If the
iterates are bounded and the stationary points in their compact closure
are isolated, the iterates converge to one of them: there are finitely
many such points, and successive logit increments tend to zero because
both $\eta_n G$ and $M_{n+1}-M_n$ tend to zero. Infinitely many passages
between separated stationary points would then give an accumulation
point outside their neighborhoods. This argument establishes
stationarity, without a guarantee of global optimality or lower
ensemble loss.

# When to apply a partial gradient

**Accumulate as rewards arrive; update the sampling logits once per
block.** Let $u_1(\theta_n),\ldots,u_m(\theta_n)$ be the $m$
contributions used for one update, including their shares of the
normalization. All are computed from the same frozen logits
$\theta_n$. For plain ascent, distributing the scalar step size
$\eta_n$ over the sum shows that computing a total increment and
adding the increments separately are the same in exact arithmetic:

$$
\theta_n+\eta_n\sum_{k=1}^m u_k(\theta_n)
=\theta_n+\sum_{k=1}^m\eta_n u_k(\theta_n).
$$

For example, scalar contributions $0.2$ and $-0.1$ at step size $0.5$
give increments $0.10$ and $-0.05$, totaling $0.05$. They can be
accumulated as they arrive, as long as sampling and scoring continue
to read the frozen logits. Adam updates its internal moment estimates
at each step, so two Adam steps with those contributions are different
from one step with their sum.

**If later draws use partially updated logits, the block samples a
different policy.** Take two independent Bernoulli draws $X_1,X_2$
and terminal reward $r=X_1X_2$. Reward one requires both draws to be
one. If both probabilities are $p$, the mean reward is $p^2$ and its
logit derivative is $2p\cdot p(1-p)=2p^2(1-p)$. If a deterministic
change sets the second probability to $q$, reward one instead occurs
with probability $pq$. Only that outcome contributes to the
score-weighted mean, so

$$
\begin{aligned}
\mathbb E\bigl[r((X_1-p)+(X_2-q))\bigr]
 &=\Pr(X_1=X_2=1)\bigl((1-p)+(1-q)\bigr)\\
 &=pq\bigl((1-p)+(1-q)\bigr).
\end{aligned}
$$

For $p=1/2$ and $q=3/4$, the two answers are $0.25$ and $0.28125$.
Using the score of each draw under the probability actually sampled
does not restore the frozen-policy gradient. A shared RRT logit can
be drawn many times in one block, so this distinction matters.
Updating after every byte and clearing the trace instead targets
one-byte blocks, which can lose the delayed credit in the preceding
two-tick counterexample.

**Bound the effect of small additive updates.** Compare two rollouts
from the same starting logits and setup. In one, freeze the logits;
in the other, allow them to drift by at most $\varepsilon_n$ in
each coordinate within block $n$. Keep the same schedules and trace
boundaries, and use each bit's actual probability in its score.
Use the same random uniform number for each corresponding bit in
both rollouts. With probabilities $p$ and $q$, they disagree only
when that uniform draw falls between $p$ and $q$. The probability of
this event is $|p-q|$. Since the sigmoid's derivative is
$p(1-p)=1/4-(p-1/2)^2\leq1/4$, this probability is at most
$\varepsilon_n/4$ while the histories agree. With at most $BHD$
draws, the probability that they diverge anywhere is at most
$BHD\varepsilon_n/4$ by the union bound.

Define $C=RD(H+1)$ as before. On a matching history, rewards,
baselines and masks agree, while each bit score changes by at most
$\varepsilon_n/4$. Repeating the one-sample bound with a bit-score
difference of $\varepsilon_n/4$ instead of one bounds the difference
between gradient estimates by $C\varepsilon_n/4$. On divergent
histories it is at most $2C$. The norm of the mean difference is
at most the mean norm. Splitting that mean by the two events gives
the upper bound

$$
\frac{C\varepsilon_n}{4}
  +2C\,\frac{BHD\varepsilon_n}{4}=O(\varepsilon_n).
$$

Here $O(\varepsilon_n)$ means bounded by a constant times
$\varepsilon_n$ for fixed $B,H,D,R$. Suppose each partial step adds
its contribution to the drifting-policy estimate scaled by the
same $\eta_n$, so their sum is the block update. If the sum of these
step sizes in norm is $O(\eta_n)$, then the within-block drift bound
is $\varepsilon_n=O(\eta_n)$ too. The mean estimate's bias is then
$O(\eta_n)$ and the step size multiplies it by a further $\eta_n$.
For a fixed objective and diminishing steps as in the theorem, these
$O(\eta_n^2)$ errors are summable. They add a summable term to the
ascent inequality (the true gradient is bounded) and an absolutely
convergent drift series to the logit path. The stationarity argument
still applies under these conditions. This bound does not apply to
arbitrary repeated Adam steps or to changing the trace boundaries.

# Alternative estimators and objectives

## 1. Exact summed or discounted returns within a block

Consider a single segment of $h$ ticks and use local indices
$0,\ldots,h-1$, suppressing the lane index. The *return* $G_s$ is
the sum of rewards from draw tick $s$ onward, discounted relative
to $s$. Split off its first term to compute it backward:

$$
\begin{aligned}
G_s&=\sum_{t=s}^{h-1}\gamma^{t-s}r_t\\
   &=r_s+\gamma\sum_{t=s+1}^{h-1}\gamma^{t-(s+1)}r_t
    =r_s+\gamma G_{s+1},
 \qquad G_h=0.
\end{aligned}
$$

Credit draw $s$ with $G_s$ and multiply by $\gamma^s$ to express
the weight from the start of the segment. Each pair $(s,t)$ with
$s\leq t$ then has weight $\gamma^s\gamma^{t-s}=\gamma^t$. Swap the
two finite sums, including the same baseline term in each view:

$$
\begin{aligned}
\sum_{s=0}^{h-1}\gamma^s(G_s-b_s)z_s
 &=\sum_{s=0}^{h-1}\sum_{t=s}^{h-1}\gamma^t r_t z_s
        -\sum_{s=0}^{h-1}\gamma^s b_s z_s\\
 &=\sum_{t=0}^{h-1}\gamma^t
        \left(r_t\sum_{s=0}^t z_s-b_tz_t\right)\\
 &=\sum_{t=0}^{h-1}\gamma^t(r_t e_t-b_tz_t).
\end{aligned}
$$

For two ticks, this credits $z_0$ with $r_0+\gamma r_1$ and $z_1$
with $\gamma r_1$, before subtracting baselines. The reward-time view
adds the second credit as $\gamma r_1(z_0+z_1)$ when $r_1$ arrives.
Both views give exactly the same contribution **on each draw history**.
They differ in when credit is available and what must be stored;
rearranging cannot change variance or recover credit across a reset.

## 2. Exact whole-reboot-cycle credit

At constant reboot probability $0<\rho\leq1$, start a lane with a boot
and keep the logits fixed until the next reboot. Use a fixed matrix cap
and a fixed, parameter-independent distribution of source windows
at boot. A timeout leaves the lane idle until the cycle ends. Let $T$
be the number of ticks up to, but excluding, the next boot; $T\geq1$
because the starting tick is included. Tick $t$ is in the cycle if
none of the $t$ reboot coins after the start has fired. Independence
gives $\Pr(T>t)=\prod_{k=1}^{t}(1-\rho)=(1-\rho)^t$. Define
the expected accumulated reward in a cycle as

$$
J_{\mathrm{cyc}}(\theta)=
  \mathbb E_\theta\!\left[\sum_{t=0}^{T-1}\gamma^t r_t\right].
$$

For a fixed $T$, take one lane and multiply its average block
estimator by $T$ to estimate the derivative of the cycle **sum**.
The trace is $e_t=\sum_{s=0}^t z_s$ because no reboot occurs inside
the cycle. The resulting estimate is
$\sum_{t=0}^{T-1}\gamma^t(r_te_t-b_tz_t)$. Conditional on $T$ and
the starting setup its mean is the gradient of that cycle's expected
sum. Since $T$ is independent of the logits, averaging these
conditional gradients gives $\nabla J_{\mathrm{cyc}}$.
The norm is at most $TRD(T+1)$ by the one-block bound. This
quadratic in $T$ has a finite second moment because the geometric
tail $(1-\rho)^t$ decays faster than any polynomial grows. The
smoothness bound in the next section justifies the differentiation
through the cycle-length average. Independent cycles at this fixed
objective can therefore be used in the ascent theorem.

Write $r_t^0$ for the reward in the otherwise identical rollout with
reboots disabled after the first boot. Use $\mathbf 1_{\{T>t\}}$ for
the indicator of tick $t$ belonging to this cycle. The reward at
that tick is $r_t^0$ whenever the indicator is one, and the indicator
is independent of the no-reboot rollout. Expand the finite sum as an
infinite sum with the indicator and multiply the two expectations:

$$
\begin{aligned}
J_{\mathrm{cyc}}(\theta)
 &=\sum_{t=0}^{\infty}
      \gamma^t\mathbb E_\theta[\mathbf 1_{\{T>t\}}r_t^0]\\
 &=\sum_{t=0}^{\infty}\gamma^t(1-\rho)^t\mathbb E_\theta[r_t^0]
  =\sum_{t=0}^{\infty}\delta^t\mathbb E_\theta[r_t^0],
 \qquad \delta=\gamma(1-\rho).
\end{aligned}
$$

The exchange with expectation is justified by the absolute bound
$R\sum_{t\geq0}(1-\rho)^t=R/\rho$. At $\gamma=1$, a reward three
ticks after boot survives with weight $(3/4)^3$ when $\rho=1/4$.
Rebooting discounts distant rewards in expectation even though
there is no discount inside a realized cycle.

For independent identically distributed cycles at $\gamma=1$,
divide the total reward by the total tick count. Dividing both by
the number of cycles and applying the strong law gives the ratio
$J_{\mathrm{cyc}}/\mathbb E[T]$. Counting a tick as one unit of
length when $T>t$ gives
$\mathbb E[T]=\sum_{t\geq0}\Pr(T>t)
=\sum_{t\geq0}(1-\rho)^t=1/\rho$, so the ratio is
$\rho J_{\mathrm{cyc}}$. Averaging each cycle's own reward-to-length
ratio generally gives a different value: it gives short and long
cycles equal weight. Whole-cycle batching is a proposal that
requires one frozen set of logits for the entire cycle.

## 3. Infinite discount with a bounded truncation error

Start a lane afresh and keep the logits fixed with no subsequent
reboots. Let $r_t^0$ and $z_t^0$ be its reward and tick score. For
any discount $0\leq\delta<1$, define the fixed-start objective
$J_\delta=\sum_{t\geq0}\delta^t\mathbb E_\theta[r_t^0]$.
Write $e_t^0=\sum_{s=0}^t z_s^0$ for its ordinary trace and
$q_t=\delta^t e_t^0$ for its weighted trace. Split off the newest
score and factor the power of $\delta$:

$$
\begin{aligned}
q_{-1}&=0,\\
q_t&=\delta^t\left(e_{t-1}^0+z_t^0\right)
     =\delta q_{t-1}+\delta^t z_t^0 ,
\end{aligned}
$$

where $e_{-1}^0=0$; initialize $q_0=z_0^0$. The weight on
**every** score credited by reward $r_t^0$ is $\delta^t$. For
example, $q_2=\delta^2(z_0^0+z_1^0+z_2^0)$. Decaying the raw
scores and then discounting the reward would wrongly give
$z_0^0$ another factor $\delta^2$.

To justify differentiation, apply the finite-history REINFORCE
identity to a single tick's reward. Its gradient norm is at most
$RD(t+1)$, since $|r_t^0|\leq R$ and the trace has at most $D(t+1)$
bit scores. The second derivative follows from differentiating
$\nabla_\theta P=P e_t^0$ for a fixed prefix probability $P$:

$$
\nabla_\theta^2 P
  =P\left(e_t^0(e_t^0)^{\mathsf T}+\nabla_\theta e_t^0\right).
$$

The outer product has operator norm $\|e_t^0\|^2$. The derivative
of one bit score with respect to its logit is $-p_j(1-p_j)$, of
magnitude at most $1/4$. Adding these bounds over the prefix gives
$\|\nabla_\theta e_t^0\|_{\mathrm{op}}\leq D(t+1)/4$, where
$\|\cdot\|_{\mathrm{op}}$ is the matrix norm induced by Euclidean
norm. Multiplying by the bounded reward and averaging over prefixes
bounds its expected reward Hessian by
$R\bigl(D^2(t+1)^2+D(t+1)/4\bigr)$. Both derivative bounds are
summable after multiplying by $\delta^t$. This justifies taking two
derivatives term by term and gives a Lipschitz gradient, as used in
the cycle theorem. The first derivative is

$$
\nabla_\theta J_\delta
 =\sum_{t\geq0}\delta^t\mathbb E_\theta[r_t^0 e_t^0]
 =\mathbb E_\theta\!\left[\sum_{t\geq0}r_t^0 q_t\right].
$$

For the truncated objective $J_{\delta,H}$, retain ticks $0$ through
$H-1$ of that same fresh-start sum. The omitted gradient is a tail.
Bound each term by $RD(t+1)\delta^t$ and write $t=H+k$:

$$
\begin{aligned}
\|\nabla J_\delta-\nabla J_{\delta,H}\|
 &\leq RD\sum_{t=H}^{\infty}(t+1)\delta^t\\
 &=RD\,\delta^H\left((H+1)\sum_{k=0}^{\infty}\delta^k
                          +\sum_{k=0}^{\infty}k\delta^k\right)\\
 &=RD\,\delta^H
       \left(\frac{H+1}{1-\delta}+\frac{\delta}{(1-\delta)^2}\right).
\end{aligned}
$$

The last line uses the geometric series $1/(1-\delta)$; differentiate
that series and multiply by $\delta$ to get the sum with $k$.
This bounds truncation of a **fresh-start rollout**. It does not
bound the error of clearing traces and carrying states across blocks.

An unbiased alternative is to sample a horizon instead of dropping
the tail. Draw a nonnegative integer $U$ independently with
$\Pr(U=t)=(1-\delta)\delta^t$ and return the reward at that tick
times its ordinary trace divided by $1-\delta$. To see why, average
over the horizon first:

$$
\mathbb E_\theta\!\left[\frac{r_U^0 e_U^0}{1-\delta}\right]
  =\sum_{t\geq0}(1-\delta)\delta^t
          \frac{\mathbb E_\theta[r_t^0 e_t^0]}{1-\delta}
  =\nabla_\theta J_\delta .
$$

Its norm is at most $RD(U+1)/(1-\delta)$, which has a finite second
moment under the geometric horizon law. A fixed cutoff saves the work
of occasional long rollouts; a random horizon avoids the tail bias.

For a different identity, assume the joint reward and score process
$(r_t,z_t)$ at fixed logits is stationary: shifting all tick indices
by the same amount leaves the joint law unchanged. For lag $k\geq0$,
shift the pair $(z_t,r_{t+k})$ back by $k$ ticks; its expected product
equals $\mathbb E[r_t z_{t-k}]$. Sum these identities, using the
geometric weights to justify moving the sums through expectation:

$$
\begin{aligned}
\mathbb E\!\left[z_t\sum_{k\geq0}\delta^k r_{t+k}\right]
 &=\sum_{k\geq0}\delta^k\mathbb E[z_t r_{t+k}]\\
 &=\sum_{k\geq0}\delta^k\mathbb E[r_t z_{t-k}]
  =\mathbb E\!\left[r_t\sum_{k\geq0}\delta^k z_{t-k}\right].
\end{aligned}
$$

The past score weights sum to $1/(1-\delta)$, so a normalized
exponentially weighted average multiplies that score sum by
$1-\delta$. This equality is about **expected per-decision terms**
in a stationary process. It does not replace the fixed-start
weight $\delta^t$ or prove a gradient of undiscounted reward.

## 4. Variance reduction that preserves the objective

**Leave-one-out lane baseline.** For $B>1$, let $k$ index the other
lanes and set $b_{i,t}^{\mathrm{peer}}=(B-1)^{-1}
\sum_{k\ne i}r_{k,t}$, their mean reward on this tick. For example,
if three lanes earn $8,5,3$, the first lane's baseline is
$(5+3)/2=4$. Given $\mathcal C$, the other lanes' draws are
independent of lane $i$'s entire trace. That trace has mean zero:
it is a sum of mean-zero tick scores over the segment fixed by
$\mathcal C$. The weight $w_{i,t}$ is also fixed by $\mathcal C$.
Therefore

$$
\mathbb E[w_{i,t}b_{i,t}^{\mathrm{peer}}e_{i,t}\mid\mathcal C]
 =w_{i,t}\,\mathbb E[b_{i,t}^{\mathrm{peer}}\mid\mathcal C]\,
           \mathbb E[e_{i,t}\mid\mathcal C]=0.
$$

This permits the contribution $w_{i,t}(r_{i,t}-b_{i,t}^{\mathrm{peer}})
e_{i,t}$, which centers the full trace instead of only the current
score. Including lane $i$ in its own baseline breaks the independence
argument. This change preserves the expected gradient, but its variance
depends on peer noise and on covariance across lane contributions.

**Per-logit baseline.** At a fixed tick in one lane, let $Y=w_t r_t
e_{t,j}$ be the reward contribution in coordinate $j$ and
$S=w_t z_{t,j}$ the score that a baseline can subtract. For a
constant candidate baseline $a$, the mean of $Y-aS$ stays fixed
because $\mathbb E[S]=0$. Its variance therefore changes with its
second moment. Expand the square and differentiate with respect to $a$:

$$
\begin{aligned}
\mathbb E[(Y-aS)^2]
 &=\mathbb E[Y^2]-2a\mathbb E[YS]+a^2\mathbb E[S^2],\\
\frac{\mathrm d}{\mathrm da}\mathbb E[(Y-aS)^2]
 &=-2\mathbb E[YS]+2a\mathbb E[S^2].
\end{aligned}
$$

If $\mathbb E[S^2]>0$, the quadratic is strictly convex. Set the
derivative to zero and substitute the definitions of $Y,S$ to get
the minimizing baseline $b_j^\star$:

$$
b_j^\star=\frac{\mathbb E[YS]}{\mathbb E[S^2]}
 =\frac{\mathbb E[w_t^2 r_t e_{t,j}z_{t,j}]}
        {\mathbb E[w_t^2 z_{t,j}^2]} .
$$

If $\mathbb E[S^2]=0$, then $S=0$ almost surely and the baseline
cannot change this contribution. In the return-at-draw form, replace
$Y$ by $w_t G_t z_{t,j}$, where $G_t$ is the segment return; the
ratio's numerator becomes $\mathbb E[w_t^2 G_t z_{t,j}^2]$.
Two exponential averages could track numerator and denominator.
Use the ratio from before the current draw, with a fallback when
its denominator is zero; update it once the reward or return is
available. Choosing the decay affects variance tracking, not
unbiasedness. This optimizes the variance of one coordinate
contribution, not necessarily the variance of their correlated sum.

## 5. Diminishing steps and logit regularization

The convergence theorem uses the same score estimator with a different
optimizer. If bounded logits are also needed, choose a penalty
strength $\mu>0$ and optimize $J_\mu(\theta)=J(\theta)-\mu
\|\theta\|^2/2$. Differentiating the squared norm coordinate by
coordinate gives the exact penalty gradient $-\mu\theta$.
Subtract it as $\mu\theta_n$ from the sampled reward gradient: the
result $\widehat g_n-\mu\theta_n$ is unbiased for $\nabla J_\mu$ when
$\widehat g_n$ is unbiased for $\nabla J$. The ascent update is

$$
\theta_{n+1}=\theta_n+\eta_n(\widehat g_n-\mu\theta_n)
            =(1-\mu\eta_n)\theta_n+\eta_n\widehat g_n .
$$

Strengthen the bound on the original estimator to a pathwise bound
$\|\widehat g_n\|\le G$ on every sampled block. When $\mu\eta_n\le1$,
the triangle inequality and the substitution
$\eta_n G=(\mu\eta_n)(G/\mu)$ give

$$
\begin{aligned}
\|\theta_{n+1}\| &\leq (1-\mu\eta_n)\|\theta_n\|+(\mu\eta_n)G/\mu\\
 &\leq \max\bigl(\|\theta_n\|,G/\mu\bigr).
\end{aligned}
$$

The first line is a convex average, so induction bounds all logit
norms by $\max(\|\theta_0\|,G/\mu)$. The penalized objective
remains bounded above, its gradient's Lipschitz constant is at most
$L+\mu$, and the regularized estimate has bounded second moment on
these bounded iterates. Thus the theorem applies under its other
assumptions. The penalty changes what is optimized. The baseline
alternatives preserve the original reward gradient in expectation.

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
