---
title: "Reinforced Random Transition"
subtitle: "Byte-state computation, learning, and convergence"
lang: en
numbersections: true
abstract: |
  Reinforced Random Transition (RRT) processes a byte stream with a persistent
  state of bytes. Each input triggers a sequence of sampled matrix updates
  modulo 256. A stopping test determines when the machine emits a byte.
  The trainer changes the Bernoulli probabilities that generate the machine's
  coefficients, using REINFORCE to assign credit without differentiating
  through byte arithmetic or stopping. This report describes the model and
  its implementation, derives the block gradient, distinguishes estimation
  error from optimizer convergence, and reports results on synthetic byte
  streams and text.
---

# The approach

RRT learns a distribution over discrete recurrent computations. Its state,
input, feedback, and output are bytes; its trainable parameters are real
logits. A computation sampled from those logits decides what state to
keep and when to emit. The same probabilities are reused across input
positions.

The implemented task is **next-byte prediction**. After reading $x_t$,
the machine predicts $x_{t+1}$. The observed $x_{t+1}$ scores the forecast
and becomes the next input. This is *teacher forcing*. The reward can also
feed into the next state update. The byte state can thus respond to each
observation, while the sampling probabilities change through optimizer
updates. The [training guide](training.md) explains how to run online
training.

# The byte-state machine

## Coefficients and recurrence

Let $\mathcal R=\mathbb Z/256\mathbb Z$ and let $N$ be the number of
state bytes. All state and coefficient arithmetic is in $\mathcal R$:
256 equals zero, and a nonzero coefficient need not be invertible.
The update uses only addition and multiplication.

Start with a column $S_0\in\mathcal R^N$. At step $t\geq1$, the bytes
$x_t$ and $f_t$ are the current input and the feedback already available;
$f_t=0$ when no feedback is supplied. The machine draws input and
feedback columns $b_t,c_t\in\mathcal R^{N\times1}$ and stopping and
output rows $u_t,v_t\in\mathcal R^{1\times N}$. These four objects stay
fixed through the step. Each inner update draws a new matrix
$A_{t,k}\in\mathcal R^{N\times N}$. With stop byte $\tau$, the rule is

$$
\begin{aligned}
W_{t,0} &= S_{t-1}+b_t x_t+c_t f_t,\\
W_{t,k+1} &= A_{t,k+1}W_{t,k},\\
n_t &= \min\{k\geq 0 : u_tW_{t,k}=\tau\},\\
S_t &= W_{t,n_t}, \qquad y_t=v_tS_t .
\end{aligned}
$$

The test starts at $k=0$, so a step can emit without a matrix update.
If no test ever passes, the abstract machine does not halt on that
step. The trainer imposes a cap $K_t$ and checks through $k=K_t$,
including after the last allowed update.

Write $W_{t,k}=P_{t,k}W_{t,0}$ with $P_{t,0}=I$ and
$P_{t,k}=A_{t,k}\cdots A_{t,1}$ for $k\geq1$. The first matrix acts
first and goes on the right. The implementation applies one matrix at
a time without forming the product. The stopping row inspects the
state; the output row may read a different part of it. A fixed stop
byte therefore does not force a constant output.

![One input step: inject the input and available feedback, then test the state before and after every matrix update. The reward term in the diagram is the feedback byte available at the start of the step.](figures/input-step.svg)

## From a logit to a sampled matrix

Each coefficient byte is constructed from eight sampled bits. For a bit
position with logit $\theta_j$, the trainer draws
$X_j\sim\operatorname{Bernoulli}(p_j)$, where $p_j=\sigma(\theta_j)$
and $\sigma$ is the logistic sigmoid. The byte is
$\sum_{\ell=0}^7 2^\ell X_{j(\ell)}$. The trained policy uses fresh
independent draws for each bit needed, conditional on the draw history
and fixed logits. It ties the same bit position across lanes, byte
steps, and inner updates. The five $N$-byte objects $S_0,b,c,u,v$ and
the $N^2$ entries of $A$ require $8(N^2+5N)$ distinct logits in total.

For example, pin bits 0, 2, 3, and 5 to one and bits 1, 4, and 6 to
zero. If bit 7 is drawn with probability $p$, the coefficient is 45
with probability $1-p$ and 173 with probability $p$. With all bits
learnable, the probability of byte $a$ with binary digits $a_\ell$ is

$$
\Pr(w=a)=\prod_{\ell=0}^7
    p_{j(\ell)}^{\,a_\ell}(1-p_{j(\ell)})^{1-a_\ell}.
$$

At width 2 there are 112 logits, 32 of them for the $2\times2$ matrix.
If a lane boots and takes two matrix updates on its first byte, it
draws 16 bits for $S_0$, 64 for $b,c,u,v$, and 64 for the two
matrices. Those 144 draws include two independent uses of each of the
32 matrix logits. Independent coefficient bits can still produce
dependent state coordinates, because updates share a preceding vector
and are selected by a common stopping test.

## Worked example: a three-byte accumulator

Use registers $(d,z,h)$ for a countdown, running sum, and the constant
one. Initialize $S_0=(0,0,1)^{\mathsf T}$. Pin both injection columns
to $(1,0,0)^{\mathsf T}$, set $u=(1,0,0)$, $v=(0,1,0)$, and use stop
byte zero. Pin every inner matrix to

$$
A=\begin{pmatrix}
1 & 0 & -1\\
0 & 1 & 1\\
0 & 0 & 1
\end{pmatrix}.
$$

The coefficient $-1$ is byte 255. Each completed step leaves $d=0$.
After injection, $W_{t,0}=(x_t+f_t,z_{t-1},1)^{\mathsf T}$. A
multiplication subtracts one from $d$ and adds one to $z$, giving
$(x_t+f_t-k,z_{t-1}+k,1)^{\mathsf T}$ after $k$ updates, modulo 256.
The number of updates is the least nonnegative representative of
$x_t+f_t$; the emitted byte is the old sum plus that contribution.

- With $x_1=3$ and $f_1=2$, injection gives $(5,0,1)^{\mathsf T}$.
  After five updates the state is $(0,5,1)^{\mathsf T}$ and the
  machine emits 5. With a cap of three this step would time out.
- After that successful step, $x_2=254$ and $f_2=2$ add zero to
  the countdown because $254+2=0$ in $\mathcal R$. The machine
  emits 5 again with no updates.

![Numerical trace of the accumulator. The first byte takes five updates. The second wraps the injected countdown to zero and emits immediately.](figures/countdown-accumulator.svg)

## Worked example: a random stopping time

At width 1, start a step at $W_{t,0}=1$ and take $u=1$ and $\tau=0$.
Let each scalar matrix draw be one with probability $p$ and zero
otherwise. A one leaves the state at 1; the first zero makes the
test pass. For $0<p<1$,

$$
\Pr(n_t=k)=p^{k-1}(1-p)\quad(k\geq1),\qquad
\Pr(n_t>K_t)=p^{K_t}.
$$

Even this single-byte machine can take arbitrarily many updates.
With $p=1/2$ and $K_t=4$, the timeout probability is $1/16$.
At $p=1$ it never halts. A repeat of the state does not by itself
imply a loop, because a later matrix draw can differ.

## Conditional behavior from stopping

For a fixed sequence of matrices and a fixed iteration count, the map
from injected to final state is linear over $\mathcal R$. A first-hit
test chooses between such maps based on the state. For a deterministic
NAND, store $(a,b,k,h,g)$, with input bits $a,b$, constant $k=1$, and
scratch and output registers $h=g=0$. The test is $a+b-2k+h=0$ and
the readout selects $g$. If both bits are one, the initial test passes
and the machine emits zero. Otherwise, one matrix update maps the
registers to $(a,b,k,2k-a-b,k)$. The next test passes and it emits one.

![A deterministic NAND uses the stopping test to choose whether to leave the output register at zero or write one.](figures/nand-from-stop.svg)

The [architecture derivations](architecture.md#expressivity) extend
this to scheduled NAND circuits and also show how to realize a
finite-state byte transducer. Encode an abstract state $q$ as a one-hot
column $e_q$. Select the transition matrix by input $x$ and put
$e_{\delta(q,x)}$ in column $q$, so multiplying chooses the
prescribed next state. A row with entries equal to the transducer's
outputs writes the corresponding byte. A two-byte clock ensures that
exactly one update runs. These examples use exactly pinned bits and,
where specified, input- or step-selected coefficients. They do not
show that shared-logit training can discover the programs. At fixed
$N$, there are only $256^N$ byte-state vectors. With finite extra
control, the model at byte boundaries is a [finite-state transducer][mealy]
with stochastic transitions and possible failure to emit.

## Initialization and cost

The trainer starts near a deterministic template: a template bit $X^*$
gives probability $p=\epsilon+(1-2\epsilon)X^*$. With stop byte zero,
the template injects the input into a clock register; one ideal
matrix update copies it to the readout and clears the clock. This
gives the previous-byte prediction on nonzero input. A zero input can
stop immediately. Finite logits allow sampling alternatives to this
template.

A live lane takes $O(N+kN^2)$ work when it performs $k$ dense updates,
counting draws and arithmetic at fixed byte size. The joint score
accumulators use $O(N^2)$ space. The
[rollout scheduler](../src/rrt/_buffered.py) tiles matrix rows to
bound sampling scratch space. All tiles read the pre-update state;
the stop test uses the assembled result. The CLI runs compiled PyTorch
on CUDA or MPS, selected automatically.

# Next-byte training

## Parallel lanes, timeouts, and reboots

Run $B\geq1$ copies of the machine in parallel. Lane
$i\in\{1,\ldots,B\}$ has its own state and draws. All lanes see the
same byte stream and share the logits. Before the first forecast, all
lanes boot. Before each later forecast, each lane independently
reboots with prescribed probability $\rho_t$. A reboot draws a fresh
$S_0$ and clears its feedback, while preserving the
shared logits and the lane's moving reward baseline.

A successful lane emits and carries the stopped state. If a lane needs
more work at the shared deadline, it discards its state, incurs one
timeout penalty, and idles until a reboot in a later block.

## Reward and feedback

Score a forecast against the next observed byte. The reward $r_{i,t}$
is a real number used for training, distinct from the feedback byte.
The Hamming distance $d_H(y,x)=\operatorname{popcount}(y\oplus x)$
counts the bits on which the forecast and target disagree:

$$
r_{i,t}=
\begin{cases}
8-d_H(y_{i,t},x_{t+1}) & \text{if the lane emits},\\
-\lambda & \text{if it times out on this tick},\\
0 & \text{if it is already idle},
\end{cases}
$$

Here $\lambda>0$ is the timeout penalty. Forecasting `0x40` against
`0x42` differs by one bit and earns reward 7. The next input is `0x42`;
if Hamming feedback is enabled and the lane does not reboot, its next
feedback byte is `0x07`. With feedback disabled, the feedback byte is
zero. Another task can use a different scalar reward and encode it as
feedback before the following forecast.

The ensemble predicts by bitwise majority among emitting lanes,
breaking ties in favor of zero. It abstains if no lane emits. The
trainer optimizes individual lane rewards; the ensemble's Hamming
loss is a separate evaluation metric.

![A forecast of 0x40 is scored against 0x42, and the observed 0x42 becomes the next training input.](figures/next-byte.svg)

## Buffered online rollouts

In the [buffered online trainer](training.md#buffered-online-training),
the next $H$ targets are already available. Each lane keeps its own
byte cursor. In a parallel round, a live lane checks $u_tW_{t,k}$
and applies at most one new matrix if the test fails. On successful
emission it scores against the target at its cursor, saves the stopped
state, and is ready for the next observed byte. The other lanes may
still be processing an earlier byte. Teacher forcing and per-byte
reboot probabilities still apply at the lane's cursor.

![Buffered rollout: the first finish starts the 32-round grace period, a second lane finishes on the last allowed round, and a third is penalized.](figures/buffered-rounds.svg)

The hard limit on matrix rounds for a block is
$T_{\max}=\sum_t K_t$. If the first participating lane finishes
at round $T_{\mathrm{first}}$, the deadline becomes

$$
T_{\mathrm{deadline}}=\min(T_{\max},T_{\mathrm{first}}+32).
$$

The round count increases only if at least one lane applies a matrix.
Initial stopping tests
that pass need no round. A lane that cannot finish within the deadline
is penalized once at its first missing target and loses its state.
There is no reward beyond the observed window. The compiled kernels
operate on all lanes in a round, masking matrix scores and readouts
that do not contribute.

The shared deadline couples the rewards. For fixed incoming states,
observed bytes, and reboot flags, let $\omega$ be the **joint** draw
history and $F(\omega)=\sum_{i,t}w_{i,t}r_{i,t}$ its total discounted
reward. The buffered update uses

$$
\widehat g_{\mathrm{buffered}}
  =\frac{F(\omega)-b_{\mathrm{blk}}}{BH}
       \nabla_\theta\log P_\theta(\omega),
$$

where $b_{\mathrm{blk}}$ is formed from moving reward averages known
before any draws in the block. The log-probability gradient sums the
scores of all bits actually used by all lanes. This credits a fast
lane for its effect on the other lanes' time budgets.

# Deriving the online gradient

## Setup: bytes, lanes, and optimizer blocks

For this derivation, index a block's ticks from $t=0$ to $H-1$,
using $H\geq1$ scored targets and $H+1$ observed bytes
$x_0,\ldots,x_H$. Write $M_{i,t}=1$ when lane $i$ boots at tick $t$
and zero otherwise. Later stream ticks use independent reboot coins
with $\Pr(M_{i,t}=1)=\rho_t$.

**Freeze the logit vector $\theta$ for the block.** Fix the byte window,
incoming lane states (including alive flags, feedback bytes, and reward
baselines), and reboot flags. Call this information $\mathcal C$. The
cap and reboot schedules are externally prescribed. Conditioning on
$\mathcal C$ treats incoming states as constants even if earlier blocks
produced them. New coefficient bits are conditionally sampled from the
same shared logits. Whether a particular draw is used can depend on
earlier draws in any lane.

Let $\ell_{i,t}$ be the start of lane $i$'s current credit segment: the
most recent boot in this block through tick $t$, or $0$ if there has been
none. A boot discards the lane's old state; it can still be affected
by other lanes through the shared deadline.
For a discount $0\leq\gamma\leq1$, assign weight one at the segment start
and multiply by $\gamma$ through each following tick. Thus the reward's
weight is $w_{i,t}=\gamma^{t-\ell_{i,t}}$, with $0^0=1$. For example, at
$\gamma=1/2$, a segment starting at tick 2 has weights $1,1/2,1/4$ at
ticks 2, 3, and 4.

![Two lanes in a five-tick block. A boot at tick 2 in the first lane and tick 3 in the second starts a new credit segment and resets its discount age.](figures/credit-segments.svg)

## From a sampled bit to REINFORCE

### The score of a single draw

Let $j$ identify a bit position in one of $S_0,A,b,c,u,v$.
If $X\in\{0,1\}$ is the result of a draw from $\theta_j$, it has
probability $p_j$ of being one. The sigmoid maps the logit to that
probability:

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

This is the likelihood-ratio identity used by [REINFORCE][williams]
and, more generally, by score estimators for
[stochastic computation graphs][scg]. It converts a derivative into an
average of sampled rewards times scores. As a check, take one bit with
probability $p$ and reward $F=X$.
The exact mean reward is $p$, whose logit derivative is $p(1-p)$ by
differentiating the sigmoid. The estimator $X(X-p)$ is $1-p$ with
probability $p$ and zero otherwise, so its mean is also $p(1-p)$.

### The score of the joint history

Let $z_{i,t}$ sum the scores of actual draws at target $t$ in lane $i$.
Boots include the $S_0$ draws; idle lanes add no scores.
Given $\mathcal C$, the probability of a realized joint history is the
product of the conditional probabilities of the bits it uses. Stopping,
reboots conditioned on the flags, and the shared deadline decide which
draws to use without adding any likelihood factors. Taking the log and
differentiating gives $S=\nabla_\theta\log P_\theta(\omega)=\sum_{i,t} z_{i,t}$.
The bound on rounds and targets bounds the number of bits in that sum.

## Proof of unbiasedness

Set $J_{\mathcal C}(\theta)=\mathbb E_\theta[F\mid\mathcal C]/(BH)$.
The likelihood-ratio identity gives its derivative as
$\mathbb E_\theta[FS\mid\mathcal C]/(BH)$. Each draw's score has mean
zero given its preceding history, including the decision to use the draw.
Because the sum is bounded, $\mathbb E_\theta[S\mid\mathcal C]=0$ even
though the number of draws depends on the history.

Let $b_i$ be lane $i$'s moving average at block entry and $o_i$ its
starting cursor: zero if it carried state into the block, the first reboot
position if idle, or $H$ if it never starts. Both are fixed by $\mathcal C$,
so $b_{\mathrm{blk}}=\sum_{i,t}w_{i,t}b_i\mathbf 1_{\{t\ge o_i\}}$ is
also fixed. Its product with $S$ has zero expectation, giving

$$
\mathbb E_\theta[(F-b_{\mathrm{blk}})S\mid\mathcal C]/(BH)
 = \nabla_\theta J_{\mathcal C}(\theta).
$$

[`OnlineTrainer`](../src/rrt/online.py) passes the negative of the sampled
estimate to Adam. Only after the block does it fold each target's reward
into the lane's baseline using decay $\beta$; the resulting baseline is
available to the next block. The
[exhaustive two-lane test](../tests/test_training.py) checks the expected
gradient when one lane changes another's timeout.

## Worked example: a reward that depends on two draws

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

The sampled estimator multiplies both rewards by the joint score
$(X_0-p)+(X_1-p)$. The first reward's product with $X_1-p$ has zero
expectation. The second reward's product with $X_0-p$ gives credit
for the first draw's effect on the carried register.
The [small-state experiment](../LOGBOOK.md#2026-12-16--small-state-online-next-byte-learning)
studied this kind of delayed credit in a historical benchmark.

# What converges with fixed logits

## Bound one gradient sample

Write $\|\cdot\|$ for Euclidean norm and $R=\max(8,\lambda)$ for a
bound on the absolute reward. Let $K$ bound the scheduled cap per byte
and set $D=8(5N+KN^2)$. Each lane draws vectors for at most $H$ targets
and applies at most $HK$ matrices across the block, so it uses at most
$HD$ bits. Each bit contributes at most one in norm, hence
$\|S\|\le BHD$. The magnitude of each baseline stays below $R$ by
convex averaging. Since $0\le w_{i,t}\le1$, the estimate obeys

$$
\|\widehat g\| \leq \frac{2RBH}{BH}\,BHD = 2RBHD.
$$

Here and below, $\sum_{i,t}$ in a block means all $B$ lanes and all
$H$ scored ticks.

The lanes share a deadline, so the bound does not assume independent
lane rewards or guarantee that increasing the lane count reduces variance.
Independent repetitions of the entire block under the same setup and
logits do average toward its conditional gradient.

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
is the expected reward-weighted sum of a score outer product and the
score's derivative; see the
[Hessian derivation](research-notes.md#infinite-discount-and-the-truncation-error).
In a fixed-length window both terms are bounded uniformly, which
gives a Lipschitz gradient.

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
be drawn many times in one block, so it stays fixed until the update.

**Bound the effect of small additive updates.** Compare two rollouts
from the same starting logits and setup. In one, freeze the logits;
in the other, allow them to drift by at most $\varepsilon_n$ in
each coordinate within block $n$. Keep the same schedules and deadline
rule, and use each bit's actual probability in its score.
Use the same random uniform number for each corresponding bit in
both rollouts. With probabilities $p$ and $q$, they disagree only
when that uniform draw falls between $p$ and $q$. The probability of
this event is $|p-q|$. Since the sigmoid's derivative is
$p(1-p)=1/4-(p-1/2)^2\leq1/4$, this probability is at most
$\varepsilon_n/4$ while the histories agree. With at most $BHD$
draws, the probability that they diverge anywhere is at most
$BHD\varepsilon_n/4$ by the union bound.

Define $C=2RBHD$ as before. On a matching history, rewards,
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
arbitrary repeated Adam steps or to changing the block boundaries.

# Experimental results

Evaluate with frozen logits, fresh lanes, and a separate seeded
generator on held-out next-byte targets. Measure ensemble wrong bits
per byte, counting an abstention as eight errors, and report coverage
alongside loss. Two simple baselines are copying the current byte and
always emitting the training-set bitwise majority byte. Lane reward
and ensemble loss can move differently.

- **Exact gradient check.** On five repeats of `aaaaab`, a pinned
  recurrence with one stochastic matrix bit had an exact gradient of
  $-0.185629$ reward per target per logit. Padding that program to
  widths 2, 4, and 8, the sampled gradient's RMSE fell from
  0.44--0.62 at 32 lanes to 0.063--0.080 at 2,048 lanes. This checks
  one shared logit and its delayed credit.
- **Dense periodic streams.** After 6,144 training targets, all tested
  `aaaaab` runs still scored 0.667 wrong bits per byte, versus 0.333
  for always predicting `a`. The best `ab` run scored 1.332, versus
  1.000 for a constant byte. No final run predicted a `b` target
  correctly. On `aaaaab` the individual lane reward nevertheless
  improved.
- **Synthetic control.** Widths 2, 4, and 8 learned the rule
  $x_{t+1}=3x_t\bmod256$ with reboots every byte. At learning rates
  0.03 and 0.1, each width and seed reached zero errors on 1,024
  held-out targets from two unseen orbits.
- **Text prediction with and without structure.** Dense small models
  in a Wikipedia sweep reproduced the copy baseline on both validation
  slices. A width-10 model with hand-designed routing and a trained
  readout improved over both the copy and constant baselines on two
  further slices. This shows useful prediction from the selected
  input bits; it does not establish that dense training learns to
  route the input or use longer history.

These historical measurements used the trainer versions recorded in the
[experiment log](../LOGBOOK.md), with their settings, seeds, data slices,
and commands.

# Research notes

The companion [research notes](research-notes.md) derive whole-reboot-cycle
and discounted fresh-start estimators. They also cover variance reduction,
logit regularization, and proposals for exact readouts, adaptive lanes,
rollout reuse, and state growth.

# Conclusion

RRT couples a modular byte-state machine to a policy gradient on its
sampled coefficients. A first-hit test makes the computation depend
on the state; the joint score assigns delayed rewards to the draws
that shaped it. The estimator is exact in expectation for a conditional
block objective. The fixed-objective convergence theorem requires
additional assumptions, and the experiments show that accurate
gradients and reliable stopping do not by themselves yield a
useful dense predictor.

# References

- G. H. Mealy (1955), [A Method for Synthesizing Sequential Circuits][mealy],
  *Bell System Technical Journal* 34(5), 1045--1079.
- R. J. Williams (1992), [Simple statistical gradient-following
  algorithms for connectionist reinforcement learning][williams].
- J. Schulman, N. Heess, T. Weber, and P. Abbeel (2015),
  [Gradient Estimation Using Stochastic Computation Graphs][scg].
- H. Robbins and D. Siegmund (1971), [A convergence theorem for non
  negative almost supermartingales and some applications][rs].
- S. J. Reddi, S. Kale and S. Kumar (2018),
  [On the convergence of Adam and beyond][adam].

[mealy]: https://doi.org/10.1002/j.1538-7305.1955.tb03788.x
[williams]: https://doi.org/10.1007/BF00992696
[scg]: https://proceedings.neurips.cc/paper_files/paper/2015/hash/de03beffeed9da5f3639a621bcab5dd4-Abstract.html
[rs]: https://doi.org/10.1016/B978-0-12-604550-5.50015-8
[adam]: https://openreview.net/forum?id=ryQu7f-RZ
