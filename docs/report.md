---
title: "Reinforced Random Transition"
subtitle: "An online generative model of bytes with exact REINFORCE updates"
lang: en
numbersections: true
abstract: |
  Read a byte with a random matrix, iterate a shared transition law for
  a bounded number of steps, average the predicted byte distributions,
  and carry the final state to the next read. We choose matrices that
  route probability mass between finitely many states. This makes the
  probability of the observed byte and the expectation in REINFORCE
  computable by products of matrix means. The resulting training rule
  needs no sampled trajectories. We derive the per-byte update, extend
  credit over a bounded stream segment, and give a numerical example,
  a sparse design and tests for an implementation.
---

# What should a byte predictor learn?

Suppose the next byte is equally likely to be `00` or `FF` in hexadecimal.
Every individual bit is fair. An independent-bit predictor that gets all
eight marginal probabilities right assigns each possible byte probability
$1/256$. It spends **eight bits per byte**. A predictor that knows the two
possible bytes spends **one**. Both have four expected wrong bits for any
fixed guess. Hamming distance alone cannot distinguish them.

This motivates three decisions:

1. Predict a distribution on all 256 bytes and minimize the negative log
   probability of the byte actually observed.
2. Keep the random matrix computation, but choose a family for which the
   probability of a complete byte is a linear readout of a mean state.
3. Predict before seeing the target. When it arrives, compute the exact
   score-function update for the objective being optimized, then use the
   observed byte as the next input.

**Status.** This report specifies a proposed model. The existing
[`rrt online` trainer](training.md) samples byte coefficients modulo 256,
uses a shared deadline and scores matching bits. Its derivations,
convergence assumptions and experiments remain in the
[byte-state report](byte-state-report.md). Those measurements do not
establish likelihood or compression results for this proposal.

## A stream defines the timing

Let $b_0,\ldots,b_N$ be a stream in $\mathcal B=\{0,\ldots,255\}$.
We condition on the first byte. At position $t$ the model has read
$b_0,\ldots,b_t$ and must announce $p_t(a)$ for every $a\in\mathcal B$.
Only then may it observe $y_t=b_{t+1}$. For a frozen model the joint law is

$$
\Pr_\theta(b_1,\ldots,b_N\mid b_0)
=\prod_{t=0}^{N-1}p_\theta(b_{t+1}\mid b_0,\ldots,b_t).
$$

Each factor sums to one, so summing out the last byte and working
backward proves normalization. To generate from scratch one can assign
$b_0$ a uniform prior, adding eight bits to the total cost.

Define the loss in nats and its average in bits per byte (BPB):

$$
\ell_t=-\log p_t(y_t),\qquad
\mathrm{BPB}_N=\frac{\sum_{t=0}^{N-1}\ell_t}{N\log 2}.
$$

Natural logs are used for differentiation. Eight BPB is the uniform
baseline. With online updates, score the **saved pre-update probability**.
The product still defines a sequential distribution if the update rule
uses only the prefix. Its cost measures the adaptive predictor, distinct
from the likelihood of one final frozen parameter vector.

![The first forecast is formed after reading A. The arriving B scores that forecast before B becomes the next input.](figures/generative-stream.svg)

# A matrix family closed under expectation

## A random transition moves one token

Take $n$ internal states. A sampled state $X$ is a basis column $e_i$.
A sampled routing matrix $R$ sends each column to a single destination:

$$
R e_i=e_{J_i},\qquad
\Pr(J_i=j)=P_{ji},\qquad P_{ji}\geq0,\quad\sum_j P_{ji}=1.
$$

Several columns may choose the same destination. This permits forgetting
and overwriting state. The mean matrix $\mathbb E[R]=P$ is column
stochastic. For a categorical logit vector $\theta_{\cdot i}$ on an
allowed destination set $\mathcal D_i$,

$$
P_{ji}=\frac{\exp\theta_{ji}}
{\sum_{h\in\mathcal D_i}\exp\theta_{hi}}\quad(j\in\mathcal D_i),
\qquad P_{ji}=0\quad(j\notin\mathcal D_i).
$$

Every column must have at least one allowed destination. A deterministic
column has one. Two choices need just one Bernoulli logit. Compute the
softmax after subtracting the column maximum for numerical stability.

If $X$ has distribution $m$, its mean is exactly $m$. For a fresh $R$
independent of $X$,

$$
\Pr(RX=e_j)=\sum_i P_{ji}m_i,\qquad
\mathbb E[RX]=P m.
$$

This is the law of total probability written as a matrix product.
The vector of means contains the complete distribution of this one
token. Means of arbitrary integer coordinates do not usually have that
property. This choice trades the very large implicit state space of
[triangular machines](research/input-matrix-powers.md) for an explicit
state space we can sum over.

![A routing column chooses one destination on a sampled path. The mean column splits mass across both destinations and preserves the total.](figures/generative-routing.svg)

## The read, computation and emission matrices

Use column vectors throughout. The superscript $\top$ is transpose;
$T$ is an integer budget. The parameters specify:

- An initial distribution $m_0$ on $n$ states, fixed or learned.
- A read matrix $B_b=\mathbb E[M_b]$ of size $n\times n$ for each
  observed byte $b$.
- A shared computation matrix $F=\mathbb E[A]$ of size $n\times n$.
- An emission matrix $E$ of size $256\times n$. Column $i$ is the
  distribution of the emitted byte in state $i$.

All four objects are nonnegative and each column sums to one.
The read and compute matrices describe fresh random routings. $E$ can
equivalently be regarded as the mean of a rectangular random routing.
All distributions are fixed during a forecast. Draws at distinct uses
are independent conditional on the input prefix and parameters. Reusing
logits is essential for learning a shared rule; reusing a sampled matrix
is a different model.

At the start of byte $t$, $m_t$ summarizes the preceding bytes. For a
fixed budget $T$ compute

$$
\begin{aligned}
u_0 &= B_{b_t}m_t,\\
u_k &= F u_{k-1} \qquad (1\leq k\leq T),\\
\bar u &= \frac1{T+1}\sum_{k=0}^{T}u_k,\qquad
m_{t+1}=u_T,\\
q_t &= E\bar u,\qquad
p_t=(1-\varepsilon)q_t+\frac{\varepsilon}{256}\mathbf 1 .
\end{aligned}
$$

Here $0<\varepsilon<1$ is a fixed uniform mixture weight. In particular
$p_t(y)\geq\varepsilon/256$, even when the graph cannot reach an emitter
of $y$. The worst loss is $\log(256/\varepsilon)$ nats. A structurally
unreachable target still supplies no gradient through $q_t$; include a
trainable full-support emission or backoff path.

![Read once, multiply T times, average all T plus one states for emission and carry the final state only.](figures/generative-mean-pass.svg)

Define $S_T(F)=(I+F+\cdots+F^T)/(T+1)$. The entire next-byte law is

$$
\boxed{p_t=(1-\varepsilon)E S_T(F) B_{b_t}m_t
+\varepsilon\mathbf1/256.}
$$

The sum includes the prediction immediately after reading. $T=0$
removes the compute phase. Accumulate the states as they are produced;
there is no matrix inversion or need to form a power. Applying $E$ once
to $\bar u$ is equivalent to averaging $T+1$ output distributions.

## Exactly which generative process does this describe?

The recurrent state used by the predictor is the **probability vector**
$m_t$. A useful sampling interpretation for one forecast is:

1. With probability $\varepsilon$, emit a uniform byte. Otherwise draw
   an initial token from $m_t$, read with $M_{b_t}$ and choose an
   independent $K$ uniformly from $0,\ldots,T$.
2. Run $K$ random transitions and emit from the resulting column of $E$.
3. In either case, carry the deterministic vector $F^T B_{b_t}m_t$.
   For generation, feed the emitted byte back through the next read.

Marginalizing step 1 and step 2 gives exactly $p_t$. In practice, generate
by drawing directly from $p_t$. A sampled token is an auxiliary variable
for the current prediction. If a particular hidden token were retained
across bytes and observed through its outputs, those observations would
change its posterior distribution. The carry above would then require
filtering. Specifying the vector as the recurrent state avoids that
ambiguity.

The loss is the **log of a mixture**. For branch probabilities
$p_k(y)=(1-\varepsilon)e_y^\top E u_k+\varepsilon/256$, convexity gives

$$
-\log\left(\frac1{T+1}\sum_k p_k(y)\right)
\leq \frac1{T+1}\sum_k -\log p_k(y).
$$

The right side rewards every iteration for predicting the target on its
own. The left scores the actual predictive distribution. This distinction
is absent for the affine [Hamming objective](research/next-byte-output-gradients.md).

# Deriving the generative REINFORCE update

## The score of a local decision

For a Bernoulli choice $G$ with $p=\sigma(\gamma)$,

$$
\log\Pr(G)=G\gamma-\log(1+\exp\gamma),\qquad
\partial_\gamma\log\Pr(G)=G-p.
$$

For a categorical choice $J$ in column $i$, differentiate the log
softmax to obtain

$$
\partial_{\theta_{ji}}\log P_{Ji}=\mathbf1_{\{J=j\}}-P_{ji}.
$$

Both scores have conditional mean zero before the draw. If only the
visited column is sampled, all unvisited columns have zero score. If an
entire matrix is sampled, the unused independent columns integrate out.

## Which reward yields the likelihood gradient?

For now fix the incoming distribution $m_t$ and target $y$. Let $\omega$
be the random read, depth, transitions and emission of the **model
branch** without uniform smoothing. Its discrete law is $\pi_\theta$.
Let $R_y(\omega)=\mathbf1_{\{\text{emitted byte}=y\}}$. Then

$$
q_t(y)=\sum_\omega\pi_\theta(\omega)R_y(\omega),\qquad
p_t(y)=(1-\varepsilon)q_t(y)+\varepsilon/256.
$$

At finite $T$ the sum is finite. Use
$\nabla\pi_\theta=\pi_\theta\nabla\log\pi_\theta$ on the fixed positive
support, followed by the derivative of the logarithm:

$$
\nabla q_t(y)
=\mathbb E_\pi[R_y(\omega)\nabla\log\pi_\theta(\omega)].
$$

$$
\boxed{\displaystyle
\nabla\ell_t
=-\frac{1-\varepsilon}{p_t(y)}
\mathbb E_\pi\!\left[R_y(\omega)
\sum_j\nabla\log\pi_\theta(a_j\mid h_j)\right].}
$$

Here $h_j$ is the history before choice $a_j$. The sum includes all
parameterized choices on the trajectory. This is the
[REINFORCE identity](https://doi.org/10.1007/BF00992696) for the hit
probability, multiplied by the log-loss derivative. The denominator is
the exact probability announced before observing $y$. Replacing it by
a sample frequency produces a ratio estimator that can be biased or
undefined. Using the same scalar $-\log p_t(y)$ as a reward on every
sample would multiply a mean-zero score by a constant.

Equivalently, when $q_t(y)>0$ the **ascent** direction is

$$
\nabla\log p_t(y)=
\frac{(1-\varepsilon)q_t(y)}{p_t(y)}
\mathbb E_\pi[\nabla\log\pi_\theta(\omega)\mid R_y=1].
$$

The prefactor is the posterior probability that the model branch
explained the byte. The remaining expectation credits decisions on
successful paths. We can compute it without rejecting unsuccessful
samples.

## Products of expectations, including the score

Let $\eta$ be a scalar computation parameter and $s_j$ the score of
the $j$th routing draw with respect to $\eta$. It is convenient here
to sample the whole routing matrix. Define

$$
D_\eta=\mathbb E[A_j s_j]=\partial_\eta F.
$$

The matrix and **its own** score must be averaged together. Multiplying
$\mathbb E[A_j]$ by $\mathbb E[s_j]$ would give zero. All other draws
factor by independence. Conditional on $K=k$, for $1\leq j\leq k$,

$$
\boxed{\mathbb E[R_y s_j\mid K=k]
=e_y^\top E F^{k-j}D_\eta F^{j-1} B_{b_t}m_t.}
$$

To see this, first average the emitted indicator given the final token,
giving row $e_y^\top E$. Average later matrices from left to right,
then the scored pair, then earlier matrices and the initial token.
For a single column logit $\eta=\theta_{ri}$ of $F$ the local matrix is

$$
D_\eta=F_{ri}(e_r-F_{\cdot i})e_i^\top.
$$

Only column $i$ changes; its derivative sums to zero. This follows by
multiplying the categorical score by the destination basis vector and
averaging. Summing the position of the scored draw and averaging depths
gives the full local computation contribution:

$$
\partial_\eta\ell_t=
-\frac{1-\varepsilon}{(T+1)p_t(y)}
\sum_{k=1}^T\sum_{j=1}^k
e_y^\top E F^{k-j}D_\eta F^{j-1}u_0.
$$

For a read parameter insert $\partial_\eta B_{b_t}$ in place of $B_{b_t}$.
For an emission parameter replace $E$ by $\partial_\eta E$. Sum all
occurrences of a shared parameter. The next section evaluates these
expressions in one reverse sweep, avoiding the double loop.

![The earlier factors supply the state before a draw, the draw and score stay together, and a backward vector measures the effect of the chosen destination.](figures/generative-credit.svg)

# One forward pass and one backward pass

## Reverse the mean recurrence

Write $B=B_{b_t}$ and let $d$ be the derivative of later losses with
respect to the carried state $m_{t+1}$. Set $d=0$ for a single target.
We use gradients of the **loss** and subtract them in the update. Define

$$
g=-\frac{1-\varepsilon}{p_t(y)}e_y,\qquad
c=\frac{E^\top g}{T+1}.
$$

The output differential is $dq_t=(dE)\bar u+E\,d\bar u$, so the
emission matrix gradient is $g\bar u^\top$ and each $u_k$ receives
the same direct gradient $c$. For a transition,

$$
du_k=(dF)u_{k-1}+F\,du_{k-1}.
$$

Multiplying by the downstream derivative $\lambda_k^\top$ gives an
outer product for $F$ and a transpose multiplication for the preceding
state. Thus

$$
\begin{aligned}
\lambda_T &= c+d,\\
\lambda_{k-1} &= c+F^\top\lambda_k
                      \qquad(k=T,\ldots,1),\\
G_F &=\sum_{k=1}^T\lambda_k u_{k-1}^\top,\qquad
G_B=\lambda_0 m_t^\top,\\
G_E &=g\bar u^\top,\qquad
\nabla_{m_t}\mathcal L &= B^\top\lambda_0 .
\end{aligned}
$$

Here $G_P$ denotes this byte's contribution to the derivative with
respect to the entries of $P$. For $d=0$, expanding the recurrence gives
$\lambda_j=\sum_{k=j}^T(F^\top)^{k-j}c$. Substituting into $G_F$ and
contracting with $D_\eta$ recovers the double sum exactly. Reverse
differentiation of the means and integration of the REINFORCE estimator
are two evaluations of the same gradient.

## Turn matrix derivatives into valid probability updates

For each column of each learned matrix, apply the softmax derivative:

$$
\boxed{
\frac{\partial\ell}{\partial\theta_{ji}}
=P_{ji}\left(G_{P,ji}-\sum_h P_{hi}G_{P,hi}\right).}
$$

This subtracts the probability-weighted average destination cost.
The derivatives in a column sum to zero. For a transition with incoming
mass $u_i$ and downstream gradient $\lambda$, the contribution is
$u_iP_{ji}(\lambda_j-\sum_h P_{hi}\lambda_h)$. It is zero when the
source is unoccupied or every destination has the same future cost.
For the emission logits the formula becomes

$$
\partial_{\theta^E_{ai}}\ell_t=
\frac{(1-\varepsilon)\bar u_i E_{yi}}{p_t(y)}
\left(E_{ai}-\mathbf1_{\{a=y\}}\right).
$$

Each state receives the familiar categorical loss gradient weighted by
its share of the explanation of $y$. This is also a convenient stable
form: the weights sum to at most one. The initial logits, if learned,
use the same single-column rule on the gradient entering $m_0$.

## A parameter learnable from the outputs alone

Suppose $F=(1-p)I+pC$ where $p=\sigma(\gamma)$ decides whether to
compute or skip. Keep $C,B,E,m_t$ fixed in this partial derivative.
Then $\partial_\gamma F=(1-p)(F-I)$ commutes with $F$. Define
$r_k=e_y^\top E u_k$ and $\bar r=q_t(y)$. Differentiating the $k$
identical factors gives

$$
\partial_\gamma r_k=k(1-p)(r_k-r_{k-1})\quad(k\geq1).
$$

The weighted differences telescope to $(T+1)(r_T-\bar r)$. Therefore

$$
\boxed{\partial_\gamma\ell_t=
-\frac{(1-\varepsilon)(1-p)}{p_t(y)}(r_T-\bar r).}
$$

If the last iteration gives more probability to the target than the
average, gradient descent increases the compute probability. The
probability gradient is linear in the outputs. The **log-loss** gradient
also needs the reciprocal target probability. General transition logits
require the hidden occupancies and downstream values above. When later
bytes contribute credit, the gate additionally receives
$d^\top(\partial_\gamma F^T)u_0$ through the carry.

# Online operation

## A precise one-target update

Use a fixed learning rate $\eta>0$ for the following specification.
An optimizer can replace plain gradient descent without changing which
gradient is supplied. Use two parameter versions only conceptually:
finish every derivative with the old parameters before mutating them.

```text
m = initial distribution
b = first observed byte, or finish if the stream is empty
while true:
    B, F, E = mean matrices under current logits for b
    u[0] = B m
    for k = 1 .. T: u[k] = F u[k-1]
    a = sum(u[0..T]) / (T+1)
    p = (1-epsilon) E a + epsilon / 256 in each coordinate
    announce p
    y = next observed byte, or finish at EOF
    accumulate -log2(p[y]) and increment target count
    g = -(1-epsilon) one_hot(y) / p[y]
    c = transpose(E) g / (T+1)
    lambda = c
    G_F = 0
    for k = T .. 1:
        G_F += outer(lambda, u[k-1])
        lambda = c + transpose(F) lambda
    G_B = outer(lambda, m)
    G_E = outer(g, a)
    convert all contributions to logits and sum tied parameters
    update logits by subtracting eta times the loss gradient
    m = u[T]                 # computed with the old logits
    b = y                    # teacher forcing
```

The first distribution can be fixed, for example uniform. If learned,
also differentiate its initialization on the first step of a fresh
sequence. EOF leaves the last forecast unscored. With fewer than two
observed bytes there is no training target. At a document boundary,
either reset and start a new conditional stream or explicitly model a
separator. Do not silently train on an unrelated document's first byte.

This algorithm computes the exact derivative **conditional on the
incoming vector**. The carry preserves information, but no derivative
crosses an update boundary. Calling this a full-history gradient would
overstate what was computed.

## Delayed credit over a block

To learn decisions that only help later bytes, freeze logits for $H$
consecutive targets. Continue announcing and scoring one distribution
at a time. Save the forward states, then reverse the bytes as well as
the $T$ inner transitions. At the end set $d=0$; after each byte set
$d\leftarrow B^\top\lambda_0$ for its predecessor. Accumulate all logit
derivatives before applying one update.

For a block starting at $s$ with $h\le H$ actual targets, this is exactly
the gradient of

$$
\mathcal L_{s,h}(\theta;m_s)=
-\frac1h\sum_{t=s}^{s+h-1}\log p_\theta(b_{t+1}\mid m_s,b_s,\ldots,b_t).
$$

Divide the gradient by $h$, including for a short final block. Carry
the final vector forward and detach it. $H=1$ recovers the preceding
algorithm. A block covering an entire sequence with a differentiated
initial distribution gives the full fixed-parameter sequence gradient.
For shorter blocks this is truncated credit, even when the forward
context spans many blocks. No stationary-stream or convergence claim
is needed for the conditional gradient identity.

## Generation and scoring

For generation freeze the learned parameters, read a seed prefix through
the same recurrence, sample the next byte from $p_t$, and feed that byte
back as the next input. Continue for a requested length. There is no
intrinsic end-of-stream symbol among the 256 byte values. Sampling at
temperature one realizes the law used for scoring; greedy decoding does
not. A uniform mixture can generate invalid UTF-8, so treat results as
bytes unless decoding is explicitly part of the application.

For a resumable online run, save the parameters, optimizer state, carried
vector, pending input byte, stream offset, target count and cumulative
loss at an update boundary. If checkpointing mid-block, also preserve
the frozen parameters and enough forward history to finish the backward
pass or replay the block. A sampling generator additionally needs its
random generator state.

# Worked example: credit for a switch

Use two states, $A$ and $B$, emitting bytes `41` and `42` respectively.
Let the read of `41` route all mass to $A$. At each of two computation
steps flip states independently with probability $p=1/4$. Thus

$$
u_0=\binom10,\quad
F=\begin{pmatrix}3/4&1/4\\1/4&3/4\end{pmatrix},\quad
u_1=\binom{3/4}{1/4},\quad u_2=\binom{5/8}{3/8}.
$$

For the target `42`, the three unsmoothed probabilities are $0,1/4,3/8$.
Their mean is $5/24$. The carried state is $(5/8,3/8)^\top$.
Choose $\varepsilon=1/257$ for this example:

$$
p_t(\texttt{42})=\frac{256}{257}\frac5{24}+\frac1{257\cdot256}
=\frac{40963}{197376}\simeq 0.207538.
$$

The target costs about $2.26855$ bits. The local gate derivative in nats is

$$
\partial_\gamma\ell_t=
-\frac{(256/257)(3/4)(3/8-5/24)}{p_t(\texttt{42})}
=-\frac{24576}{40963}\simeq-0.599956.
$$

We can verify the expectation directly. At depth zero no path hits.
At depth one a flip hits with probability $p$ and score $1-p$.
At depth two exactly one flip hits; the two orders have combined
probability $2p(1-p)$ and score $1-2p$. Averaging the successful scores
weighted by their path probabilities gives

$$
\mathbb E[R_y s]=
\frac{p(1-p)+2p(1-p)(1-2p)}{3}
=\frac18.
$$

This equals $(1-p)(3/8-5/24)$. Multiplying by
$-(1-\varepsilon)/p_t(y)$ yields the same loss derivative. The negative
sign increases the flip logit under gradient descent. A single reused
flip draw would always return to $A$ after two steps, changing the
probability and the gradient.

# A concrete design to test

## Start from a bigram and add memory deliberately

With $n=256$, $B_b=e_b\mathbf1^\top$ and $F=I$, the prediction before
smoothing is exactly column $b$ of $E$. This is a trainable bigram
model. It is an essential control because it tests byte indexing,
normalization and learning without any hidden temporal credit.

For a first recurrent variant, keep one state per byte and allow a
column of $B_b$ to retain the old state $i$ or write the current byte:

$$
B_b e_i=(1-\rho_{bi})e_i+\rho_{bi}e_b,\qquad
\rho_{bi}=\sigma(\beta_{bi}).
$$

If $i=b$, combine the two identical destinations. That gate has zero
derivative. The remaining read gradient is particularly cheap:

$$
\partial_{\beta_{bi}}\ell
=m_{t,i}\rho_{bi}(1-\rho_{bi})(\lambda_{0,b}-\lambda_{0,i}).
$$

Use a shared compute gate with $C$ a learned column-stochastic matrix,
and an unconstrained categorical emission per state. An illustrative
initialization is $\rho=0.9$, $p=0.1$, $T=2$, $\varepsilon=10^{-3}$,
$H=16$, with $m_0$ uniform. Initialize columns of $E$ and $C$ with small
distinct logit perturbations. Identical emission columns would make
every state equally useful initially and yield zero immediate transition
gradient. These are starting choices for an experiment.

This state remembers a distribution over possible earlier bytes. It has
no dedicated state for an ordered pair. To test pair memory, allocate a
state for each pair $(i,j)$ and route it to $(j,b)$ on reading $b$.
With $F=I$ this realizes a trigram predictor after warm-up. Its emission
table has $256^3$ entries. Comparing these controls reveals whether a
smaller learned routing model uses more than the current byte.

## Cost and numerical checks

Let $s_B,s_F,s_E$ count nonzero entries in the active read, compute
and emission matrices. When gradients are evaluated only on permitted
edges, a forward and reverse pass cost
$O(s_B+Ts_F+s_E+n(T+1)+256)$ per target. Store $O(H(T+1)n)$ forward
values for a block, in addition to model and optimizer storage. Dense
read matrices for every byte would require $256n^2$ entries; the
retain-or-write design uses $256n$ logits. With dense $C,E$ and one
compute gate at $n=256$, the example has $196\,609$ stored logits,
including redundant diagonal read gates and softmax offsets.

Use stable column normalizations and monitor the minimum probability,
column sums, state mass and finiteness of gradients. The mixture is part
of the model, so use it consistently during training, evaluation and
generation. Avoid clipping just the logged probability while retaining
the unclipped derivative.

## What repeated computation can and cannot add

At a fixed budget the carry for byte $b$ is a single stochastic matrix
$F^T B_b$. The readout is another, $E S_T(F)B_b$. Thus an unrestricted
family with separate carry and output tables can precompute both.
Repetition provides parameter sharing and a controllable depth; it
does not by itself prove greater expressivity. If repeated applications
of $F$ mix quickly, distinct inputs may produce nearly identical final
states even while the early readouts remain informative.

For a state-dependent stop, one exact option is to make marked states
absorbing and force a final readout at $T$. Then the last distribution
is the distribution of the state at the first hit or the cap. Averaging
all states scores a different mixture because a hit contributes at
every subsequent time. A separate flag can distinguish a timeout from
a hit. For control and computation states with different roles, see
[backward first-hit probabilities](research/backward-stopping.md) and
the [stopped NAND construction](research/triangular-nand.md). This
report's fixed-depth derivation assumes no sample-dependent renormalizing
of the number of readouts.

# Numerical verification and evaluation

## A two-target gradient check

For a reproducible check of the derivation, use states 0 and 1. Specify
each two-state transition by its row of destination-1 probabilities;
the other row is its complement. Start with mass $0.35$ on state 1.
Use read rows $(0.2,0.8)$ and $(0.7,0.12)$ for two successive inputs,
and the same compute row $(\sigma(\gamma),0.64)$ throughout. Set
$\varepsilon=0.01$. The emission rows for the two distinct target bytes
are $(0.16,0.4)$ and $(0.24,0.02)$; put the remaining column mass on
a third byte. Differentiate the **sum** of both losses.

For each $T=0,\ldots,4$ and $\gamma\in\{-2,-0.8,0.4,1.2\}$, enumerate
the initial token, reads and compute paths. Whenever a path leaves
source 0 on a compute step, add its destination index minus
$\sigma(\gamma)$ to its score, including self-transitions. At each depth
multiply the accumulated score by path mass and target emission probability.
Average depths for each target and apply the log-loss factor. Continue
paths from depth $T$ without conditioning on the emitted byte.

In a double-precision calculation over these 20 cases, the maximum
absolute difference between this score sum and the scalar reverse
recurrence was below $10^{-14}$. Centered finite differences of the
two-target loss with logit step $10^{-5}$ agreed with the reverse
derivative within $4\times10^{-11}$. These checks test the equations
on a small example; no corpus was used.

## Tests for an implementation

1. **Enumerate a tiny machine.** Sum every depth, read choice, path and
   emission on two or three states. Compare total mass, $p_t(y)$, the
   score expectation, the reverse pass and centered finite differences.
   Include a tied logit, $T=0$, a deterministic transition and a target
   reached only by smoothing.
2. **Check delayed credit.** Hold the first readout constant across
   states and let the second byte distinguish them. A parameter affecting
   only the first carry should have zero immediate gradient and nonzero
   two-byte gradient. Compare the block calculation with a perturbation
   that reruns both predictions from the same initial vector.
3. **Check causality.** Replace the suffix after a given prefix. The
   distribution already announced for that prefix must stay identical.
   Confirm uninterrupted and resumed runs score the same targets once.
4. **Measure predictive value.** On one fixed byte sequence compare
   uniform, smoothed unigram, bigram, the recurrent model with $T=0$
   and the same model with additional steps. Sweep $H$ independently.
   Record BPB, processed bytes per second, memory and the fraction of
   probability supplied by smoothing. Report adaptive stream scores
   separately from frozen held-out scores with a specified warm-up.

The proposed algorithm removes Monte Carlo variance from the conditional
gradient. It still faces uncertainty in the stream, limited state
capacity, nonconvex optimization and credit lost at block boundaries.
The empirical question is whether learned retention and repeated routing
lower held-out BPB enough to justify their cost over a bigram.

# Further reading

- R. J. Williams (1992), [Simple statistical gradient-following algorithms
  for connectionist reinforcement learning](https://doi.org/10.1007/BF00992696):
  the likelihood-ratio estimator.
- J. Schulman et al. (2015), [Gradient Estimation Using Stochastic
  Computation Graphs](https://proceedings.neurips.cc/paper_files/paper/2015/hash/de03beffeed9da5f3639a621bcab5dd4-Abstract.html):
  credit assignment through stochastic choices.
- T. Gneiting and A. E. Raftery (2007), [Strictly Proper Scoring Rules,
  Prediction, and Estimation](https://doi.org/10.1198/016214506000001437):
  why logarithmic scoring rewards calibrated distributions.
- [Research notes](research/README.md): the supporting matrix, stopping
  and gradient calculations and extensions to longer credit horizons.
