---
title: "Next-byte prediction: computing REINFORCE by products of means"
lang: en
---

**Can we compute the expectation in REINFORCE without sampling a
trajectory?** Yes. Choose a family of matrices that preserves signed bits,
read out eight coordinates, and score them by Hamming distance. Then both
the expected loss and its full gradient are products and sums of small
expectations. For a parameter controlling the probability of applying a
matrix, the gradient simplifies further: it is a linear combination of
the final and average expected predictions.

This is a proposed alternative to the [online trainer](../training.md).
The construction uses a fixed computation budget and a given stream of
observed bytes. We first solve one byte, then account for the state
carried across the stream.

# Read, iterate, predict and carry

Let $x_t\in\{-1,+1\}^n$ be the state before byte $b_t$, with $n\geq8$.
Initialize each coordinate independently with probability
$\sigma(\theta_i)$ of $+1$. Given a budget $T\geq1$, draw a read matrix
from the law indexed by the observed byte, then use $T$ independent
draws from one shared computation law:

$$
z_0=M_{b_t}x_t,\qquad z_k=A_k z_{k-1}\quad(1\leq k\leq T),
\qquad x_{t+1}=z_T.
$$

Use **signed permutation matrices**: each row and column has exactly
one nonzero entry, a sign. Every coordinate of every realized state
remains a sign. For example, take $A_k=D_k P$ for a fixed permutation
$P$ and a diagonal matrix of fresh independent signs. If sign $i$ has
logit $\phi_i$, then

$$
\bar A=\mathbb E[A_k]=
\operatorname{diag}(\tanh(\phi_i/2))P.
$$

The read law can use a different permutation and different logits per
byte. One can also draw a permutation from a learned finite mixture;
average the corresponding matrices with their mixture probabilities.
All draws are independent conditional on the observed stream and fixed
parameters. Reusing the same parameters across steps is allowed.

Let $W$ select eight coordinates. Include the post-read state and the
final state in the average:

$$
q_k=Wz_k,\qquad \bar q=\frac1{T+1}\sum_{k=0}^T q_k.
$$

![The byte-specific mean read matrix feeds T applications of the mean computation matrix. Every expected output contributes to the average; the final mean state continues to the next byte.](figures/next-byte-output-gradients.svg)

For target signs $y$ encoding $b_{t+1}$, use normalized Hamming loss:

$$
\ell_k=\frac{8-y^\top q_k}{16},\qquad
L=\frac1{T+1}\sum_{k=0}^T\ell_k
=\frac12-\frac{y^\top\bar q}{16}.
$$

This is the loss of a uniformly selected iteration in expectation.
For a deterministic prediction, take the sign of each average expected
output, breaking ties toward $+1$. That vote has a different loss.
The prediction can be formed before the next byte arrives.

# Compute the expected loss by multiplying means

Write $m_t=\mathbb E[x_t]$, $B=\mathbb E[M_{b_t}]$ and $F=\bar A$.
Since the incoming state depends only on earlier draws,

$$
\mu_0=Bm_t,\qquad \mu_k=F\mu_{k-1},\qquad m_{t+1}=\mu_T.
$$

The initial mean is $m_{0,i}=\tanh(\theta_i/2)$. Set
$S_T(F)=(I+F+\cdots+F^T)/(T+1)$, where the superscript $T$ denotes
the iteration count and $\top$ denotes transpose. Then

$$
\boxed{J_t=\mathbb E[L]=
\frac12-\frac1{16}y^\top W S_T(F)B m_t.}
$$

One running sum of eight outputs suffices. There is no need to invert
$I-F$, which can be singular. With fixed permutations and independent
signs each mean update costs $O(n)$, so the forward cost is $O(n(T+1))$
per byte. The mean state alone suffices for the next byte.

# Factor the REINFORCE expectation itself

Consider one scalar parameter $\eta$ and the score $s_j$ of the random
choice at step $j$, the derivative of its log probability. For a sign
$S$ with logit $\eta$, $s_j=(S-\tanh(\eta/2))/2$. Scores have mean zero.
Define the **local** expectation

$$
D_\eta=\mathbb E[A_j s_j]=\partial_\eta F.
$$

For the signed permutation example with $\eta=\phi_i$, only row $i$
of $D_\eta$ is nonzero. It is row $i$ of $P$ multiplied by
$(1-\tanh^2(\phi_i/2))/2$. The score and its own matrix must stay
together. Factoring them separately would erase the gradient.

For $1\leq j\leq k$, independence of the other draws gives

$$
\boxed{
\mathbb E[q_k s_j]
= W F^{k-j}\,
\underbrace{\mathbb E[A_j s_j]}_{\text{one local expectation}}\,
F^{j-1}B m_t.}
$$

For $j>k$ this expectation vanishes. Thus, holding the incoming mean
and read law fixed, the shared computation parameter has gradient

$$
\begin{aligned}
\partial_\eta J_t
&=\mathbb E\left[L\sum_{j=1}^T s_j\right]\\
&=-\frac{y^\top W}{16(T+1)}
\sum_{k=1}^T\sum_{j=1}^k F^{k-j}D_\eta F^{j-1}B m_t.
\end{aligned}
$$

This is a product-of-expectations calculation of REINFORCE. It is exact
for the stated objective. For a parameter of the read law, replace
$B$ in the loss's linear term by $\mathbb E[M_{b_t}s_{\mathrm{read}}]$.
For a parameter shared by several choices, add their contributions.

## Evaluate all derivatives in one backward pass

Set $c=-W^\top y/[16(T+1)]$. Starting with $\lambda_T=c$, compute
$\lambda_{j-1}=c+F^\top\lambda_j$ for $j=T,\ldots,1$. Then

$$
\partial_\eta J_t=\sum_{j=1}^T
\lambda_j^\top D_\eta\mu_{j-1},\qquad
\nabla_B J_t=\lambda_0 m_t^\top.
$$

The first expression is linear in the **forward mean states** for fixed
weights and target. Eight observed coordinates alone need not determine
it: a parameter can route a hidden coordinate into an output.
For a fixed permutation the row derivatives above give all sign-logit
gradients in $O(nT)$ time using stored forward states.

For the sum of losses over a given stream, sweep the bytes in reverse.
Add the incoming gradient of future loss with respect to $m_{t+1}$ to
$\lambda_T$, then pass $B^\top\lambda_0$ to the preceding byte. This
also credits earlier reads and the initial logits. Setting that future
gradient to zero at every byte trains only the immediate objective.

# When do just the outputs suffice?

Introduce an independent Bernoulli gate per step: with probability
$p=\sigma(\gamma)$ apply a matrix of mean $C$, otherwise apply $I$.
Hold $C$, the read law and the incoming state distribution fixed with
respect to this local gate logit. The new mean transition is

$$
F=(1-p)I+pC,\qquad
\partial_\gamma F=(1-p)(F-I).
$$

The derivative commutes with $F$, so all $k$ insertion positions in
the product give the same term. Write $r_k=W\mu_k$ and
$\bar r=(T+1)^{-1}\sum_{k=0}^T r_k$. Then

$$
\partial_\gamma r_k=k(1-p)(r_k-r_{k-1}),\quad k\geq1.
$$

Summing telescopes:
$\sum_{k=1}^T k(r_k-r_{k-1})=(T+1)r_T-\sum_{k=0}^T r_k$.
Consequently,

$$
\boxed{\partial_\gamma J_t
=-\frac{1-p}{16}y^\top(r_T-\bar r)
=(1-p)(\mathbb E[\ell_T]-J_t).}
$$

If the last prediction beats the average, gradient descent increases
the probability of active computation. All quantities come from the
mean forward pass. Substituting sampled predictions gives an unbiased
alternative, with no general guarantee of lower variance than REINFORCE.
For eight separate updates, partition the state into eight blocks with
one output bit each and use an independent gate per block. Each logit
gets its own bit's term in the dot product. A byte-specific read
permutation can exchange information between blocks before computation.

**One-bit check.** Start at $+1$, target $+1$, and flip the sign on
an active step. With $p=1/4$ and $T=2$, the mean transition is $1/2$,
so the expected signs are $1,1/2,1/4$. The single-bit error probabilities
are $0,1/4,3/8$. Their average is $5/24$, and the logit derivative is
$(3/4)(3/8-5/24)=1/8$. Direct differentiation of
$[p+2p(1-p)]/3$ gives the same result.

# Can we keep the triangular matrices?

Yes, with a different loss or a larger mean state. Integer triangular
updates can leave the sign cube. Thresholding the mean then fails:
the constant $+1$ and a random variable equal to $-1$ or $3$ with
equal probability have the same mean and different sign errors.

## Keep Hamming loss with a randomized decoder

On a bounded stream segment, a deterministic scale can put every score
in $[-1,1]$. For example, let $U$ be the upper triangular matrix of ones
on and above the diagonal. Starting from signs, after $j$ read or
computation multiplications we have $|z|\leq U^j\mathbf 1$ coordinatewise
by induction. If at most $H$ multiplications occur before a reset, choose
$d=U^H\mathbf 1$. Use the same scale at every step in this segment.
Select eight coordinates of $z_i/d_i$ and emit each bit as $+1$ with
probability $(1+z_i/d_i)/2$. The bit's conditional mean is $z_i/d_i$.
Replacing $W$ by $W\operatorname{diag}(1/d_i)$ therefore restores all
the first-moment Hamming formulas, including the gate identity. The
readout randomness must not affect the state. A loose worst-case scale
can make the emitted bits nearly fair, so this is an exact construction
with a potential cost in prediction quality.

## Keep an unbounded linear readout with squared loss

For another exact alternative, take eight real scores $q_k=Wz_k$ and use
average squared distance to the eight target signs. Propagate

$$
\xi_k=\mathbb E[z_k\otimes z_k],\qquad
\xi_k=\mathbb E[A_k\otimes A_k]\,\xi_{k-1}.
$$

Apply the same lift to the read matrix and the carried state. The loss
$\|Wz_k-y\|^2$ is linear in $(1,z_k,z_k\otimes z_k)$, so the same
factorization works with local terms $\mathbb E[(A_k\otimes A_k)s_k]$.
The lifted state has $1+n+n^2$ coordinates. This scores the average of
squared distances. Squaring the time-averaged prediction additionally
requires cross-time moments; append a running sum to the state before
lifting. Squaring only the *expected* prediction omits its variance.

Three limits matter when choosing between these models:

- **Reusing one draw.** Fresh draws justify each factorization above.
  [Independent entries in a unit upper triangular matrix](input-matrix-powers.md)
  also permit reuse for first moments. That exception does not generally
  extend to second moments or signed permutations. A single random flip
  applied twice always restores the bit.
- **Stopping early.** A fixed cap bounds work. It does not by itself
  justify a product of means when the state determines which steps run.
  A [small control subsystem](backward-stopping.md) can retain the
  necessary first-hit probabilities.
- **Memory and mixing.** Signed permutations preserve each realized bit
  up to sign and routing. A fixed permutation gives each output only
  one predecessor per step. Random routing mixes coordinates in the
  mean, but the expected update stays linear. If every sign mean has
  magnitude at most $\rho<1$, each ungated computation step contracts
  the maximum absolute mean according to
  $\|F\mu\|_\infty\leq\rho\|\mu\|_\infty$. Long computations can erase
  predictive information. Exact gradients alone do not ensure useful
  long-term memory.

The simplest comparison would hold the byte stream and read matrices
fixed, vary $T$, and measure both Hamming loss and the norm of the
carried mean. Compare the exact gradient with the sample mean of
REINFORCE before evaluating whether extra computation helps prediction.
