---
title: "Backward computation at a given stopping time"
lang: en
---

**What can we infer from knowing that RRT stopped after exactly $k$
multiplications?** The stopping time tells us something about the matrices
that were drawn. We can use that information to compute an expected reward
or sample a compatible trajectory. The key is to work backward from the
stopping condition, keeping track of the probability of *first* reaching it.

This note proposes an integer model extending the
[stopped triangular NAND gate](triangular-nand.md). The
[current trainer](../training.md) uses byte arithmetic. The results below
concern the proposed model and assume a finite horizon for training.

# One byte, two parts of the state

Start the stream with independent signs of probabilities
$\Pr(x_i=1)=\sigma(\theta_i)$, where $\sigma$ is the logistic function.
Read byte $b$ by drawing a byte-specific matrix $M_b$ and setting
$\binom{v_0}{h_0}=M_b x$. In what follows we condition
on this realized post-read state. At every computation step draw a fresh
matrix, independently of the past:

$$
\begin{pmatrix}v'\\h'\end{pmatrix}
=
\begin{pmatrix}A&B\\0&C\end{pmatrix}
\begin{pmatrix}v\\h\end{pmatrix}
=
\begin{pmatrix}Av+Bh\\Ch\end{pmatrix}.
$$

Both matrix families are unit upper triangular over the integers. Each
entry strictly above the diagonal is an independent sign with its own
logit. The computation law is shared across steps. Thus $A,B,C$ are
independent, even if some logits are tied. Write $\bar A=\mathbb E[A]$
and likewise for the other blocks. A sign of logit $\theta$ has mean
$\tanh(\theta/2)$.

The control state $h\in\mathbb Z^m$ determines when to stop. The remaining
state $v\in\mathbb Z^d$ can use the control coordinates, but cannot affect
them. Test before each multiplication, including the first:

$$
\tau=\inf\{j\geq 0:h_j\in S\},\qquad q(h)=\mathbf 1_{\{h\notin S\}}.
$$

At a hit, score the prediction against the next byte with reward $R(v,h)$
and carry the stopped state into the next read. For now, $k$ denotes an
exact first-hit time. We handle a computation deadline separately below.

# What goes backward?

For a known draw $M=I+N$ of dimension $n=d+m$, we have $N^n=0$ and

$$
M^{-1}=\sum_{\ell=0}^{n-1}(-N)^\ell.
$$

This reconstructs a predecessor exactly given the successor and the draw.
For a known terminal condition $u^\top h'=s$, its preimage under $C$ is
$(C^\top u)^\top h=s$. The transpose thus moves a linear test backward.
Neither operation supplies the probability of the preceding draws.

At a fixed horizon with no selection, independence gives
$\mathbb E[M_k\cdots M_1]=\bar M^k$. Conditioning on $\tau=k$ generally
breaks this identity: a path must avoid $S$ at **every earlier test**.
To account for that restriction, propagate two functions backward:

$$
\begin{aligned}
H_j(h)&=\Pr_h(\tau=j),\\
G_j(v,h)&=\mathbb E_{v,h}
  [R(v_j,h_j)\mathbf 1_{\{\tau=j\}}].
\end{aligned}
$$

For zero remaining steps, $H_0=1-q$ and $G_0=H_0R$. For one more step,
condition on the first draw:

$$
\begin{aligned}
H_{j+1}(h)&=q(h)\mathbb E_C[H_j(Ch)],\\
G_{j+1}(v,h)&=q(h)\mathbb E_{A,B,C}[G_j(Av+Bh,Ch)].
\end{aligned}
$$

The factor $q$ discards paths that already stopped. For $H_k(h)>0$,

$$
\boxed{\mathbb E_{v,h}[R(v_\tau,h_\tau)\mid\tau=k]
=\frac{G_k(v,h)}{H_k(h)}.}
$$

For $H_k=0$ the conditional reward is undefined. The recursions still
give zero mass and zero reward contribution.

# Eliminate the large state from the table

Suppose $R(v,h)=w^\top v+r(h)$. Every backward step preserves the form

$$
G_j(v,h)=a_j(h)^\top v+b_j(h).
$$

Initialize $a_0=H_0w$, $b_0=H_0r$. Substituting the affine form into the
recurrence and averaging $A,B$ independently of $C$ gives

$$
\begin{aligned}
a_{j+1}(h)&=q(h)\bar A^\top\mathbb E_C[a_j(Ch)],\\
b_{j+1}(h)&=q(h)\mathbb E_C
   [a_j(Ch)^\top\bar B h+b_j(Ch)].
\end{aligned}
$$

In fact $a_j(h)=H_j(h)(\bar A^\top)^j w$ by induction. Thus for a given
first-hit time only **two scalars per control state**, $H_j$ and $b_j$,
are needed in addition to one shared vector per layer:

$$
\boxed{\mathbb E[R\mid v,h,\tau=k]
=w^\top\bar A^k v+\frac{b_k(h)}{H_k(h)}.}
$$

The first term is the product-of-means trick. The second accounts for
information injected from the control path, including any terminal $r(h)$.
Replacing $h_j$ by $\bar C^j h_0$ in that term would ignore selection.

For a squared prediction error $R=-\|Pv-y\|^2$, store a quadratic form,
a vector and a scalar at each control state. For example, the quadratic
coefficient $Q_j$ of $v^\top Q_j(h)v$ updates as

$$
Q_{j+1}(h)=q(h)\mathbb E_{A,C}[A^\top Q_j(Ch)A].
$$

This uses second moments of $A$; replacing both occurrences by $\bar A$
would lose variance. More generally, substituting $Av+Bh$ into a polynomial
in $v$ never increases its degree. A thresholded byte decoder or exact
match reward need not admit this small representation.

# Worked example: the first hit at step three

Take $v$ scalar, $h=(z,1)^\top$, and start after reading at $z=0$.
Use independent fresh signs $U,V,D$:

$$
M=\begin{pmatrix}1&U&V\\0&1&D\\0&0&1\end{pmatrix},
\quad z'=z+D,\quad v'=v+Uz+V.
$$

Write $p=\Pr(D=1)$, $\alpha=\mathbb E[U]$, $\beta=\mathbb E[V]$,
with $0<p<1$. Stop at $z=1$ and return $R=v$. There are three sign
sequences ending at $1$ after three steps, but two start with $+1$ and
would already have stopped. The only first-hit path is

$$
0\longrightarrow -1\longrightarrow 0\longrightarrow 1.
$$

![Forward states and backward first-hit probabilities for the three-step path.](figures/backward-stopping.svg)

The backward probabilities along this path, from the end back to the
start, are $1,p,p^2,(1-p)p^2$. Each update uses the **pre-step** value
of $z$, so the sum multiplying $\alpha$ is $0-1+0=-1$. Hence

$$
\begin{aligned}
H_3(0)&=(1-p)p^2,\\
G_3(v,0)&=(1-p)p^2(v-\alpha+3\beta),\\
\mathbb E[R\mid\tau=3]&=v-\alpha+3\beta.
\end{aligned}
$$

For $p=1/2$, the unrestricted three-step mean would be $v+3\beta$.
The missing $-\alpha$ is the effect of conditioning. Changing $p$ changes
how often this path occurs even though its conditional mean stays fixed.

# Sampling a path with a prescribed duration

At a surviving state with $j>0$ steps left and $H_j(h)>0$, Bayes' rule gives

$$
\Pr(C=c\mid h,\tau=j)
=p_\theta(c)\frac{H_{j-1}(ch)}{H_j(h)}.
$$

The backward recurrence normalizes these weights. Draw forward using
them, set $h\leftarrow ch$, and decrement $j$. The ratios telescope,
giving the original path law conditioned on the first hit. This is a
finite-horizon Doob transform. In the example, the first draw must be
$D=-1$. The blocks $A,B$ retain their original laws.

To also require a terminal control property, multiply $H_0$ by its
indicator and repeat the recursion. For an output constraint depending
on $v$, the probabilities generally need the full state. For an additive
path statistic, one can augment the control state with a running total
if the increments depend only on control transitions.

# Gradients, deadlines and the next byte

Write $F_k=G_k/H_k$ where defined. Differentiating finite sums gives

$$
\nabla G_k=H_k\nabla F_k+F_k\nabla H_k.
$$

The second term is essential for learning to choose a duration. In the
example $\partial F_3/\partial p=0$, yet
$\partial G_3/\partial p=p(2-3p)F_3$. If $p=\sigma(\theta_D)$, multiply
by $p(1-p)$ for the logit derivative. For a fixed post-read state and a
parameter-independent reward, differentiating $G_k$ gives the same
expectation as REINFORCE weighted by the first-hit indicator.

With deadline $K$, $\sum_{k=0}^K G_k$ assigns zero reward to paths that
miss the deadline. To force a readout on every path at $K$, instead
initialize $V_0=R$ everywhere and iterate

$$
V_{j+1}(v,h)=(1-q(h))R(v,h)+
q(h)\mathbb E[V_j(Av+Bh,Ch)].
$$

Then $V_K$ scores $\min(\tau,K)$. This avoids divisions by rare-event
probabilities. A distinct timeout reward can be used on surviving states
in $V_0$. No assumption of eventual hitting is needed.

For a fixed training stream, work backward over bytes as well: add the
next byte's expected continuation value to the terminal reward, then
average the resulting post-read value over $M_b$. Finally average over
the initial signs. Polynomial closure survives these operations when
the next input is supplied by the stream and every guard depends only
on $h$. A generated byte fed back into the next read can break closure.
Differentiating only one post-read value holds the incoming state fixed
and omits credit for earlier reads.

# When is this practical?

For one fixed start, enumerate reachable control states forward, stopping
expansion at hits. Initialize terminal values at depth $K$ and sweep the
layers backward, merging identical successors by adding their probability
masses. For an exact hit at $K$, use zero at earlier hits; for a forced
readout, use the reward there. Store all layers if sampling conditioned
paths later; two adjacent value layers suffice for a value-only sweep
given the reachable states.

There are $2^{m(m-1)/2}$ possible control matrices per step before merging.
For fixed $m$ and bounded initial coordinates, $h_m$ is constant and
$|h_i|=O((1+K)^{m-i})$ by summing the later coordinates at each step.
Thus a layer has at most $O((1+K)^{m(m-1)/2})$ distinct control states.
This is a loose bound for one byte, with constants depending on the start.
Neither this bound nor polynomial closure guarantees an affordable table
over a long stream.

A first experiment could compare exhaustive enumeration, the backward
recurrence and sampled REINFORCE on the three-coordinate example. Vary
the deadline and record the number of reachable states, gradient variance
and runtime before increasing the control width.
