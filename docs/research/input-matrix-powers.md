---
title: "Computing by iterating an input-dependent matrix"
lang: en
---

Given an input $x$, build one matrix $M(x)$, then apply **that same
matrix** repeatedly. How much can this compute? Two facts are useful for
RRT. First, a single matrix can encode a whole sequence of arithmetic
operations. Second, for unit upper triangular matrices with independent
random entries, reusing one draw gives exactly the same **fixed-time mean
state** as sampling afresh. The two processes can still have different
stopping times.

# Where does the input enter?

Fix a starting column $s$, a readout row $w^\top$ and a step count $K$.
Over the integers, define

$$
z_0=s,\qquad z_{t+1}=M(x)z_t,\qquad
f_K(x)=w^\top M(x)^K s.
$$

To measure the work done by iteration, restrict the encoder. Otherwise
it could put the desired answer in a single entry. We will use affine
entries $M(x)=M_0+\sum_i x_i M_i$ with fixed integer coefficients.
For Boolean inputs, an entry can then select between two constants using
one bit. A learned lookup table for a byte is affine in its one-hot
encoding, though it can encode any function of that byte.

Three related models give the input different roles:

- **Initial state.** With fixed $M$ and $s(x)$ linear, every fixed-time
  linear readout is linear in $x$.
- **Stream.** Reading $b_1,\ldots,b_T$ once gives
  $M_{b_T}\cdots M_{b_1}s$. This is a
  [weighted automaton](https://github.com/ngrislain/RRT/blob/a5e1ff2db03fcdaced6416357c1100340cbed121/docs/research/bit-selected-matrix-machines.md). Repeating the
  entire word $K$ times raises that ordered product to the $K$th power.
- **Matrix.** With $M(x)$, each step has access to the same input.
  Multiplying the state by an input entry can raise its polynomial degree.
  If $x$ is only the current byte, $K$ fixed iterations can be compiled
  into one table of powers $M_b^K$. Interactions across bytes then come
  from the carried state.

# Matrix powers sum over walks

Draw an edge $j\to i$ of weight $M_{ij}(x)$ for each nonzero entry.
Starting at vertex $a$ and reading vertex $b$ gives

$$
(M(x)^K)_{ba}=
\sum_{i_0=a,\ i_K=b}\ \prod_{t=1}^K M_{i_t i_{t-1}}(x),
$$

where the sum ranges over the intermediate vertices. With zero-one
weights this counts walks of length $K$. With affine weights it computes
a polynomial of degree at most $K$. A deterministic branching program
fits the same picture: label the two outgoing edges of a query to bit
$x_i$ by $1-x_i$ and $x_i$. Exactly one path from the start has weight
one. An accepting sink with a self-loop retains that result up to a
fixed deadline.

## One matrix can implement many different layers

An [algebraic branching program](https://www.cs.princeton.edu/~zdvir/papers/DMPY12.pdf)
adds the products of edge labels along source-to-sink paths. For a
layered program of depth $L$, place one coordinate per vertex, ordering
the last layer first. Let $N(x)$ contain the edges from each layer to
the next. All edges now lie strictly above the diagonal. One multiplication
by $N$ moves contributions one layer forward, automatically selecting
the appropriate operation.

For example, two parallel paths compute $ab+cd$. In the order
(sink, upper branch, lower branch, source), use

$$
M=I+N=
\begin{pmatrix}
1&b&d&0\\
0&1&0&a\\
0&0&1&c\\
0&0&0&1
\end{pmatrix}.
$$

![Two paths from the source to the sink carry weights a then b and c then d. Using the same matrix twice adds the two path products.](figures/input-matrix-powers.svg)

Starting at $e_4$, the first step gives $(0,a,c,1)^\top$ and the second
gives $(ab+cd,2a,2c,1)^\top$. The diagonal allows waiting. No walk
that waits can reach the sink in two steps.

In general, reaching the sink requires exactly $L$ forward moves. Thus
the sink entry of $(I+N)^L$ computes the program exactly. At time $K\ge L$
it equals the same answer multiplied by $\binom{K}{L}$, the number of
ways to schedule those moves. Conversely, unrolling $K$ applications of
an $n$-dimensional matrix gives $K+1$ layers of $n$ vertices with repeated
edge labels. Fixed start and readout vectors can be added as outer layers.

This equivalence trades dimension for separate layers. The construction
allows zeros and arbitrary affine entries; it does not establish the same
power at fixed width with dense sign entries. Unrolling costs space linear
in $K$, potentially exponential in the length of a binary encoding of $K$.

# What the triangular restriction buys

For any $n$-dimensional unit upper triangular matrix, $N=M-I$ satisfies
$N^n=0$. Hence

$$
f_K(x)=\sum_{r=0}^{n-1}\binom{K}{r}w^\top N(x)^r s.
$$

This bounds the degree in the input by $\min(K,n-1)$ for affine entries.
It also makes the output a polynomial in time of degree at most $n-1$
for each fixed input. Running longer changes the weights of existing path
products; it cannot introduce a path with more than $n-1$ strict moves.

For example, the product of $m$ independent input signs on the full
Boolean cube requires $K\ge m$ and $n\ge m+1$ with this readout.
Indeed, reducing $x_i^2=1$ cannot increase degree, and the square-free
monomials are orthogonal under uniform signs, so no lower-degree polynomial
equals that product. A chain of $m$ edges labeled by the signs reaches
both bounds if zeros are allowed elsewhere.

## Extracting a product with dense signs

Even when every entry above the diagonal must be a sign, the longest
path from $n$ to $1$ is unique. Write $y_t=e_1^\top M^t s$ and
$\Delta y_t=y_{t+1}-y_t$. Since each difference inserts $M-I$,

$$
\Delta^{n-1}y_0=e_1^\top N^{n-1}s
=s_n\prod_{i=1}^{n-1}M_{i,i+1}.
$$

For $n=3$ and $s_3=1$, the three observations $y_2-2y_1+y_0$ recover
$M_{12}M_{23}$ regardless of $M_{13}$ and the first two initial signs.
This uses a readout across times. A machine restricted to a single final
coordinate would need additional storage or a different construction.

# Sample once or resample?

Fix $x$ and draw the entries of $N$ independently conditional on $x$.
Write $\bar M=\mathbb E[M\mid x]$. For a fixed $s$ and deterministic $K$,

$$
\boxed{\mathbb E[M^K\mid x]s
=\bar M^K s
=\mathbb E[M_K\cdots M_1\mid x]s,}
$$

where the left side reuses one draw and the right side uses independent
draws from its law.

**Proof.** A strict move decreases the vertex index. No walk can use the
same off-diagonal entry twice, and every waiting step has weight one.
Each path product therefore contains distinct independent random entries,
so its expectation factors. Sum over walks to obtain the first equality.
Independence across steps gives the second.

This applies to independent signed Bernoulli entries with conditional
means $\tanh(\theta_{ij}(x)/2)$. Sharing a logit preserves the argument
if the signs are drawn independently. Copying the same random sign to
two successive edges breaks it: their product is always one, even if
both means are zero. An incoming state correlated with a reused matrix
also needs separate treatment.

For a fixed-time linear reward both sampling schemes consequently have
the same expected gradient wherever the means are differentiable. The
trajectory score for a reused draw counts its log probability **once**.
Counting it at every application would multiply that score by $K$.

# What a stopping condition changes

Test $u^\top z_t=c$ before each multiplication and return the readout
at the first hit. For fixed $x$ and a fixed triangular draw the guard is
the integer-time polynomial equation

$$
\sum_{r=0}^{n-1}\binom{t}{r}u^\top N(x)^r s-c=0.
$$

If it vanishes identically, stop at zero. Otherwise there are at most
$n-1$ candidate roots. Clearing denominators and factoring out any power
of $t$ leaves a polynomial whose integer roots divide its nonzero constant
term. This gives a finite test for a first hit, though trial division may
be expensive. Fresh random draws generally leave no single polynomial
in time to solve.

Even a fixed threshold can escape the fixed-time degree bound. For a
nonnegative integer input $x$, take

$$
M(x)=\begin{pmatrix}
1&0&0&x\\
0&1&1&0\\
0&0&1&1\\
0&0&0&1
\end{pmatrix},
\qquad s=(0,0,0,1)^\top.
$$

At time $t$ the state is $(tx,\binom{t}{2},t,1)^\top$. Stop when the
second coordinate strictly exceeds the first. Their difference is
$t(t-1-2x)/2$, so the first hit is $t=2x+2$. The first coordinate now
returns $2x^2+2x$, although at every fixed time it is linear in $x$.
The input enters only through one matrix entry. The price is a running
time linear in the input value, exponential in its bit length.

## Equal means, different first hits

Let $M=\left(\begin{smallmatrix}1&S\\0&1\end{smallmatrix}\right)$,
where $S$ is a fair sign, and start at $(0,1)^\top$. The first coordinate
has mean zero in both schemes. Its variance at time $K$ is $K^2$ with
one draw and $K$ with fresh draws. Stop on first reaching $+1$:

- Reusing the sign gives a hit at step one with probability $1/2$.
  Otherwise the walk moves left forever.
- Resampling gives an additional first hit at step three on $(-,+,+)$,
  of probability $1/8$. The probability of hitting by step three is $5/8$.

For RRT this determines what a [backward stopping calculation](backward-stopping.md)
must remember. With fresh draws, average over a new control matrix at each
step. With one draw per byte, condition on the selected control matrix
throughout the recurrence and average over it **afterward**. Equivalently,
include that matrix in the control state. The fixed-time mean identity
alone cannot justify replacing one stopped model by the other.
