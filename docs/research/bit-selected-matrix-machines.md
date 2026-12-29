---
title: "Bit-selected matrix machines and equality stopping"
lang: en
---

Let $M_0,M_1\in\mathbb Z^{N\times N}$, let $s_0\in\mathbb Z^N$,
and let $v$ be an integer readout row. The matrices, initial
state, and readout are fixed across all input lengths. For a word
$w=b_1\cdots b_n$ over $\{0,1\}$, set

$$
M_w=M_{b_n}\cdots M_{b_1},\qquad f(w)=vM_w s_0.
$$

The empty product is the identity. This is a **linear representation
of a weighted automaton** over the integers. A readout matrix
computes one such function per row, using the same state. For
example, with

$$
s_0=\begin{pmatrix}0\\1\end{pmatrix},\qquad
M_b=\begin{pmatrix}2&b\\0&1\end{pmatrix},\qquad v=(1,0),
$$

the first coordinate follows $x\mapsto 2x+b$ and the output is the
integer whose binary expansion was read. The set of possible
integer outputs can be infinite even with only two coordinates.

# The class without a stopping phase

## Hankel rank characterizes integer-valued functions

The Hankel matrix has one row per prefix $p$ and one column per
suffix $q$:

$$
H_{p,q}=f(pq)=(vM_q)(M_p s_0).
$$

The factorization through the $N$-coordinate state gives rank at
most $N$ over $\mathbb Q$. The converse also holds: an
integer-valued function on all binary words has an integer
matrix representation exactly when this rank is finite. For a
nonzero scalar function, the rank is its smallest state dimension.
This is the [Hankel-rank characterization][hankel], with the
integer case obtained by choosing an integral state lattice:

1. For each prefix $p$, form the suffix-response function
   $r_p(q)=f(pq)$. These functions span a rational vector space
   of dimension $r=\operatorname{rank}_{\mathbb Q}H$.
2. Choose $r$ suffixes whose evaluations determine a vector in
   that space. On the integer span of the $r_p$, these evaluations
   are integers. Its image is a subgroup of $\mathbb Z^r$ of
   rank $r$, so it has a $\mathbb Z$-basis with $r$ elements.
3. The map $r(q)\mapsto r(bq)$ sends $r_p$ to $r_{pb}$ and
   preserves this integer span. In its basis the update is an
   integer matrix. Start from $r_\epsilon$, the response to the
   empty prefix, and read out the value at the empty suffix.

![The prefix produces one state vector. Each suffix reads that same vector with a different row, so the Hankel matrix factors through the state dimension.](figures/bit-matrix-hankel.svg)

## Exact Boolean outputs and fixed lengths

If $f$ always takes values in $\{0,1\}$, the $r$ selected suffix
evaluations above are also bits. There are at most $2^r$ different
suffix-response functions. They are states of a finite automaton:
reading $b$ sends $r_p$ to $r_{pb}$, and the output is
$r_p(\epsilon)$. Conversely, every deterministic finite automaton
has a one-hot integer matrix representation: each column of
$M_b$ sends a state to its successor, and $v$ indicates accepting
states. Thus **exact Boolean linear readouts recognize exactly
the regular languages** when the same machine must work at every
length. The argument also gives a finite-state machine with
outputs for any finite-valued $f$.

If the task is only a single fixed length $n$, any truth table
can be implemented with enough coordinates. Use a one-hot state
for every prefix in the depth-$n$ binary tree, move to the child
selected by each bit, and put the truth-table values in the
readout at the leaves. This uses $2^{n+1}-1$ coordinates. For a
representation of dimension $N$, every fixed-length prefix/suffix
split still has rank at most $N$.

# Appending an equality-stopped phase

After reading $w$, let $x=M_w s_0$. Now use a third integer matrix
$M$ and a fixed stopping row $u$. The result is the partial function

$$
K(w)=\inf\{k\geq0:uM^k x=1\},\qquad
F(w)=vM^{K(w)}x\quad\text{if }K(w)<\infty.
$$

The convention here checks the condition before the first extra
multiplication. If it is never met, there is no output. For each
fixed $k$, $vM^kx$ is linear in $x$; choosing the **first** $k$
by an equality test changes the overall map.

If the tail is bounded by a constant $L$, a given output class
is a finite Boolean combination of tests on linear readouts. For
each $k\leq L$, require the guard to hold at $k$, fail at all
earlier times, and the readout at $k$ to equal the desired value.
Then take the union over $k$.

## Two extra steps suffice for a nonregular Boolean language

Here is a fixed integer machine that returns one exactly when
$w$ has equally many zeros and ones. Write a column as
$(r,a,c,h,o)$, and start at $(0,1,1,1,0)$. The input and
post-input matrices are specified by their linear actions:

$$
\begin{aligned}
M_b(r,a,c,h,o)&=(r,\ a+(1-2b)c,\ c,\ h,\ o),\\
M(r,a,c,h,o)&=(a,\ c,\ c,\ 0,\ h).
\end{aligned}
$$

Let $u$ select $r$ and $v$ select $o$. After the input,
$a=1+d$ where $d=\#_0(w)-\#_1(w)$, and $r=0$. The first
extra step has $r=1+d$ and $o=1$, so the machine stops with
output one exactly if $d=0$. Otherwise the second extra step has
$r=1$ and $o=0$, so it stops with output zero. The example works
even if the first stop check is required to follow a multiplication.

![The first extra multiplication transfers the count difference into the guard. A balanced input halts with output one; every other input reaches the guard on the second step and outputs zero.](figures/bit-matrix-two-step-guard.svg)

The language is nonregular: any two prefixes $0^i$ and $0^j$
with $i\ne j$ are distinguished by the suffix $1^i$. Thus the
equality test itself adds expressive power over the integers,
even with a uniform bound on the extra steps.

## Termination and linear recurrences

For a given input $w$, the sequence $a_k=uM^kx-1$ is an integer
linear recurrence of order at most $N+1$. To see this, express it
using the block matrix $\operatorname{diag}(M,1)$ and apply
Cayley–Hamilton. The stop condition asks whether $a_k$ ever has
a zero: this is the **Skolem problem**. Conversely, a companion
matrix realizes any integer linear recurrence in the form
$uA^k y$; appending a constant one to its readout turns the zero
test into the guard in this machine.

The [December 2026 formally checked Skolem result][skolem]
establishes decidability for integer recurrences of arbitrary
order. This gives a termination decision for each specified input
and machine. If it returns yes, iterating $M$ finds the first hit
and the output. In particular, Boolean acceptance is decidable
even if some inputs never reach the guard.

# Finite rings and the byte model

Over $\mathbb Z/m\mathbb Z$ with $m\geq2$, a fixed $N$ gives at most $m^N$
states. For each state after the input, iterating $M$ either
hits the guard or repeats a state without having hit. The entire
post-input phase can therefore be represented by a lookup from
the endpoint to an output or a no-hit result. As the input
machine is finite-state, its halting language and each of its
output classes are regular. The balanced-word construction over
the integers instead tests balance *modulo* $m$ in this setting.
This is the finite-memory distinction underlying the
[RRT byte-state model](../architecture.md#stopping-and-fixed-width-memory).

[hankel]: https://doi.org/10.1017/CBO9780511760860.003
[skolem]: https://math.mit.edu/~drew/alpoge-anon-claude/project-03/index.html#SkolemProblemProved
