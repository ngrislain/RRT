---
title: "NAND with a stopped triangular matrix"
lang: en
---

Can a unit upper triangular matrix write NAND directly into coordinate $k$?
Yes, if we test the state **before** multiplying and allow zero steps.
Three coordinates suffice for a threshold test. A second construction
preserves both inputs using a sparse matrix and an equality test.
These are deterministic constructions over the integers for the proposed
signed-state model. Compare the [byte-state NAND gate](../architecture.md#a-nand-gate-without-input-selected-matrices).

# Three signed coordinates

Encode false as $-1$ and true as $+1$. Write $a,b$ for the encoded
inputs. Use a three-coordinate column in the order $k<i<j$, with the
output initialized to true. Fix

$$
x^{(0)}=\begin{pmatrix}1\\a\\b\end{pmatrix},
\qquad
M=\begin{pmatrix}
1&-1&-1\\
0&1&-1\\
0&0&1
\end{pmatrix}.
$$

At each test, stop if $x_i+x_j\le 1$. Otherwise replace $x$ by $Mx$
and test again. Return $x_k$ without further decoding.

![The sum test leaves the output at +1 for three inputs. For two true inputs one multiplication writes −1 and lowers the sum to 1.](figures/triangular-nand.svg)

Initially the sum is $-2$, $0$, or $2$. Only $(+1,+1)$ continues.
The simultaneous update is

$$
Mx^{(0)}=(1-a-b,\ a-b,\ b)^\top.
$$

For the continuing input this gives $(-1,0,1)^\top$. The new sum is
$1$, so the same test stops the loop. This explains the threshold $1$:
a threshold of $0$ would trigger another multiplication.

| $a$ | $b$ | Initial sum | Multiplications | Final $x_k$ |
|---:|---:|---:|---:|---:|
| $-1$ | $-1$ | $-2$ | 0 | $+1$ |
| $-1$ | $+1$ | 0 | 0 | $+1$ |
| $+1$ | $-1$ | 0 | 0 | $+1$ |
| $+1$ | $+1$ | 2 | 1 | $-1$ |

The gate consumes the first input on the one-step path. All three entries
above the diagonal are signs, as required by the proposed read matrix.
In a larger dense matrix, other columns can contribute to these rows.
A trailing three-coordinate block isolates the gate from earlier coordinates,
although those earlier coordinates may themselves change. Exact evaluation
requires the indicated signs and initial output; finite Bernoulli logits
alone cannot guarantee them.

# Preserving both inputs with an equality test

If zeros above the diagonal are allowed, use the order $(h,k,i,j,c,d)$
with a scratch coordinate $h$, output $k$, and two copies of the constant
$+1$. Initialize all six coordinates to signs:

$$
x^{(0)}=(-1,-1,a,b,1,1)^\top,\qquad
M=\begin{pmatrix}
1&0&-1&-1&1&1\\
0&1&0&0&1&0\\
0&0&1&0&0&0\\
0&0&0&1&0&0\\
0&0&0&0&1&0\\
0&0&0&0&0&1
\end{pmatrix}.
$$

Here $k$ increases by one per step, so reaching $+1$ takes two steps.
To make the scratch coordinate cancel both input contributions after
two steps, stop exactly when

$$
2x_i+2x_j+x_h-3x_c=0.
$$

After $m$ multiplications, $x_h=-1+m(2-a-b)$ and $x_k=-1+m$.
The left side factors as

$$
2(a+b)-4+m(2-a-b)=(m-2)(2-a-b).
$$

If both inputs are true, the first test succeeds at $m=0$ and returns
$-1$. Otherwise the first zero occurs at $m=2$ and returns $+1$.
Both inputs stay unchanged. The coefficients $2$ and $-3$ belong to
the stopping row; the update itself uses only $0$ and $\pm1$.

# Why the stopping time matters

With a fixed number of multiplications and fixed auxiliary coordinates,
the output is affine in the inputs: $f(a,b)=u+va+wb$. Every such function
satisfies

$$
f(-1,-1)+f(1,1)=f(-1,1)+f(1,-1).
$$

For signed NAND the two sides are $0$ and $2$. Choosing the number of
multiplications from the state breaks this constraint. In the first gate
the threshold already decides which input pair is exceptional. The second
gate shows that a linear equality test also suffices.
