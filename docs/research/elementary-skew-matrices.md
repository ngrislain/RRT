---
title: "Elementary skew-symmetric matrices"
lang: en
---

For $n\geq2$ and distinct indices $i,j$, let $e_i$ be the $i$th
coordinate vector and $E_{ij}=e_i e_j^{\mathsf T}$ the matrix unit
with a one at $(i,j)$. The matrix in question is

$$
A_{ij}=E_{ij}-E_{ji}.
$$

In particular, $A_{ji}=-A_{ij}=A_{ij}^{\mathsf T}$. Over the reals,
the matrices with $i<j$ form a basis of the skew-symmetric matrices:
each coefficient is simply the corresponding upper-triangular entry.

# Characteristic polynomial and powers

The only nonzero actions on coordinate vectors are
$A_{ij}e_j=e_i$ and $A_{ij}e_i=-e_j$. In the ordered basis
$(e_i,e_j)$ the restriction to this coordinate plane is
$\begin{pmatrix}0&1\\-1&0\end{pmatrix}$. On the other $n-2$
coordinates the matrix is zero, so

$$
\chi_{A_{ij}}(t)=\det(tI-A_{ij})=t^{n-2}(t^2+1).
$$

The rank is two and the trace is zero. Over the complex numbers the
two nonzero eigenvalues are $\mathrm{i}$ and $-\mathrm{i}$; the kernel
is the space of vectors whose $i$th and $j$th coordinates are zero.
Writing $P_{ij}=E_{ii}+E_{jj}$ for the projection onto the plane,

$$
A_{ij}^2=-P_{ij},\qquad A_{ij}^3=-A_{ij},\qquad
e^{s A_{ij}}
  = I+(\cos s-1)P_{ij}+(\sin s)A_{ij}.
$$

The exponential rotates the coordinate plane and leaves its
complement fixed. The determinant and product identities also hold
over the [byte ring used by RRT](../architecture.md#state-input-and-output)
by reducing their integer coefficients modulo 256; the complex
eigenvalue and rotation statements concern the real matrices.

# Product of any two

Use $E_{ab}E_{cd}=\delta_{bc}E_{ad}$, where $\delta$ is the Kronecker
delta. Expanding the four terms gives

$$
A_{ij}A_{k\ell}
  =\delta_{jk} E_{i\ell}
   -\delta_{j\ell}E_{ik}
   -\delta_{ik}E_{j\ell}
   +\delta_{i\ell}E_{jk}.
$$

The overlap of the two index pairs determines the shape of the
product:

- **No shared index:** the product is zero.
- **One shared index:** exactly one term survives. It is a signed
  off-diagonal matrix unit, hence has rank one and square zero. For
  distinct $i,j,k$, $A_{ij}A_{jk}=E_{ik}$ and
  $A_{jk}A_{ij}=E_{ki}$. Reversing the orientation of either factor
  flips the sign of the product; for example, $A_{ij}A_{kj}=-E_{ik}$.
- **Both indices shared:** $A_{ij}A_{ij}=-P_{ij}$, but
  $A_{ij}A_{ji}=P_{ij}$.

![For three distinct indices, the common coordinate is the intermediate step. Read each product from right to left: the two factor orders send different basis vectors to different outputs.](figures/skew-matrix-products.svg)

The characteristic polynomial of a product is $t^n$ when the pairs
share at most one index. For the same pair it is
$t^{n-2}(t+1)^2$ in the same orientation and $t^{n-2}(t-1)^2$
in opposite orientations.

# Transpose and commutator

Reversing the order transposes the product:
$(A_{ij}A_{k\ell})^{\mathsf T}=A_{k\ell}A_{ij}$. Thus the
commutator is skew-symmetric even though the product generally
is not. With $A_{aa}=0$ and $[A,B]=AB-BA$,

$$
[A_{ij},A_{k\ell}]
  =\delta_{jk} A_{i\ell}
   -\delta_{j\ell}A_{ik}
   -\delta_{ik}A_{j\ell}
   +\delta_{i\ell}A_{jk}.
$$

For example, $[A_{12},A_{23}]=E_{13}-E_{31}=A_{13}$.

# Exponentials of integer skew-symmetric matrices

Let $S=\sum_{i<j}s_{ij}A_{ij}$ for integer $s_{ij}$, and take the
ordinary real matrix exponential $R(t)=e^{tS}$. Since
$R(t)^{\mathsf T}=e^{-tS}=R(t)^{-1}$, the flow preserves lengths
and inner products. Its determinant is $+1$: it is continuous in
$t$, starts at $I$, and an orthogonal matrix has determinant $\pm1$.

## Rotation planes and an explicit formula

An orthogonal basis puts $S$ into blocks $\omega_j J$ and a zero
block, where $\omega_j>0$ and $J=\begin{pmatrix}0&1\\-1&0\end{pmatrix}$.
For example, choose a unit eigenvector $q$ of $-S^2$ with positive
eigenvalue $\omega^2$. Then $p=-Sq/\omega$ is a unit vector
orthogonal to $q$, and $Sq=-\omega p$, $Sp=\omega q$. Their
orthogonal complement is also invariant, so the construction
repeats there. In each such plane the exponential is

$$
e^{t\omega_j J}
  =\begin{pmatrix}
       \cos(t\omega_j)&\sin(t\omega_j)\\
       -\sin(t\omega_j)&\cos(t\omega_j)
    \end{pmatrix}.
$$

The zero block becomes the identity. The frequencies need not be
integers, even though their squares are eigenvalues of the integer
matrix $-S^2$. For commuting generators $X,Y$,
$e^{t(X+Y)}=e^{tX}e^{tY}$. This applies to disjoint coordinate
planes; generators on overlapping planes generally do not
commute.

For rank two there is one nonzero frequency,
$\omega^2=-\operatorname{tr}(S^2)/2=\sum_{i<j}s_{ij}^2$. In this
case $S^3=-\omega^2 S$, so the power series reduces to

$$
e^{tS}
  = I+\frac{\sin(t\omega)}{\omega}S
      +\frac{1-\cos(t\omega)}{\omega^2}S^2.
$$

For example, $S=A_{12}+A_{23}$ in dimension three has
$\omega=\sqrt{2}$ and fixes the line spanned by $e_1+e_3$ under
the exponential. At $t=\pi/\sqrt{2}$ the exponential is a half
turn: it swaps $e_1$ and $e_3$ and negates $e_2$.

![For $S=A_{12}+A_{23}$, the plane spanned by $(e_1-e_3)/\sqrt{2}$ and $e_2$ rotates at angular speed $\sqrt{2}$. The line spanned by $e_1+e_3$ stays fixed.](figures/skew-exponential-rotation.svg)

## When can the exponential have integer entries?

If $S\ne0$ and $t$ is a nonzero algebraic real number, then
**at least one entry of $e^{tS}$ is transcendental**. Indeed,
$S$ has a nonzero algebraic eigenvalue $\lambda$ because its
characteristic polynomial has integer coefficients. The
[Hermite–Lindemann theorem](https://mathworld.wolfram.com/Lindemann-WeierstrassTheorem.html)
makes $e^{t\lambda}$ transcendental. This is an eigenvalue of
$e^{tS}$, whereas a matrix with only algebraic entries has only
algebraic eigenvalues. In particular, $e^S$ is integer only for $S=0$.

At special real times, such as the half turn above, integer
exponentials are possible. An integer orthogonal matrix has one
entry $\pm1$ in every row and column and zeros elsewhere. Such a
signed permutation has finite order, so an integer exponential
requires a common positive integer $m$ with
$mt\omega_j\in2\pi\mathbb Z$ for every rotation plane. That
condition ensures finite order; the matrix must still preserve
the integer coordinate lattice to have integer entries.

These are real exponentials. The series with coefficients $1/k!$
does not directly define an exponential over the byte ring,
where those denominators need not be invertible.
