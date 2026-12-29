---
title: "Random products of matrices representing group elements"
lang: en
---

Let $\rho$ be a matrix representation of a group $G$. Draw
independent steps $g_1,g_2,\ldots$ with common law $\mu$ and append
each step on the right. The accumulated group element and its
matrix are

$$
P_0=e,\qquad P_n=g_1g_2\cdots g_n,\qquad
M_n=\rho(P_n)=\rho(g_1)\rho(g_2)\cdots\rho(g_n).
$$

This is a random walk on $G$. If $\rho$ is faithful, the matrix
identifies the group element. With commuting steps, draw counts
determine the product. With noncommuting steps, the order can carry
information that the counts discard.

If each new draw acts on a column state, the cumulative matrix
instead has the newest factor on the left. Reversing an i.i.d.
sequence leaves the law at fixed $n$ unchanged, even though it can
change the product for a particular sequence of draws.

# Commuting shears: the shifted binomial law

Take the two integer matrices

$$
T=\begin{pmatrix}1&1\\0&1\end{pmatrix},\qquad
T^{-1}=\begin{pmatrix}1&-1\\0&1\end{pmatrix}.
$$

They generate the infinite cyclic group of matrices
$T^s=\begin{pmatrix}1&s\\0&1\end{pmatrix}$ for $s\in\mathbb Z$.
Draw $T$ with probability $p$ and $T^{-1}$ otherwise. If $K_n$
is the number of draws of $T$, only that count matters:

$$
K_n\sim\operatorname{Binomial}(n,p),\qquad
M_n=T^{S_n},\qquad S_n=2K_n-n.
$$

The upper-right entry has a shifted and scaled binomial law. Its
mean is $n(2p-1)$ and its variance is $4np(1-p)$. For fair draws
the mean is zero, and only displacements of the same parity as $n$
are possible. Reducing the matrices modulo 256 wraps the same
displacement law around the 256 residues.

![Exact probabilities for the upper-right entry after eight fair draws. The mass is symmetric around zero and supported only on even displacements.](figures/random-shear-binomial.svg)

# A finite noncommuting example: two swaps in $S_3$

Let $a=(12)$ and $b=(23)$, each chosen with probability $1/2$.
Represent a permutation $\sigma$ by the matrix that sends $e_j$
to $e_{\sigma(j)}$. Composition acts right to left, so $ab=(123)$
and $ba=(132)$. Both draws have the same counts in the words
$ab$ and $ba$, but the products are distinct.

After two steps, $aa=bb=e$, so the law is

$$
\Pr(P_2=e)=\frac12,\qquad
\Pr(P_2=ab)=\Pr(P_2=ba)=\frac14.
$$

![The six states of the permutation walk form a hexagon. The edges alternate between the two swaps. After two draws, only the three even permutations have positive probability.](figures/s3-swap-walk.svg)

Every swap changes permutation parity. Even times are supported on
the even permutations and odd times on the odd permutations.
The two-step law on the cyclic subgroup $\{e,ab,ba\}$ is a
mixture of the uniform law with weight $3/4$ and a point mass at
$e$ with weight $1/4$. After $2m$ steps this gives

$$
\Pr(P_{2m}=e)=\frac13+\frac23\,4^{-m},\qquad
\Pr(P_{2m}=ab)=\Pr(P_{2m}=ba)=\frac13-\frac13\,4^{-m}.
$$

The even and odd subsequences approach uniform distributions on
their respective parity classes. The whole sequence does not
converge. Allowing a positive chance of staying put, while still
allowing both swaps, removes that period and yields convergence to
uniform on all six permutations.

# Heisenberg groups

The Heisenberg group is a basic example of a noncommutative group
whose commutators all lie in a one-coordinate center. For $d\geq1$
and a commutative ring $R$ with identity, its elements are
$x,y\in R^d$ and $z\in R$, represented by the block matrices

$$
H_d(x,y,z)=\begin{pmatrix}
1&x^{\mathsf T}&z\\
0&I_d&y\\
0&0&1
\end{pmatrix}.
$$

Multiplication and inversion are

$$
\begin{aligned}
H_d(x,y,z)H_d(u,v,w)&=H_d(x+u,\;y+v,\;z+w+x^{\mathsf T}v),\\
H_d(x,y,z)^{-1}&=H_d(-x,\;-y,\;-z+x^{\mathsf T}y).
\end{aligned}
$$

## Center, commutators, and the additive quotient

The map $H_d(x,y,z)\mapsto(x,y)$ is a homomorphism onto the
additive group $R^{2d}$. Its kernel is the center: changing $z$
adds a central factor without moving $(x,y)$. In fact, with
$[g,h]=ghg^{-1}h^{-1}$, the commutator is

$$
[H_d(x,y,z),H_d(u,v,w)]=H_d(0,0,x^{\mathsf T}v-u^{\mathsf T}y).
$$

Pairing with coordinate vectors tests every entry of $x$ and $y$,
so a central element must have $x=y=0$. Every $H_d(0,0,z)$ is
itself a commutator: take $x=e_1$ and $v=ze_1$ with $y=u=0$.
Thus the commutator subgroup equals the center, and the group is
nilpotent of class two when $R$ is nonzero: commutators can be
nontrivial, but taking another commutator with one gives the identity.

![The products $XY$ and $YX$ have the same image in the additive quotient. The central factor $Z=[X,Y]$ shifts one to the other.](figures/heisenberg-central-coordinate.svg)

Over $\mathbb Z$, coordinate steps and their inverses generate the
group. For $d=1$, if $X=H_1(1,0,0)$, $Y=H_1(0,1,0)$, and
$Z=[X,Y]$, each element is uniquely $Y^yX^xZ^z$. Reducing all
coordinates modulo $m\geq2$ instead gives a finite group of order
$m^{2d+1}$ with the same multiplication rule.

## Real coordinates and representations

Over the reals it is convenient to center the last coordinate:
$s=(x,y)$ and $c=z-x^{\mathsf T}y/2$. With
$\omega(s,s')=x^{\mathsf T}v-u^{\mathsf T}y$ for $s'=(u,v)$,
the product becomes

$$
(s,c)(s',c')=\bigl(s+s',\;c+c'+\tfrac12\omega(s,s')\bigr).
$$

The cross term is now antisymmetric. The same $\omega$ is the
form preserved by [symplectic matrices](#symplectic-groups).
The centered coordinate uses division by two; the matrix
coordinate $z$ works even when two is not invertible.

The [Stone–von Neumann theorem][stone-von-neumann] describes the
irreducible strongly continuous unitary representations of the
real group. If the center acts trivially, they are the
one-dimensional characters of the additive quotient. For each
nonzero central character $z\mapsto e^{i\lambda z}$, there is one
irreducible representation up to unitary equivalence, realized on
$L^2(\mathbb R^d)$ by translation and modulation:

$$
(\pi_\lambda(H_d(x,y,z))f)(r)
   = e^{i\lambda(z+y^{\mathsf T}r)} f(r+x).
$$

Over a prime field $\mathbb F_p$, the analogous construction on
functions on $\mathbb F_p^d$ gives one irreducible representation
of dimension $p^d$ per nontrivial character of the center.
An operator commuting with the modulations is diagonal, and
commuting with the translations forces its diagonal to be constant.
Together with the $p^{2d}$ one-dimensional quotient characters,
these exhaust the irreducible complex representations: their
squared dimensions sum to $p^{2d+1}$.

# Random walks on the integer Heisenberg group

Write $H$ for $H_1$ over $\mathbb Z$.
Take $X=H(1,0,0)$ and $Y=H(0,1,0)$. Then $XY=H(1,1,1)$,
while $YX=H(1,1,0)$. The entries $(x,y)$ record displacement.
The top-right entry records an extra statistic of the path.

## Positive steps count ordered pairs

If the steps are only $X$ and $Y$, the terminal $x$ and $y$ count
the two letters. Each $Y$ adds the number of earlier $X$ steps to
$z$, so $z$ counts pairs with an $X$ before a $Y$. For $k$ draws
of $X$ and $\ell$ of $Y$, it ranges from $0$ for all $Y$ steps
first to $k\ell$ for all $X$ steps first. Conditional on the counts,
the words are equally likely. For $k=\ell=2$, the respective
probabilities of $z=0,1,2,3,4$ are $(1,1,2,1,1)/6$.

More generally, let $F_{k,\ell}(q)$ sum $q^z$ over all words with
those counts. Appending $X$ adds no ordered pair, while appending
$Y$ adds $k$. This gives the Gaussian binomial polynomial via

$$
F_{k,\ell}(q)=F_{k-1,\ell}(q)+q^kF_{k,\ell-1}(q),
\qquad F_{k,0}(q)=F_{0,\ell}(q)=1.
$$

Its coefficients divided by $\binom{k+\ell}{k}$ give the
conditional law of $z$. Reversing a word replaces $z$ by
$k\ell-z$, so the conditional mean is $k\ell/2$.

## Signed steps record area

Now draw uniformly from $X,X^{-1},Y,Y^{-1}$. The first two
coordinates are a planar nearest-neighbor random walk. By the
matrix multiplication formula, the third coordinate is

$$
z_n=\sum_{j=1}^n x_{j-1}(y_j-y_{j-1}).
$$

This is the discrete integral of $x\,dy$: for a closed path it is
the signed area. For example, $XYX^{-1}Y^{-1}=H(0,0,1)$, whereas
$XX^{-1}YY^{-1}=H(0,0,0)$. They use exactly the same four draws
and both return to the planar origin.

![One ordering traces a counterclockwise unit square and adds one to the central coordinate. The other ordering retraces both axis segments and adds zero.](figures/heisenberg-walk-area.svg)

The mean of $z_n$ is zero, but its variance is $n(n-1)/8$.
Each increment has conditional mean zero, and its second moment
is $\mathbb E[x_{j-1}^2]\,\mathbb E[(y_j-y_{j-1})^2]=(j-1)/4$.
The area coordinate therefore has fluctuations of order $n$,
compared with order $\sqrt n$ for the planar coordinates.

## Volume growth and the Brownian limit

In $H_d(\mathbb Z)$, the number of elements reachable within $r$
coordinate steps grows as $r^{2d+2}$ up to constant factors. The
$2d$ horizontal coordinates have range of order $r$ each, and
the center has range of order $r^2$. For the matching lower bound,
first set the horizontal coordinates at linear cost. A rectangular
commutator with sides $a,b$ then creates central displacement
$ab$ using $2(|a|+|b|)$ steps. At most two such rectangles realize
a given central displacement $z$ in $O(\sqrt{|z|})$ steps, by
quotient and remainder.

For the symmetric walk on those coordinate steps, the even-time
return probability is of order $n^{-(d+1)}$ at time $2n$ by
the [return estimates for polynomial-growth groups][heat-kernel].
Odd-time returns are impossible by horizontal parity. In
particular, the full integer Heisenberg walk for $d=1$ is
transient, even though its planar projection is recurrent.

For the four equally likely signed steps above, the
[Heisenberg central limit theorem][heisenberg-clt] gives

$$
\left(\frac{x_n}{\sqrt n},\frac{y_n}{\sqrt n},\frac{c_n}{n}\right)
\ \longrightarrow\
\left(B_1^1,B_1^2,\frac12\int_0^1(B_s^1\,dB_s^2-B_s^2\,dB_s^1)\right)
\quad\text{in distribution},
$$

where $c_n=z_n-x_ny_n/2$ and $B^1,B^2$ are independent Brownian
motions of variance rate $1/2$. The first two limits are Gaussian;
the last is Lévy's stochastic area.

# Symplectic groups

For $s=(q,p)$ and $s'=(q',p')$ in $\mathbb R^{2d}$, the standard
symplectic form is $\omega(s,s')=q^{\mathsf T}p'-{q'}^{\mathsf T}p$.
The **symplectic group** consists of real matrices that preserve it:

$$
\operatorname{Sp}(2d,\mathbb R)
  =\{M:M^{\mathsf T}\Omega M=\Omega\},
\qquad
\Omega=\begin{pmatrix}0&I_d\\-I_d&0\end{pmatrix}.
$$

Such matrices preserve volume, since they preserve the nonzero
top-degree form $\omega^{\wedge d}$. Their eigenvalues occur in
reciprocal pairs, counting multiplicities, because
$M^{-1}=\Omega^{-1}M^{\mathsf T}\Omega$. Lengths need not be
preserved. For $d=1$, the identity
$M^{\mathsf T}\Omega M=(\det M)\Omega$ gives
$\operatorname{Sp}(2,\mathbb R)=\operatorname{SL}(2,\mathbb R)$.

The Heisenberg product in centered coordinates depends on $s,s'$
only through addition and $\omega(s,s')$. So each symplectic
matrix acts as a group automorphism $(s,c)\mapsto(Ms,c)$,
fixing the center.

## A random product of quarter turns and stretches

Draw either of these two matrices with probability $1/2$ and
append it on the right:

$$
D=\begin{pmatrix}2&0\\0&1/2\end{pmatrix},\qquad
Q=\begin{pmatrix}0&-1\\1&0\end{pmatrix}.
$$

Both lie in $\operatorname{Sp}(2,\mathbb R)$. The quarter turn
exchanges the stretching and contracting axes:
$QDQ^{-1}=D^{-1}$. Thus $QD=D^{-1}Q$, whereas $DQ$ has the
opposite stretch. Both preserve signed area.

![Changing the order of the same two symplectic factors changes which axis is stretched. Both products map a unit square to a rectangle of area one.](figures/symplectic-stretch-turn.svg)

Write the product after $n$ draws as $D^{K_n}Q^{J_n}$, where
$J_n$ counts quarter turns modulo four. Appending $Q$ advances
$J_n$; appending $D$ adds $(-1)^{J_n}$ to $K_n$. Put
$\varepsilon_j=(-1)^{J_j}$ and $\varepsilon_0=1$. A stretch
keeps the sign and a quarter turn flips it, so for fair draws
$\varepsilon_1,\ldots,\varepsilon_n$ are independent fair signs.
Each increment in $K$ is
$(\varepsilon_{j-1}+\varepsilon_j)/2$, hence for $n\geq1$

$$
K_n=\sum_{j=1}^{n-1}\varepsilon_j+\frac{1+\varepsilon_n}{2}.
$$

The singular values are $2^{|K_n|}$ and $2^{-|K_n|}$, since
$Q^{J_n}$ is orthogonal. Their product is one at every step,
while the log of the largest singular value fluctuates on
the $\sqrt n$ scale: divided by $\sqrt n$, it converges in
law to $(\log 2)|G|$ for a standard normal $G$.

# The exact recursion and the mean matrix

For any group, the one-step probability recursion is

$$
p_{n+1}(g)=\sum_s\mu(s)\,p_n(gs^{-1}),\qquad
p_0(g)=\mathbf 1_{\{g=e\}}.
$$

This gives the convolution law $\mu^{*n}$ and does not require
commutativity. On a finite group the uniform law is stationary
because right multiplication by any step permutes the states.
Convergence to uniform also requires that the walk can reach
every state and is aperiodic; see
[Levin and Peres, *Markov Chains and Mixing Times*][mixing].

The mean matrix has a simpler formula for a finitely supported
step law. Independence lets us average the factors one at a time:

$$
\mathbb E[M_n]=\left(\sum_s\mu(s)\rho(s)\right)^n.
$$

This identity does not require the step matrices to commute.
The mean matrix alone does not identify the distribution of the
product or the law of a nonlinear readout.

# Using matrix powers for path-dependent quantities

Powers can give exact path statistics when the one-step matrix
records the event or reward of interest. The ordinary mean of the
original matrices can lose that information. For example, the
fair shear walk has mean step matrix $I$, so $\mathbb E[M_n]=I$
at every time. The process that stays at $I$ has the same mean
matrices, but only the shear walk can hit displacement one.

## Visit counts and accumulated rewards

Consider a finite group walk $X_{j+1}=X_j s_{j+1}$ with independent
step draws of law $\mu$. Let $\nu$ be the initial row distribution,
and assign reward $r(x,s)$ when step $s$ is drawn from state $x$.
To compute the distribution of
$C_n=\sum_{j=0}^{n-1} r(X_j,s_{j+1})$, form the weighted mean
transition matrix

$$
K_\theta(x,y)=\sum_{s:\,xs=y}\mu(s)e^{\theta r(x,s)}.
$$

This averages the weighted one-step matrices for the individual
draws. For a general time-homogeneous Markov chain with a reward
depending only on the transition, use $K_\theta(x,y)=P_{xy}e^{\theta r(x,y)}$
instead.

Along each path, the transition weights multiply to the path
probability times $e^{\theta C_n}$. Summing those products gives
the discrete-time Feynman–Kac formula for a terminal readout $f$
written as a column:

$$
\mathbb E_\nu[e^{\theta C_n}f(X_n)]=\nu K_\theta^n f.
$$

For $f=\mathbf 1$, the column of ones, derivatives at $\theta=0$
give the moments of the accumulated reward. If rewards are
nonnegative integers, replacing $e^{\theta r}$ by $z^r$ gives a
probability-generating function: the coefficient of $z^k$ is
$\Pr(C_n=k)$.

For the swap walk on $S_3$, start at $e$ and set the reward to one
on each arrival at $a$. After three draws the generating function
is $(3+3z+2z^2)/8$. In particular, the probability of at least
one visit is $5/8$, even though the probability of being there on
the third draw is only $3/8$.

## First hits and stopping

Let $B$ be a target set for a finite Markov chain with transition
matrix $P$. Define $T=\inf\{j\geq0:X_j\in B\}$ and let $Q$ be the
submatrix of $P$ on the complement $U$. Let $\nu_U$ be the
restriction of the initial distribution to $U$; any initial mass
in $B$ has already hit at time zero. A step into $B$ drops its
probability mass from $Q$. Thus

$$
\Pr_\nu(T>n)=\nu_U Q^n\mathbf 1,\qquad
\Pr_\nu(T=n)=\nu_U Q^{n-1}(\mathbf 1-Q\mathbf 1),\quad n\geq1.
$$

If the spectral radius of $Q$ is below one, summing the survival
probabilities gives $\mathbb E_\nu T=\nu_U(I-Q)^{-1}\mathbf 1$.
Choosing $B$ as a readout threshold and varying that threshold
also gives the distribution of the running maximum.
These are discrete versions of the exit calculations in the
[stopped linear diffusion note](stopped-linear-diffusion.md).

![In the $S_3$ swap walk, the probability of having visited $a$ is $1/2$ by the second draw, while the probability of ending that draw at $a$ is zero. The latter alternates by parity.](figures/s3-first-hit-vs-endpoint.svg)

## Which matrix should be averaged?

Sometimes a larger matrix can encode the extra information
directly. For example, attach a flag that turns on the first time
a target is visited; this makes an “ever visited” event a
terminal readout on the enlarged state. For second moments of a
linear matrix readout $u^{\mathsf T}M_n v$, use the tensor lift
of the step matrix $A=\rho(s)$:

$$
\mathbb E[(u^{\mathsf T}M_n v)^2]
  =(u\otimes u)^{\mathsf T}
    \bigl(\mathbb E[A\otimes A]\bigr)^n
    (v\otimes v).
$$

The average comes **after** constructing the one-step matrix
that records the relevant information. If that matrix is known,
the power gives an exact finite-time calculation. If it is
estimated from data, taking powers of the estimate is a plug-in
calculation and generally is not unbiased, even when the
one-step estimate is.

[stone-von-neumann]: http://users.uoa.gr/~akatavol/newtexfil/rieffel/heirief/rief0001.pdf
[heat-kernel]: https://pi.math.cornell.edu/~lsc/papers/gauss-aop.pdf
[heisenberg-clt]: https://arxiv.org/abs/1512.06304
[mixing]: https://pages.uoregon.edu/dlevin/MARKOV/
