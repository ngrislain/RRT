---
title: "The readout of a stopped linear diffusion"
lang: en
---

Consider the Itô equation

$$
dX_t=A X_t\,dt+B X_t\,dW_t,\qquad X_0=x_0,
$$

where $A$ and $B$ are constant $N\times N$ matrices and $W$ is a
scalar standard Brownian motion. From $u^{\mathsf T}x_0<1$, stop at
$\tau=\inf\{t\geq0:u^{\mathsf T}X_t>1\}$ and read out
$Y=v^{\mathsf T}X_\tau$ on $\{\tau<\infty\}$. The initial state is
part of the specification of the law. There is no general closed
form, but a common left eigendirection for the trigger reduces the
clock to a scalar Brownian first passage. If the readout also closes
in one dimension, its law is an explicit transformation of that clock.

# The general exit law

Continuity gives $u^{\mathsf T}X_\tau=1$ on a finite crossing, so the
law of $Y$ is the projection of the exit distribution on that
hyperplane. If $v=c u$, for instance, $Y=c$ on every hit. In general,
the diffusion generator acting on functions of the initial state is

$$
\mathcal L F(x)=(Ax)^{\mathsf T}\nabla F(x)
  +\frac12(Bx)^{\mathsf T}\nabla^2 F(x)(Bx).
$$

For $s>0$ and real $k$, define the stopped transform by

$$
F_{s,k}(x)=
\mathbb E_x\!\left[e^{-s\tau}e^{ikv^{\mathsf T}X_\tau};\ \tau<\infty\right].
$$

Dynamic programming (or Itô's formula stopped before exit) gives
$(\mathcal L-s)F_{s,k}=0$ in $u^{\mathsf T}x<1$, with boundary data
$F_{s,k}(x)=e^{ikv^{\mathsf T}x}$ on the regular exit boundary. The
diffusion term is at most rank one. At a boundary point where
$u^{\mathsf T}Bx\ne0$, the process crosses immediately upon reaching
the boundary. In degenerate cases a trajectory may touch without
crossing, so the boundary conditions must respect the strict stop
rule. As $s\downarrow0$, the transform gives the readout
characteristic function multiplied by the probability of a hit.
Divide by the limit at $k=0$ to recover the law conditional on a hit,
if that probability is positive.

# An exact clock from the triggering direction

Suppose $u^{\mathsf T}A=\alpha u^{\mathsf T}$ and
$u^{\mathsf T}B=\beta u^{\mathsf T}$, with $\beta\ne0$ and
$0<z_0=u^{\mathsf T}x_0<1$. The projection $U_t=u^{\mathsf T}X_t$
solves geometric Brownian motion. With
$h=\log(1/z_0)>0$ and $\mu=\alpha-\beta^2/2$, Itô's formula gives

$$
\log(U_t/z_0)=\mu t+\beta W_t,\qquad
\tau=\inf\{t\geq0:\mu t+\beta W_t\geq h\}.
$$

Here a strict crossing and a first hit have the same infimum. The
[driftless first-passage density](brownian-first-passage.md#first-crossing-of-a-fixed-level)
at $h/|\beta|$ is tilted by $\exp((\mu h-\mu^2t/2)/\beta^2)$:
on a hit at time $t$, the log projection has displacement $h$.
This gives the finite-time density and the hit probability:

$$
\begin{aligned}
f_\tau(t)
  &=\frac{h}{|\beta|\sqrt{2\pi t^3}}
    \exp\left(-\frac{(h-\mu t)^2}{2\beta^2t}\right),\qquad t>0,\\
p_{\mathrm{hit}}
  &=\exp\left(\frac{h(\mu-|\mu|)}{\beta^2}\right).
\end{aligned}
$$

For positive drift this is an inverse Gaussian law. For zero drift
it is a Lévy law. For negative drift there is a mass $1-p_{\mathrm{hit}}$
at $\tau=\infty$; dividing the density by $p_{\mathrm{hit}}$ gives
the inverse Gaussian law with drift $|\mu|$ conditional on a hit.
If $z_0\leq0$, the scalar multiplicative projection cannot hit one.
If $\beta=0$ and $0<z_0<1$, the time is $h/\alpha$ for $\alpha>0$
and there is no hit otherwise.

# Closed-form readout with a shared driver

Suppose also $v^{\mathsf T}A=\gamma v^{\mathsf T}$ and
$v^{\mathsf T}B=\delta v^{\mathsf T}$. The matrix pair itself need
not commute. For $y_0=v^{\mathsf T}x_0$, the readout process is
$v^{\mathsf T}X_t=y_0\exp((\gamma-\delta^2/2)t+\delta W_t)$.
At the hit, the same Brownian motion satisfies
$W_\tau=(h-\mu\tau)/\beta$. Consequently,

$$
Y=K e^{c\tau},\qquad
K=y_0\exp(\delta h/\beta),\qquad
c=\gamma-\frac{\delta^2}{2}-\frac{\delta}{\beta}\mu.
$$

Unlike the independent companion in the additive Brownian case,
there is no independent noise left in this readout once $\tau$ is
known. If $c=0$ or $K=0$, it is a point mass. Otherwise, put
$t_y=\log(y/K)/c$. Conditional on a hit the density is

$$
f_{Y\mid\tau<\infty}(y)
  =\frac{f_\tau(t_y)}{p_{\mathrm{hit}}\,|c|\,|y|}
  \qquad\text{when } y/K>0 \text{ and } t_y>0,
$$

and zero elsewhere. For example, take
$A=\operatorname{diag}(1/2,3/2)$, $B=I_2$, and both coordinates
starting at $e^{-1}$. Trigger on the first and read the second.
Then $\tau$ is the driftless first hit of level one and $Y=e^\tau$.
For $y>1$, its CDF is $2[1-\Phi(1/\sqrt{\log y})]$, where $\Phi$
is the standard normal CDF. Its survival probability decays
proportionally to $1/\sqrt{\log y}$.

![The analytic CDF of $Y=e^\tau$ in the shared-driver example. Even a readout of $10{,}000$ is only at about the 74th percentile.](figures/stopped-readout-cdf.svg)

If $A$ and $B$ commute, the trigger may still be a common left
eigendirection even when the readout is not. In that case the
explicit solution $X_t=\exp((A-B^2/2)t+B W_t)x_0$ gives

$$
Y=g(\tau),\qquad
g(t)=v^{\mathsf T}
\exp\left(\frac{h}{\beta}B+
 t\left[A-\frac12B^2-\frac{\mu}{\beta}B\right]\right)x_0.
$$

The CDF is a one-dimensional integral of $f_\tau(t)/p_{\mathrm{hit}}$
over $\{t>0:g(t)\leq y\}$, even if $g$ is not monotone.

# If the driving Brownian motion has several components

A vector or matrix Brownian driver can be written as
$dX_t=A X_t\,dt+\sum_j B_j X_t\,dW_t^j$ for independent scalar
components. The generator adds one quadratic term per driver.
Suppose the same left eigenvector conditions hold for $A$ and every
$B_j$, with trigger coefficients $\beta_j$ and readout coefficients
$\delta_j$. Write $\beta,\delta$ for the coefficient vectors and
$b^2=\|\beta\|^2>0$. The hitting formulas still hold with variance
rate $b^2$ and drift $\mu=\alpha-b^2/2$.

Set $r=\delta^{\mathsf T}\beta/b^2$ and
$\eta^2=\|\delta-r\beta\|^2$. Only the noise parallel to $\beta$ is
pinned at the stop. The orthogonal residual is Brownian and
independent of the trigger's path. For $y_0\ne0$, let
$K=y_0e^{rh}$ and $c=\gamma-\|\delta\|^2/2-r\mu$. Then
$L=\log(Y/K)$ has the conditional law

$$
L\mid(\tau=t)\sim \mathcal N(ct,\eta^2t).
$$

Thus $Y/K$ is conditionally lognormal when $\eta>0$. Averaging the
normal characteristic function over the hitting density gives a
closed form on finite hits:

$$
\mathbb E[e^{ikL}\mid\tau<\infty]
  =\exp\left(
    \frac{h}{b^2}\left[
      |\mu|-\sqrt{\mu^2+b^2(\eta^2 k^2-2ick)}
    \right]\right),
$$

where the square root has nonnegative real part. This uses the
Laplace transform at $s=\eta^2 k^2/2-ick$. For the scalar trigger
with variance rate $b^2$, the Laplace transform from a level $z<h$
is $\exp(-\lambda(h-z))$, where
$b^2\lambda^2/2+\mu\lambda=s$. Use the root with positive real part
for $\operatorname{Re}s>0$ and extend by continuity. Evaluate at
$z=0$ and divide by $p_{\mathrm{hit}}$.
When $\mu=c=0$ and $\eta>0$, $L$ is Cauchy with scale $h\eta/b$:
the additive Brownian mixture reappears in the **log** readout.
