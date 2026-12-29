---
title: "A variance-minimizing pre-block baseline"
lang: en
---

Consider the [joint block objective](../report.md#proof-of-unbiasedness).
Condition on its pre-block context $\mathcal C$ throughout. Let $F$
be the discounted block return and $S_j$ coordinate $j$ of the
joint score. Subtracting a pre-block constant $a$ from $F$ leaves
the expected contribution unchanged because $\mathbb E[S_j]=0$.
Its variance therefore changes with its second moment:

$$
\mathbb E[((F-a)S_j)^2]
  = \mathbb E[F^2 S_j^2]-2a\mathbb E[F S_j^2]+a^2\mathbb E[S_j^2].
$$

If $\mathbb E[S_j^2]>0$, differentiating the quadratic gives the
unique minimizer

$$
b_j^\star=\frac{\mathbb E[F S_j^2]}{\mathbb E[S_j^2]}.
$$

![Worked example: if $X$ is Bernoulli with $p=1/4$, $F=X$, and $S_j=X-p$, the second moment is minimized at $a=3/4$. The mean return is only $1/4$.](figures/baseline-second-moment.svg)

If $\mathbb E[S_j^2]=0$, the contribution is zero almost surely.
This optimum is for one coordinate; the trainer uses a shared
baseline built from historical lane rewards. A peer's reward in
the current block can depend on the same shared deadline, so it
cannot in general be treated as a pre-block constant.
