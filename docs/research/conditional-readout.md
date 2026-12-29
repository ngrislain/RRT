---
title: "Exact conditional readout"
lang: en
---

For a stopped state $S$, bit $\ell$ of readout coefficient $v_i$
adds $d=2^\ell S_i\bmod256$ to the emitted byte when it is one.
Start with a point mass at zero and convolve the byte distribution
$q$ with each bit's two possible contributions, where $p$ is the
probability that the bit is one:

$$
q_{\mathrm{new}}(y)=(1-p)q(y)+p\,q((y-d)\bmod256).
$$

Then $\sum_y q(y)r(y)$ gives the exact conditional immediate
reward, and differentiating it gives the corresponding readout
gradient. For example, take $S=(3,2)^{\mathsf T}$ with just
the low bits of two coefficients sampled at probabilities $1/4$
and $1/2$. The outputs $0,2,3,5$ have probabilities
$3/8,3/8,1/8,1/8$. Against target 5, their matching-bit
rewards are $6,5,6,8$, yielding an expected reward of $47/8$.
Setting the first bit to one instead of zero raises the conditional
mean from $11/2$ to $7$, so its logit derivative is
$(7-11/2)(3/16)=9/32$.

![The exact output probabilities for the two-bit example. Weighting the matching-bit count of each byte by its probability gives $47/8$.](figures/conditional-readout-pmf.svg)

A proposed estimator would sample the state and average over the
readout for immediate reward. If feedback affects later states,
the return still depends on the realized feedback. Feeding back
its mean generally changes the process. Exact enumeration of the
full rollout would also need to account for the joint state and
stopping histories.
