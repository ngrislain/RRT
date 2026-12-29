# PPO vs. REINFORCE for Bernoulli vectors

[REINFORCE][williams] and [PPO-Clip][ppo] both learn from sampled actions
by increasing the likelihood of actions that did better than expected and
decreasing it for actions that did worse. Both use the gradient of the
action log-probability, so neither needs to differentiate through the
sampled bits or the computation they drive. PPO's main change is a clipped
objective that lets it take several optimizer steps on the same rollout batch.

## What changes in the update?

Given a sampled action $a$ in context $s$, let $\hat A$ be its estimated
advantage. REINFORCE can use the observed return minus a pre-action baseline
$b(s)$ (or simply the return). PPO can use the same estimate, though it often
uses a learned value function and generalized advantage estimation.

- **REINFORCE** averages $\hat A\nabla_\theta\log\pi_\theta(a\mid s)$ over
  actions sampled from the current policy. After updating, it collects
  fresh samples for the next update.
- **PPO-Clip** freezes the sampling policy $\theta_{\mathrm{old}}$ and the
  advantages for a batch. During multiple passes over that batch, it
  recomputes the new likelihood of each recorded action and maximizes

  $$
  \begin{aligned}
  r(\theta) &= \frac{\pi_\theta(a\mid s)}{\pi_{\theta_{\mathrm{old}}}(a\mid s)},\\
  L_{\mathrm{clip}}(\theta) &= \mathbb E_{\mathrm{batch}}\big[
    \min(r(\theta)\hat A,\ \operatorname{clip}(r(\theta),1-\epsilon,1+\epsilon)\hat A)
  \big].
  \end{aligned}
  $$

At $\theta=\theta_{\mathrm{old}}$, $r=1$ and the PPO policy gradient equals
REINFORCE's on the same samples with the same advantages and weights.
With on-policy returns, a pre-action baseline, and the objective's
discount weights, REINFORCE gives an unbiased reward-gradient estimate.
After the policy moves, PPO's gradient is for a surrogate on the old data.
Clipping removes the incentive to push a positive-advantage sample's
ratio above $1+\epsilon$, or a negative-advantage sample's below
$1-\epsilon$. It does not impose a hard bound on ratios or on policy change.

## One action, many independent bits

Let $a=(a_1,\ldots,a_d)$ with $a_j\sim\operatorname{Bernoulli}(p_j)$
independently given $s$, where $p_j=\sigma(\theta_j)$ for a direct logit.
The log-probability and its score are

$$
\begin{aligned}
\ell_\theta(a\mid s)
  &= \sum_{j=1}^d [a_j\log p_j+(1-a_j)\log(1-p_j)],\\
\frac{\partial \ell_\theta}{\partial\theta_j} &= a_j-p_j.
\end{aligned}
$$

REINFORCE gives logit $j$ the contribution $\hat A(a_j-p_j)$ for this
sample. For PPO, sum the log-probability differences across bits, then
exponentiate and clip **one joint ratio per sampled vector**:

$$
r(\theta)=\exp\!\big(\ell_\theta(a\mid s)-\ell_{\theta_{\mathrm{old}}}(a\mid s)\big).
$$

If 100 sampled bit outcomes each become 1% more likely, the vector is
$1.01^{100}\approx2.70$ times as likely. Its positive-advantage term is
already clipped at $\epsilon=0.2$, even though every bit ratio is within
the clip interval. Clipping each bit separately defines a different
objective, even with a shared advantage. The reward can depend on
interactions between bits even when their sampling is independent.

![The joint ratio grows as $1.01^n$. It crosses the positive-advantage clipping threshold at 19 bits and reaches about 2.70 at 100 bits.](figures/ppo-joint-ratio.svg)

## Translation to RRT

The [online trainer](training.md#joint-reward-credit) already sums
$a_j-p_j$ over the actual draws for each shared logit. A PPO proposal
using the same block objective would use the complete joint rollout as
the action. Its likelihood includes the $S_0$ draws on boot, the $b,c,u,v$
draws, and every matrix actually applied. The stop and deadline decisions
are deterministic given the context and sampled bits.

For each block, retain its old log-probability and sampled bits (or the
number of ones and draws per shared logit). Those counts suffice to
recompute the same joint log-probability under updated logits. Use the
block's fixed discounted return minus its pre-block baseline, and clip
the joint likelihood ratio once per block.

This trades the current streaming score accumulation for rollout storage
and repeated updates. A single $N\times N$ matrix already has $8N^2$
Bernoulli draws, so the fraction of clipped actions is worth tracking
when testing this proposal.

[williams]: https://doi.org/10.1007/BF00992696
[ppo]: https://arxiv.org/abs/1707.06347
