# RRT research notes

The [generative report](../report.md) proposes exact byte likelihoods and
online gradients. The [byte-state report](../byte-state-report.md) derives
the implemented trainer's block estimator. These notes explore credit
across blocks, variance reduction and alternative transition families.

## Credit beyond optimizer blocks

- [Whole-reboot-cycle credit](reboot-cycle-credit.md):
  keep scores from boot and derive the effective discount from cycle survival.
- [Discounted fresh-start rollouts](discounted-fresh-start.md):
  derive the gradient, bound truncation error, and sample an unbiased horizon.
- [Stationary decaying traces](stationary-decaying-trace.md):
  relate past scores to discounted future rewards under stationarity.

## Variance and optimizer choices

- [Pre-block baselines](pre-block-baseline.md):
  derive the variance-minimizing baseline for one score coordinate.
- [Logit regularization](logit-regularization.md):
  bound the iterates of penalized stochastic ascent.

## Model and rollout extensions

- [Next-byte gradients from products of means](next-byte-output-gradients.md):
  compute expected REINFORCE updates exactly and derive a final-minus-average rule.
- [Iterating an input-dependent matrix](input-matrix-powers.md):
  relate matrix powers to branching programs and compare reusing a draw with resampling.
- [Backward computation at a given stopping time](backward-stopping.md):
  compute first-hit probabilities, conditional rewards, and gradients on a small control state.
- [NAND with a stopped triangular matrix](triangular-nand.md):
  write a signed bit with one conditional multiplication and compare input-preserving gates.
- [Exact conditional readout](conditional-readout.md):
  enumerate the immediate reward conditional on a stopped state.
- [Reward-conditioned adaptation](reward-conditioned-adaptation.md):
  let each lane adapt its readout logits after reward.
- [REINFORCE for Gaussian draws](gaussian-reinforce.md):
  derive the mean and covariance scores and work through a threshold reward.
- [Brownian first passage](brownian-first-passage.md):
  find the stopping-time law and the conditional and unconditional endpoint laws.
- [PPO vs. REINFORCE](../ppo-vs-reinforce.md): reuse Bernoulli rollouts.
- [State growth](../state-growth.md): embed a smaller model in a wider state.
