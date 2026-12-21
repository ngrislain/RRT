# RRT research notes

The [RRT report](../report.md) derives the estimator used by the online
trainer. It assigns credit within a buffered block, conditional on the
state at block entry. The longer-horizon notes below ask what changes
when rewards can depend on draws made before that block.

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
