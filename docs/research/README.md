# RRT research notes

The [RRT report](../report.md) derives the estimator used by the online
trainer. It assigns credit within a buffered block, conditional on the
state at block entry. These notes explore longer credit horizons,
estimator choices, and alternative models.

![The research notes extend the buffered-block model in three directions: credit horizons, estimator and optimizer choices, and model and rollout extensions.](figures/research-map.svg)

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

- [REINFORCE for categorical byte transitions](categorical-byte-reinforce.md):
  derive the gradient for sampled states, matrices, and readouts,
  with worked examples for teacher forcing and self-fed generation.
- [Exact conditional readout](conditional-readout.md):
  enumerate the immediate reward conditional on a stopped state.
- [Reward-conditioned adaptation](reward-conditioned-adaptation.md):
  let each lane adapt its readout logits after reward.
- [REINFORCE for Gaussian draws](gaussian-reinforce.md):
  derive the mean and covariance scores and work through a threshold reward.
- [Brownian first passage](brownian-first-passage.md):
  find the stopping-time law and the conditional and unconditional endpoint laws.
- [The readout of a stopped linear diffusion](stopped-linear-diffusion.md):
  characterize the exit law and derive closed forms for scalar trigger and readout projections.
- [Jacobi diffusion and Beta marginals](jacobi-diffusion.md):
  derive the stationary Beta law and distinguish it from transitions and threshold hits.
- [Elementary skew-symmetric matrices](elementary-skew-matrices.md):
  compute characteristic polynomials and products, then exponentiate integer skew generators.
- [Random products of group matrices](random-matrix-products-on-groups.md):
  compare noncommuting walks and use matrix powers to compute visit counts and first hits.
- [Bit-selected matrix machines and equality stopping](bit-selected-matrix-machines.md):
  characterize linear readouts and see what changes when a matrix is iterated to a guard.
- [PPO vs. REINFORCE](../ppo-vs-reinforce.md): reuse Bernoulli rollouts.
- [State growth](../state-growth.md): embed a smaller model in a wider state.
