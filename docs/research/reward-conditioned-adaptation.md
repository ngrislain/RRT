---
title: "Reward-conditioned adaptation"
lang: en
---

The implemented [RRT recurrence](../report.md#the-byte-state-machine)
can use past rewards through its byte state while keeping logits fixed
for the block. The outer estimator can credit the resulting state
changes through their effects on later rewards in that block.

One proposal is to let each lane adapt selected readout logits after
observing reward while the shared parameters learn the starting logits.
The score would then use the conditional probabilities at each draw,
including their dependence on the starting logits through the
adaptation rule.

![In the proposed rollout, each lane starts from shared logits and uses its own reward to adapt the logits for its next readout.](figures/adaptive-readout-flow.svg)

[PPO rollout reuse](../ppo-vs-reinforce.md) addresses a separate
question: how to make more than one optimizer step from the same
sampled draws.
