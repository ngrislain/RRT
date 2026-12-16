# RRT documentation

- [Architecture](architecture.md): the byte-state recurrence, Bernoulli parameters,
  stopping semantics, expressivity proofs, and worked examples.
- [Online training](training.md): Hamming rewards, REINFORCE traces, per-byte
  prediction, and schedules for the matrix budget and lane reboots.
- [REINFORCE convergence](convergence.md): the training setup, a worked
  derivation from Bernoulli draws to the block estimator, the convergence
  proof, and alternatives for reducing variance or extending credit.
- [State growth](state-growth.md): choosing a starting width and migrating
  a checkpoint to a larger state while preserving its initial behavior.
