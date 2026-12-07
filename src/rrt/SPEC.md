# RRT training contract

**S1 — Byte rollouts.** `RRT.estimate` accepts a nonempty `uint8` tensor
of shape `(batch, sequence_length)` on the model's device, with at least
two bytes per sequence. Width is between 1 and 1024, and the stop value
is a byte. Each sequence samples its own initial state and coefficient
bits. Parameters are shared across draws within each object family.

**S2 — Stopping and loss.** Check the stop row before the first matrix
draw and after each update, including the last allowed update. A timeout
ends that sequence, charges for all remaining targets, and contributes
no later draws or prediction metrics. Successful steps use bitwise
Hamming distance to the next byte. Delayed Hamming feedback is optional.

**S3 — Gradients.** Return the batch mean of the REINFORCE gradient
estimate with one score per sampled bit. Accumulate prefix scores in
place and subtract a leave-one-out cost baseline for batches with more
than one independent rollout. `train_batch` takes an optimizer descent
step using those gradients.

**S4 — Backends.** The Torch reference and Triton backends implement the
same conditional draw distributions and modular arithmetic. Each can
be seeded; they need not give identical random draws for the same seed.
The Triton path requires CUDA and fuses matrix sampling, application,
and score accumulation. It does not retain sampled matrices.

**S5 — CLI.** `rrt train` uses raw overlapping byte windows or a built-in
corpus. Flags override `RRT_*` environment variables, which override the
packaged TOML defaults. A successful run saves the state dict, width, and
stop byte to a new checkpoint path.
