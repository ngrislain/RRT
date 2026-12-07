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

**S4 — Backends.** The CLI compiles the PyTorch matrix draw, update,
score accumulation, and stop check; eager mode uses the same update and
seeded draws. The experimental Triton backend in the Python API requires
CUDA and fuses matrix sampling, application, and score accumulation.
The two implementations need not give identical random draws for the
same seed.

**S5 — CLI.** `rrt train` uses raw overlapping byte windows or a built-in
corpus. Flags override `RRT_*` environment variables, then `rrt.toml`,
then packaged defaults. A missing corpus is prompted for only in a
terminal unless prompting is disabled; non-interactive invocations use
the demo instead. A successful run saves the state dict, width, and
stop byte to a new checkpoint path and writes per-update TensorBoard
scalars in a new run directory. `rrt monitor` serves the shared log root
on loopback.
