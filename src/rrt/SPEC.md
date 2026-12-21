# RRT training contract

**S1 — Byte rollouts.** `OnlineTrainer.score_block` accepts one observed
input byte followed by one to `block_size` targets. Width is between 1
and 32,768, and the stop value is a byte. Lanes sample their own initial
state and coefficient bits from shared logits.

**S2 — Stopping and reward.** Check the stop row before the first matrix
draw and after each update, including the last allowed update. An emitted
byte earns one point per matching bit. A timed-out lane receives one
penalty (S13). Delayed Hamming feedback is optional.

**S3 — Gradients.** Sum the Bernoulli scores of the bits used by all lanes.
Multiply by the block's baseline-adjusted weighted reward, normalize by
lanes and targets, and supply the negative gradient to Adam. The logits
have autograd tracking disabled.

**S4 — GPU execution.** The CLI selects CUDA, then MPS, automatically and
compiles the rollout kernels. It fails if neither device is available, if
the compiler is disabled, or if MPS CPU fallback is enabled on MPS.

**S5 — CLI.** `rrt online` reads a file or stdin (`--input -`) through
EOF or `--max-bytes`. It scores even a short final block. Flags override
`RRT_*` environment variables, then `rrt.toml`, then packaged defaults.
The Adam learning rate defaults to `0.1`. A missing input is prompted for
only at a terminal unless prompting is disabled; otherwise the demo is
used. Training saves to a new checkpoint path and writes TensorBoard
metrics in a fresh run directory. `rrt monitor` serves the shared log root
on loopback.

**S6 — Corpus data.** `rrt data --corpus cyclic` generates 1,024
newline-terminated rows locally. Each row contains 72 ASCII characters
formed by repeating a rotation of `ab`, `abc`, `aabb`, or `aaaaab`.
The patterns cycle in that order; each subsequent use rotates its pattern
one character to the left. The bytes do not depend on language or snapshot.
`rrt data` also fetches official dated Wikipedia dumps or the pinned OPUS
Wikipedia and Tatoeba corpora in English (`en`) or French (`fr`).
For official dumps, it incrementally extracts UTF-8
non-redirect article bodies with wiki markup and verifies the archive at
EOF. For OPUS, it verifies the archive before preserving the selected
member byte for byte. By default, it prints the versioned file path in
`.cache/data` and reuses a matching cache file. `--refresh` atomically
replaces the file after successful generation or extraction. `--no-cache` writes to
stdout without reading or writing the cache. S5 configuration precedence
also applies to data settings.

**S7 — Online rollout and credit.** All lanes boot initially; after that
they independently reboot at the scheduled rate. A timed-out lane idles
until a reboot in a later block. Discounting counts bytes from the most
recent reboot flag or the block start. The joint score is weighted by
the summed reward less the pre-block per-lane baselines. Ensemble
predictions use bitwise majority of emitters, with ties resolved to zero.

**S8 — Schedules.** Training flags without a subcommand select online
training; `rrt` without arguments prints help. Online training accepts
constants or increasing `byte:value` milestones starting at zero for
`--max-updates` and `--restart-probability`. Rates must lie in `(0, 1]`;
caps can be zero.
Milestones take effect after the specified number of targets are scored.
The command uses S5 configuration precedence and checkpoint safety, and
logs online metrics and active schedules to TensorBoard every ten scored
bytes by default.

**S9 — Online checkpoints.** `rrt online` uses an unused output path and
saves at the first completed block after each `--checkpoint-every` interval
(default 1,000 scored bytes) and at the last scored boundary on completion
or Ctrl-C. Writes atomically preserve the previous snapshot until complete.
`--resume` restores logits, Adam, generator, carried lane state, schedules,
and input position without modifying the starting checkpoint. The selected
GPU type must match the saved type. Stdin resumes by replaying from the
beginning. If an older snapshot holds unfinished credit, resume starts at
the saved input position from its saved logits and reports the discarded
credit.

**S10 — Compiled online score accumulation.** Each row tile uses the
pre-update vector, and `STOP` is checked on the assembled state. Compiled
rollout kernels sum the actual draw scores across lanes for each logit.

**S11 — Initialization.** Fresh models sample near a deterministic byte
template. A template bit of zero gives probability `eps`; a one gives
`1 - eps`. Six `eps_*` settings independently control the bit-flip
probabilities for `S0`, `A`, `b`, `c`, `u`, and `v`. Values must be in
`(0, 0.5]` or `auto` for the width-scaled defaults. With `STOP=0`, the
matrix template keeps identity data registers, copies the input-clock
byte to the readout when a separate register exists, and clears the
clock. Resume uses the saved logits.

**S12 — Held-out online evaluation.** `--validation-file` and
`--test-file` optionally provide separate, untrained byte sequences.
Each pass uses at most `--eval-targets` targets per split, frozen logits,
fresh lanes and a fixed independent generator, with the run's final cap
and reboot probability. Draw coefficients at the same byte, matrix-update,
and lane-reboot boundaries as training. Evaluate on entry, at configured
scored-byte intervals, and on normal completion, without modifying the
training state. Log mean ensemble Hamming loss (eight errors for
abstention), coverage, and the previous-byte loss.

**S13 — Buffered online deadlines.** Optimizer windows have at most
`--block-size` targets. Each lane
advances its own input cursor at `STOP` and uses only the observed
input and already-scored feedback for its next forecast. Every
parallel round can apply one fresh matrix per waiting lane. The sum
of the window's scheduled caps bounds the matrix rounds. The first
lane to finish the window reduces the remaining budget to at most 32
matrix rounds. Initial stops can still emit without
a matrix at the deadline. A lane unfinished when it needs more work
gets one timeout penalty at its first missing target; later targets
earn zero, and that lane idles until reboot. No predictions beyond
the window enter the objective. Adam receives the joint history's
score times the baseline-adjusted sum of weighted rewards per lane
and target. Checkpoints and periodic evaluation occur at completed
window boundaries, including a final short window.
