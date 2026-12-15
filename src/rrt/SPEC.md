# RRT training contract

**S1 — Byte rollouts.** `RRT.estimate` accepts a nonempty `uint8` tensor
of shape `(batch, sequence_length)` on the model's device, with at least
two bytes per sequence. Width is between 1 and 32,768, and the stop value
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
step using those gradients. RRT logits have autograd tracking disabled.

**S4 — Backends.** The CLI compiles the PyTorch matrix draw, update,
score accumulation, and stop check; eager mode uses the same update and
seeded draws. The experimental Triton backend in the Python API requires
CUDA and fuses matrix sampling, application, and score accumulation at
widths up to 1,024.
The two implementations need not give identical random draws for the
same seed.

**S5 — CLI.** `rrt train` samples raw overlapping byte windows from a
memory-mapped file or a built-in corpus. `--input -` reads sequential
non-overlapping windows from stdin, at most one batch at a time. Premature
EOF prevents checkpoint creation for fixed-step runs. `--until-eof`
trains on all complete windows, including a partial final batch. Flags
override `RRT_*` environment variables, then `rrt.toml`,
then packaged defaults. `rrt train` and `rrt online` default to an Adam
learning rate of `0.1` for fresh runs. A missing corpus is prompted for only
in a terminal unless prompting is disabled; non-interactive invocations use
the demo instead. A successful run saves the state dict, width, and
stop byte to a new checkpoint path and writes per-update TensorBoard
scalars in a new run directory, including mean sequence return and mean
reward per emitted byte when a prediction exists. `rrt monitor` serves
the shared log root on loopback.

**S6 — Corpus data.** `rrt data` fetches official dated Wikipedia dumps or
the pinned OPUS Wikipedia and Tatoeba sentence corpora in English (`en`)
or French (`fr`). For official dumps, it incrementally extracts UTF-8
non-redirect article bodies with wiki markup and verifies the archive at
EOF. For OPUS, it verifies the archive before preserving the selected
member byte for byte. By default, it prints the versioned file path in
`.cache/data` and reuses a matching cache file. `--refresh` atomically
replaces the file after a successful download. `--no-cache` writes to
stdout without reading or writing the cache. S5 configuration precedence
also applies to data settings.

**S7 — Online rollout and credit.** `OnlineTrainer.predict` consumes one
observed byte and returns a majority-vote prediction or abstains. `score`
consumes the next real byte and credits the pending forecast. All lanes
boot initially; after that they independently reboot at the scheduled
rate. Each live lane gets its own scheduled matrix cap. A timed-out lane
is penalized once and idles until reboot. Eligibility traces clear on
reboots and fixed-logit optimizer block boundaries. Discounting starts
at one on each such boundary. The baseline uses past rewards and
subtracts from the current draw score. `finish` applies the last
partial block without scoring an unmatched forecast.

**S8 — Online CLI.** `rrt online` reads a file or stdin byte by byte up
to EOF or `--max-bytes`. Training flags without a subcommand select
online mode; `rrt` without arguments prints help. Online mode accepts
constants or increasing `byte:value` milestones starting at zero for
`--max-updates` and `--restart-probability`. Rates must lie in `(0, 1]`;
caps can be zero.
Milestones take effect after the specified number of targets are scored.
The command uses S5 configuration precedence and checkpoint safety, and
logs online metrics and active schedules to TensorBoard every ten scored
bytes by default.

**S9 — Online checkpoints.** `rrt online` uses an unused output path for
its only checkpoint. It saves every `--checkpoint-every`
scored bytes (default 1,000) and at the last scored boundary on completion
or Ctrl-C. Writes atomically preserve the previous snapshot until complete.
`--resume` reads a dense-model checkpoint, including legacy `*.resume.pt`
files, without modifying it. It restores logits, Adam, generator, lanes,
partial-block credit, schedules, and the input cursor on the original device type.
Stopping at a partial block leaves its credit pending in the checkpoint.
Stdin resumes by replaying from the beginning and skipping the already
processed bytes.

**S10 — Compiled online score accumulation.** A matrix update samples
row tiles using the pre-update vector, then checks `STOP` on the assembled
state. The trainer retains one eligibility trace per lane and reduces
the pre-draw baseline correction across lanes as it samples. Scoring
uses that correction only after observing the target.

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
