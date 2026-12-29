# Online next-byte training with REINFORCE

`rrt online` trains the [RRT byte-state model](architecture.md) on a stream.
It buffers a block of observed bytes, lets each lane advance independently,
and uses the resulting next-byte rewards for one optimizer update.
For a worked derivation starting with a single Bernoulli draw, see
[From a sampled bit to REINFORCE](report.md#from-a-sampled-bit-to-reinforce).
See [PPO vs. REINFORCE](ppo-vs-reinforce.md) for a comparison and a
proposal for applying PPO to the same draws.

## Parallel rollouts and reward

Maintain $B$ parallel rollouts, called lanes. Use $i$ for the lane, $t$
for the byte index starting at zero, and $j$ for a shared logit. All
lanes observe the same contiguous stream and carry separate states.
After consuming $x_t$, a live lane emits $y_{i,t}$ if it reaches `STOP`.
The ensemble predicts each bit by majority vote among emitted bytes
(ties give zero) and abstains if no lane emits. The true byte $x_{t+1}$
scores the predictions before it becomes the next input. Only lane
rewards enter the training objective.

At the first byte all lanes start fresh ($M_{i,0}=1$). For each later
byte, sample an independent reboot flag
$M_{i,t}\sim\operatorname{Bernoulli}(\rho_t)$ for every lane, including
idle ones. The configured probability $0<\rho_t\le1$ depends only on the
target's stream position. When a lane reaches a flagged byte, it draws
a fresh $S_0$ and resets its discount age and feedback byte. An idle lane
can enter a new block at its first flagged byte. The logits and reward
baseline persist.

There are $B\rho_t$ reboot flags in expectation. At constant $\rho$,
the mean gap between flags is $1/\rho$ bytes. A flag after a lane's
timeout in the same block does not trigger a reboot.

The reward for an emitted byte is the number of matching bits:

$$
r_{i,t}=8-d_H(y_{i,t},x_{t+1})
       =8-\operatorname{popcount}(y_{i,t}\oplus x_{t+1}).
$$

An exact match earns $8$; eight wrong bits earn $0$. Each lane tests its
injected state before drawing a matrix and emits at its first `STOP`.
At the shared deadline, charge $r_{i,t}=-\lambda$ once at the first
missing target of each unfinished lane, discard its state, and leave it
idle until a reboot in a later block. Idle lanes earn zero.
Optional `--feedback hamming` injects the previous successful
prediction's matching-bit count via the $c$ column.

## Shared Bernoulli logits

The index $j$ runs over all bit positions in the six logit tensors for
$S_0,A,b,c,u,v$. Each use of logit $\theta_j$ draws a fresh bit
$X\sim\operatorname{Bernoulli}(p_j)$ with $p_j=\sigma(\theta_j)$. The same
logits are used across lanes, ticks, and matrix updates. At width $N$,
there are five $N$-byte vectors and one $N\times N$ matrix, for a total of
$8(N^2+5N)$ logits.

Substituting the sigmoid into the Bernoulli log likelihood gives the
score of a single draw:

$$
\log\Pr_\theta(X)=X\theta_j-\log(1+e^{\theta_j}),
\qquad
\frac{\partial}{\partial\theta_j}\log\Pr_\theta(X)=X-p_j.
$$

The score has conditional mean zero because $\mathbb E[X]=p_j$ before
the draw. The vector $z_{i,t}$ sums $X-p_j$ into coordinate $j$ for every
bit drawn in lane $i$ on tick $t$, including $S_0$ when the lane renews.
An idle lane has $z_{i,t}=0$.

## Joint reward credit

The first finish can change another lane's reward. Hold logits fixed and
sum the scores $z_{i,t}$ of all bits actually used across the block. The
[REINFORCE identity][williams] applies to this joint draw history. For
a block of $H$ targets, the estimate is

$$
\widehat g =
\frac{\sum_{i,t}\gamma^{a_{i,t}}(r_{i,t}-b_i I_{i,t})}{BH}
\left(\sum_{i,t} z_{i,t}\right),
$$

where $a_{i,t}$ counts bytes from the most recent reboot flag or block
start, $I_{i,t}$ indicates that lane $i$'s starting cursor is at or
before target $t$, and $b_i$ is its reward baseline from before the
block. The baseline is an exponential moving average of past rewards;
it cannot depend on draws in the current block. After scoring, the
trainer updates it with the block's rewards and passes $-\widehat g$ to
Adam. Carried byte states survive a successful block; credit stops at the
block boundary. See the [derivation](report.md#proof-of-unbiasedness).

## Run and schedule online training

Training flags without a subcommand select online training, for example
`uv run rrt --input corpus.txt`. Bare `uv run rrt` shows help.

```sh
uv run rrt online --input corpus.txt --block-size 128 \
  --max-updates 0:4,1000:8,5000:16 \
  --restart-probability 0:0.125,1000:0.0625,5000:0.015625 \
  --output output/online.pt
```

Both schedules accept a constant or comma-separated `byte:value`
milestones, starting at `0` and increasing strictly by byte offset.
Each milestone applies to the next forecast after that many targets
precede that target in the stream. In this example the per-byte budget
grows from 4 to 16 and the expected gap between reboot flags grows from
8 to 64 bytes at the final constant rate. A lower rate preserves state
longer but can also keep timed-out lanes idle longer.

Use `--input -` for stdin, `--max-bytes` to limit the stream including the
first input byte, and `[online]` in [`rrt.toml`](../rrt.toml) for defaults.
The Adam learning rate defaults to `0.1`. Set `--learning-rate` or
`learning_rate` in `[online]` to override it. The Python entry point is
[`OnlineTrainer.score_block()`](../src/rrt/online.py).
`uv run rrt monitor` shows `online/mean_reward`, lane and ensemble
Hamming errors, stop/timeout/idle rates, reboots, and the active
schedules. `--log-every` sets the sampling interval in scored bytes
(default 10).

### Buffered online training

Lanes have separate byte cursors inside every optimizer block:

```sh
uv run rrt online --input corpus.txt --width 8 --lanes 16 \
  --block-size 16 --max-updates 4 --output output/online.pt
```

The trainer buffers the observed bytes and keeps the logits fixed
for the block. In each parallel round it injects the next input for
lanes starting a byte, checks `STOP`, and samples and applies one
matrix per lane that still needs an update. A lane that stops emits
and can start its next byte in the next round, with its own feedback
and reboot schedule. There is no per-byte barrier. The matrix, state,
and output kernels are compiled on the selected GPU. The host
scheduler checks progress once per round; it does not
advance the input stream or optimizer until the block is scored.

![A buffered rollout with independent lane cursors. The first completed lane starts the grace period; the shared deadline ends the remaining work.](figures/buffered-rounds.svg)

The sum of the scheduled `--max-updates` values in the block is the
hard limit on parallel rounds that apply any matrix. In the example,
that limit is $16\times4=64$. If the first lane finishes after 20
matrix rounds, the 32-round grace period lets the others apply matrices
through round 52. A forecast whose initial test passes can still emit
without spending a matrix round. On expiration, each unfinished lane receives the
timeout penalty once, at its first missing target, and idles until
a reboot in a later block. Emitted bytes earn the normal Hamming reward; positions
after a timeout and any output beyond the available targets earn zero.

Compare `online/mean_reward`, coverage, and loss alongside the
`online/matrix_rounds_per_block` counter. The round counter records
batched steps; `online/matrix_draws` counts the actual matrix draws
credited at each byte.

A short final window is scored and updated as its own block. Checkpoints and periodic
evaluation use completed window boundaries, so a requested interval
inside a window takes effect at its end. Resuming from a full block
boundary preserves the carried states and RNG. Resuming after a short
block starts a new window there.

### Structured initialization

Fresh models start from a byte template. For a template bit $B^*$,
the initial Bernoulli probability is
$p=\epsilon+(1-2\epsilon)B^*$ and the parameter is its logit.
A template byte of `1` therefore starts with only its low bit near one.
Each epsilon can be set separately in `[online]` in
[`rrt.toml`](../rrt.toml), or with the corresponding CLI flag:

```toml
[online]
eps_s0 = "auto"
eps_a = "auto"
eps_b = "auto"
eps_c = "auto"
eps_u = "auto"
eps_v = "auto"
```

For width $N$, `auto` resolves to:

- `eps_a`: $\min(0.01,1/(8N^2))$, at most one expected flipped bit per matrix.
- `eps_u`: $0.01/(8N)$, for a near-deterministic stopping row.
- `eps_s0`, `eps_b`, `eps_c`, `eps_v`: $0.1/(8N)$ per vector or row.

Numeric overrides must be in $(0,0.5]$, for example `--eps-v 0.0005`.
With the default `STOP=0`, the template injects the input into the last
state byte, which serves as the stopping clock. One matrix update copies
that byte into the first register and clears the clock. The other data
registers start near identity, and the output row selects the first
register. In the noiseless template, a nonzero input therefore gives
the previous-byte prediction for the next target. A zero input can
stop immediately. Width one shares the clock with the readout. For a
nonzero `STOP`, the template preserves the designated value in the clock
and injects into a separate data byte when available. Resuming a run
restores its learned logits.

### Track validation and test loss

Pass disjoint byte files for either or both splits:

```sh
uv run rrt online --input train.txt \
  --validation-file validation.txt --test-file test.txt \
  --eval-every 10000 --eval-targets 1024 --output output/run.pt
```

These options also work with `--input -`. Prepare the splits before the
run: their contents must be excluded from the training file or stream.
The CLI does not split a corpus automatically.

Evaluation runs at startup (or the resumed checkpoint position), every
`--eval-every` scored training bytes, and at normal completion. Use `0`
for startup and completion only. Each pass reads at most `--eval-targets`
next-byte targets per file, from a fixed prefix, with fresh lanes and
the same seed and final matrix-cap and reboot settings. The logits stay
frozen, but each live byte step samples fresh $b,c,u,v$, each matrix
update samples a fresh $A$, and each lane boot samples $S_0$.
The evaluation seed resets once per pass, not once per byte, so
checkpoints can be compared under the same starting RNG stream.
Evaluation does not update the model, consume training RNG, or advance
the training input.

TensorBoard reports `validation/loss` and `test/loss` as mean ensemble
Hamming errors **per target byte**, with eight errors charged when no
lane emits. Each split also reports `coverage` (the fraction of targets
with a prediction) and `copy_loss` (predict the next byte by copying
the current input). Use validation to tune runs; leave `--test-file`
unset until you're ready to score a final model if you want a blind test.
To score a checkpoint without consuming more training bytes, resume it
into a new output path with `--max-bytes` equal to its saved number of
consumed bytes.

### Resume online training

The online trainer writes one resumable checkpoint at `--output`. It
atomically saves progress every 1,000 scored bytes by default and at the
last completed block on completion or Ctrl-C. Change
`[online].checkpoint_every` or pass `--checkpoint-every`; `0` saves only
at exit. An interval inside a block takes effect at its end.

Pass a checkpoint to `--resume` and choose a new `--output` path for each
continuation. `--resume` leaves the starting checkpoint untouched. For
runs made before this change, use the `*.resume.pt` file as input; the
old weights export does not contain the training state.

The snapshot preserves the logits, Adam state (including its learning
rate), random generator, lane states, schedules, and
input position. For a file, the trainer seeks to the saved position. For
stdin, replay the same stream from byte zero; the trainer skips bytes it
already consumed. The automatically selected GPU type must match the
saved type to restore the generator state. Legacy online snapshots start
a new block using the saved weights and input position. If any credit
was pending, the CLI reports that it was discarded. `--max-bytes` is an
absolute limit on the stream, including the bytes already consumed.

For the [README's Wikipedia example](../README.md#online-training-on-english-wikipedia),
skip the 2,050 reserved bytes before replaying the training stream and
reuse the same validation and test files:

```sh
set -o pipefail
uv run rrt data --corpus wikipedia --language en --snapshot 20261201 --no-cache |
  tail -c +2051 |
  uv run rrt --input - --resume output/wikipedia-en-32x32-lr-0.1.pt \
    --validation-file output/wikipedia-en/validation.txt \
    --test-file output/wikipedia-en/test.txt \
    --output output/wikipedia-en-continued.pt
```

### Compiled online updates

Online training compiles input injection, matrix sampling and application,
score accumulation, stopping tests, and emission with PyTorch. Row tiles
bound scratch memory and use the same pre-update state. The host checks the
deadline once per round. Training automatically selects CUDA, then MPS,
and fails without a supported GPU.

## Stream a corpus and monitor training

```sh
set -o pipefail
uv run rrt data --corpus wikipedia --language en --no-cache |
  uv run rrt online --input - --output output/wikipedia-en-full.pt
```

`--corpus wikipedia` streams the official Wikimedia
[English](https://dumps.wikimedia.org/enwiki/) and
[French](https://dumps.wikimedia.org/frwiki/) article dumps. The default
snapshot is 2026-12-01: 26.0 GB compressed for English and 7.1 GB for French.
Use `--snapshot YYYYMMDD` to select another complete published dump. The
extractor emits non-redirect article bodies in UTF-8, separated by blank
lines, with MediaWiki markup preserved. See the [Wikimedia Terms of Use](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use)
for the source licensing and attribution terms.

`--no-cache` streams directly to stdout without storing the archive or text.
The downloader checks the published size and checksum when it reaches the
end of the archive; a training pipeline can stop before that point. Without
`--no-cache`, the command verifies the complete download before publishing
the `.txt` file in `.cache/data/` and printing its path. Extracted text needs
more disk space than the compressed download. A cache hit needs no network
access. Use `--data-dir` to change the cache location or `--refresh` to
replace a cached file.

For smaller corpora, `wikipedia-opus` (the default) and `tatoeba` use
sentence-aligned UTF-8 exports from
[OPUS Wikipedia v1.0](https://object.pouta.csc.fi/OPUS-Wikipedia/v1.0/moses/en-fr.txt.zip)
and [OPUS Tatoeba v2023-04-12](https://object.pouta.csc.fi/OPUS-Tatoeba/v2023-04-12/moses/en-fr.txt.zip).
See `uv run rrt data --help` for effective defaults and their sources.

### Simulated cyclic corpus

`rrt data --corpus cyclic` generates a deterministic corpus without a download.
Each of its 1,024 rows repeats one character pattern to fill 72 ASCII
characters, then ends with a newline. Rows cycle through `ab`, `abc`,
`aabb`, and `aaaaab`. Each time a pattern comes around, its starting
character advances by one position. The newline is part of the byte
stream that the trainer learns.

```sh
uv run rrt data --corpus cyclic --no-cache |
  uv run rrt online --input - --width 8 --lanes 8 \
    --max-bytes 4096 --output output/cyclic.pt
```

Omit `--no-cache` to write and print the versioned cache path
`.cache/data/cyclic-v1.txt` instead. The language and snapshot options
do not affect the cyclic corpus.

### Monitor training

Training reads through EOF by default and scores all remaining targets in
a short final block. `pipefail` surfaces download or checksum errors from
the producer; check that the pipeline succeeded if you need a complete
verified dump. Progress goes to stderr and the checkpoint path to stdout.

Set defaults in [`rrt.toml`](../rrt.toml), or select a file with `--config`
or `RRT_CONFIG`. Paths are relative to the working directory. Command
flags override `RRT_*` variables, which override TOML and then packaged
defaults. `uv run rrt online --help` and `uv run rrt monitor --help` show
effective defaults and their sources.

In another terminal, start the dashboard:

```sh
uv run rrt monitor
```

Open <http://127.0.0.1:6006>. TensorBoard logs mean reward, Hamming errors
on emitted bytes, stop and timeout rates, matrix draws, and matrix rounds
per block. A byte with no prediction has no training Hamming sample.
For a different log root, set
`[monitor].log_dir` in `rrt.toml` or pass the same `--log-dir` to training and
monitoring. The standalone TensorBoard package reads the events while
PyTorch continues training.

On a remote GPU workspace, the dashboard listens on the workspace's
loopback interface. Forward the port over SSH to open it locally:

```sh
ssh -N -L 6006:127.0.0.1:6006 gpu-workspace
```

## References

1. R. J. Williams, [“Simple statistical gradient-following algorithms for
   connectionist reinforcement learning”][williams], *Machine Learning*
   8, 229–256, 1992.
2. J. Schulman, N. Heess, T. Weber, and P. Abbeel, [“Gradient Estimation
   Using Stochastic Computation Graphs”][stochastic-graphs], NeurIPS, 2015.

[williams]: https://doi.org/10.1007/BF00992696
[stochastic-graphs]: https://proceedings.neurips.cc/paper_files/paper/2015/hash/de03beffeed9da5f3639a621bcab5dd4-Abstract.html
