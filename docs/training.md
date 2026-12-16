# Online next-byte training with REINFORCE

`rrt online` trains the [RRT byte-state model](architecture.md) directly on
a stream. It predicts after each input byte and scores that prediction when
the next real byte arrives. Lanes carry state across bytes, and one optimizer
step combines the scores from a block of observed targets. Use
[`rrt train`](#train-with-fixed-windows) for fixed-window training.
For a worked derivation starting with a single Bernoulli draw, see
[From a sampled bit to REINFORCE](convergence.md#from-a-sampled-bit-to-reinforce).

## Parallel rollouts and reward

Maintain $B$ parallel rollouts, called lanes. Use $i$ for the lane, $t$
for the byte index starting at zero, and $j$ for a shared logit. All
lanes observe the same contiguous stream and carry separate states.
After consuming $x_t$, a live lane emits $y_{i,t}$ if it reaches `STOP`.
The ensemble predicts each bit by majority vote among emitted bytes
(ties give zero) and abstains if no lane emits. The true byte $x_{t+1}$
scores the predictions before it becomes the next input. Only lane
rewards enter the training objective.

At the first tick all lanes start fresh ($M_{i,0}=1$). Before each later
tick, sample an independent reboot flag
$M_{i,t}\sim\operatorname{Bernoulli}(\rho_t)$ for every lane, including
idle ones. The configured probability $0<\rho_t\le1$ depends only on the
number of targets already scored. A flagged lane draws a fresh $S_0$
and clears its trace, discount age, and feedback byte. The shared
logits and baseline persist.

There are $B\rho_t$ reboots in expectation. The chance that a lane
does not reboot in the next $k$ ticks is
$\prod_{h=1}^k(1-\rho_{t+h})$. At constant $\rho$, the mean time between
reboots is $1/\rho$. With constant $\rho$ and reward discount $\gamma$,
the combined effective weight on a reward $k$ ticks away is
$[\gamma(1-\rho)]^k$ within a segment. Use $\gamma=1$ to let random
reboots alone set that discount.

The reward for an emitted byte is the number of matching bits:

$$
r_{i,t}=8-d_H(y_{i,t},x_{t+1})
       =8-\operatorname{popcount}(y_{i,t}\oplus x_{t+1}).
$$

An exact match earns $8$; eight wrong bits earn $0$. Each live lane gets
its own budget of up to $K_t$ matrix updates. Test the injected state
at iteration zero, and freeze at the first hit even if other lanes are
still running. On timeout, charge $r_{i,t}=-\lambda$, discard the state,
and leave the lane idle until its next reboot. Idle lanes earn zero.
The timeout step still credits the model draws that led to it.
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

## Summed returns and eligibility traces

Hold logits fixed within each optimizer block. Condition on the states
carried into the block and on the reboot flags. Block edges and reboots
divide each lane into credit segments: a fresh state at a reboot does
not depend on the previous segment's model draws. For one segment of
$H$ ticks indexed locally from zero, the weighted reward is
$\sum_{t=0}^{H-1}\gamma^t r_t$ and its log-probability gradient is the
sum of the actual draw scores $z_t$. By the [REINFORCE identity][williams],
multiply weighted reward by that gradient and take the expectation.

For $z_s$, earlier rewards and a pre-draw baseline $b_s$ have zero
expected product with the score. Grouping the remaining terms by the
tick at which the reward arrives gives

$$
\begin{aligned}
G_s &= \sum_{t=s}^{H-1}\gamma^{t-s}r_t,\\
\sum_{s=0}^{H-1}\gamma^s(G_s-b_s)z_s
&=\sum_{t=0}^{H-1}\gamma^t\left(r_t\sum_{s=0}^t z_s-b_tz_t\right).
\end{aligned}
$$

The inner sum is the eligibility trace $e_{i,t}$. Clear it for rebooted
lanes and add the current score. Let $a_{i,t}$ count scored bytes since
the last reboot or optimizer block boundary. The per-byte estimate is

$$
\begin{aligned}
e_{i,t} &= (1-M_{i,t})e_{i,t-1}+z_{i,t},\\
\widehat g_t&=\frac{1}{B}\sum_{i=1}^{B}
\gamma^{a_{i,t}}\left(r_{i,t}e_{i,t}-b_{i,t} z_{i,t}\right).
\end{aligned}
$$

![Three ticks show how to sum the draw scores and use the eligibility trace, reward, and baseline to compute a gradient contribution.](training/figures/score-credit.svg)

## Moving averages and logit updates

Each lane's baseline is an exponentially weighted moving average of its
past immediate rewards. Initialize it to zero and update it only after
scoring the current prediction:

$$
b_{i,t+1}=\beta b_{i,t}+(1-\beta)r_{i,t},\qquad 0\le\beta<1.
$$

Subtract this baseline against the **current** score: it can depend on
earlier draws in the trace. During prediction, the trainer adds each draw's
score to its lane trace and reduces the baseline correction across lanes
into a shared-size buffer. Scoring combines that correction with the
reward-weighted traces. There is no separate matrix-sized current-score
buffer per lane, and an unmatched forecast never contributes its correction.
The trainer averages $\widehat g_t$ over the block and supplies its negative
directly to Adam. The logits do not track autograd and the trainer does not
differentiate through sampled bits, byte arithmetic, or `STOP`.
After each optimizer step it clears the traces and discount ages and
refreshes the probabilities. Surviving lanes retain their byte state.
The update estimates the block's conditional objective, with credit
truncated across optimizer boundaries. See
[REINFORCE convergence](convergence.md) for the proof, the conditions
for convergence, and the effects of applying partial gradients early.
A last forecast with no target makes no contribution. The Python API
can apply a final partial block with `OnlineTrainer.finish()`.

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
have been scored, across optimizer blocks. In this example the cap
grows from 4 to 16 and the expected time between reboots grows from 8
to 64 bytes at the final constant rate. Lowering the reboot rate lets
state and credit persist longer; `--block-size` still caps the number
of bytes that can share credit. A lower rate also keeps timed-out lanes
idle longer, so track idle rate as you change the schedule.

Use `--input -` for stdin, `--max-bytes` to limit the stream including the
first input byte, and `[online]` in [`rrt.toml`](../rrt.toml) for defaults.
Fresh online and fixed-window runs default to an Adam learning rate of
`0.1`. Set `--learning-rate` or `learning_rate` under the corresponding
`[online]` or `[train]` section to override it.
The [`OnlineTrainer.predict` and `score` API](../src/rrt/online.py)
exposes the ensemble forecast separately from the scored report.
`uv run rrt monitor` shows `online/mean_reward`, lane and ensemble
Hamming errors, stop/timeout/idle rates, reboots, and the active
schedules. `--log-every` sets the sampling interval in scored bytes
(default 10).

### Structured initialization

Fresh models start from a byte template. For a template bit $B^*$,
the initial Bernoulli probability is
$p=\epsilon+(1-2\epsilon)B^*$ and the parameter is its logit.
A template byte of `1` therefore starts with only its low bit near one.
Each epsilon can be set separately in `[online]` or `[train]` in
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
last scored boundary on completion or Ctrl-C. Change
`[online].checkpoint_every` or pass `--checkpoint-every`; `0` saves only
at exit. The saved weights reflect the last completed optimizer block,
with any unfinished block's credit preserved for resuming.

Pass a checkpoint to `--resume` and choose a new `--output` path for each
continuation. `--resume` leaves the starting checkpoint untouched. For
runs made before this change, use the `*.resume.pt` file as input; the
old weights export does not contain the training state.

The snapshot preserves the logits, Adam state (including its learning
rate), random generator, lane states, partial-block credit, schedules, and
input position. For a file, the trainer seeks to the saved position. For
stdin, replay the same stream from byte zero; the trainer skips bytes it
already consumed. Resume on the original device type. `--max-bytes` is an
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

Online training compiles matrix sampling, multiplication, and the
reward-credit reduction with PyTorch. Large matrices are sampled in row
tiles to bound random draws and reduction scratch memory. Every tile uses
the same pre-update state. The trainer checks `STOP` after all tiles have
produced the new state. `--backend eager` uses the same estimator without
compilation.

## Train with fixed windows

```sh
set -o pipefail
uv run rrt data --corpus wikipedia --language en --no-cache |
  uv run rrt train --input - --until-eof --output output/wikipedia-en-full.pt
uv run rrt data --corpus wikipedia --language fr --no-cache |
  uv run rrt train --input - --until-eof --output output/wikipedia-fr-full.pt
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

### Monitor the stream

With `--input -`, the CLI reads one batch at a time from stdin using consecutive,
non-overlapping windows. By default, it runs 30 updates and reads
`--batch-size` × `--sequence-length` bytes per update. A stream that ends
before the requested `--steps` finish produces an error without a checkpoint.

With `--until-eof`, training processes the final partial batch if it contains
complete windows and discards any trailing bytes shorter than one window.
The checkpoint is saved after EOF. `pipefail` surfaces download or checksum
errors from the producer; the trainer sees EOF on stdin even if the producer
fails. For a checkpoint from a verified complete dump, check that the
pipeline succeeded. Streaming progress reports how many bytes the trainer
has read.

`--sequence-length` counts bytes, including the last target. Training
progress goes to stderr; the checkpoint path goes to stdout.

Set defaults in [`rrt.toml`](../rrt.toml), or select a file with `--config`
or `RRT_CONFIG`. Paths are relative to the working directory. Command
flags override `RRT_*` variables, which override TOML and then packaged
defaults. `uv run rrt train --help` and `uv run rrt monitor --help` show
effective defaults and their sources. The checkpoint holds the model
state dict, width, and stop byte; choose a new `--output` path for each run.

In another terminal, start the dashboard:

```sh
uv run rrt monitor
```

Open <http://127.0.0.1:6006>. Terminal progress shows the mean reward per
emitted byte (out of 8), the mean sequence return including timeout penalties,
and the number of timeouts. TensorBoard logs these reward metrics as well as
sequence loss, Hamming errors per emitted byte, timeout rate, completed
predictions, and matrix draws. A batch that emits no predictions has
no per-byte reward or Hamming sample. For a different log root, set
`[monitor].log_dir` in `rrt.toml` or pass the same `--log-dir` to training and
monitoring. The standalone TensorBoard package reads the events while
PyTorch continues training.

### Train on a GPU workspace

The CLI uses compiled PyTorch and selects CUDA when available, otherwise
CPU. Use `--device cpu` to force CPU, or `--backend eager` to skip
compilation. On a compatible Mac, select the Apple GPU with
`--device mps`. To select CUDA explicitly on a Linux NVIDIA GPU
workspace, run:

```sh
uv run rrt data --corpus wikipedia --language en --no-cache |
  uv run rrt train --input - --device cuda --until-eof --output output/wikipedia-en-full.pt
```

Run `uv run rrt monitor` on the workspace as well. The dashboard listens
on its loopback interface. If you connect over SSH, forward the port from
your machine and open the same local address in your browser:

```sh
ssh -N -L 6006:127.0.0.1:6006 gpu-workspace
```

A single GPU workspace can run this trainer directly; cluster scheduling
is optional.

## References

1. R. J. Williams, [“Simple statistical gradient-following algorithms for
   connectionist reinforcement learning”][williams], *Machine Learning*
   8, 229–256, 1992.
2. J. Schulman, N. Heess, T. Weber, and P. Abbeel, [“Gradient Estimation
   Using Stochastic Computation Graphs”][stochastic-graphs], NeurIPS, 2015.

[williams]: https://doi.org/10.1007/BF00992696
[stochastic-graphs]: https://proceedings.neurips.cc/paper_files/paper/2015/hash/de03beffeed9da5f3639a621bcab5dd4-Abstract.html
