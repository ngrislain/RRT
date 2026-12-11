# RRT

Reinforced Random Transition

## Train and monitor a next-byte predictor

### Online training on English Wikipedia

From the repository root, start a fresh online run on the Apple GPU.
The default model has 256 state bytes per lane and 32 lanes:

```sh
set -o pipefail
uv run rrt data --corpus wikipedia --language en --no-cache |
  uv run rrt online --input - --device mps --output output/wikipedia-en-256x32.pt
```

The schedules in [`rrt.toml`](rrt.toml) raise the per-lane matrix cap from
4 to 8 to 16 and lower the reboot probability from `0.125` to `0.0625`
to `0.015625` after 1,000 and 5,000 scored bytes. The command trains
through EOF. For a shorter run, add `--max-bytes 10000` to `rrt online`.
Archive checksum verification requires consuming the full stream.
See [Online training](docs/training.md) for the estimator and schedule tuning.

Online training logs every 10 scored bytes and saves a resumable checkpoint
to `--output` every 1,000 scored bytes by default, on completion, and on
Ctrl-C. To continue, replay the same input, pass
`--resume output/wikipedia-en-256x32.pt`, and choose a new `--output` path.
The starting checkpoint is read-only. See
[resuming online training](docs/training.md#resume-online-training) for
the full command.

Add `--validation-file validation.txt --test-file test.txt` to log
[held-out loss and the copy baseline](docs/training.md#track-validation-and-test-loss)
while training.

### Fixed-window training

To train on fixed windows, stream the full English Wikipedia article dump:

```sh
set -o pipefail
uv run rrt data --corpus wikipedia --language en --no-cache |
  uv run rrt train --input - --until-eof --output output/wikipedia-en-full.pt
```

Use `--language fr` and a different checkpoint path for French Wikipedia.
`--until-eof` trains until the stream ends and then saves the checkpoint.
Without it, the default is 30 updates (4,320 bytes at the default batch and
window sizes). `pipefail` makes the pipeline report a download or checksum
failure.

`--no-cache` streams UTF-8 article bodies with wiki markup directly to
training. Without it, `rrt data` caches the text in the git-ignored
`.cache/data/` directory and prints the file path. For a smaller corpus,
choose `wikipedia-opus` (the default) or `tatoeba`.

In a second terminal, run `uv run rrt monitor` and open
<http://127.0.0.1:6006> for TensorBoard. Training shows live Rich progress in
a terminal and writes a new TensorBoard run under `output/tensorboard`.

Edit [rrt.toml](rrt.toml) to set project defaults, or run `uv run rrt train`
in a terminal to pick a corpus. Text is read as bytes. Training uses
compiled PyTorch. Select an Apple GPU with `--device mps` or a CUDA GPU
with `--device cuda`. The [training guide](docs/training.md) covers
configuration, monitoring, and the learning objective.

## Computation model

The state is a column vector of $N$ bytes over
$R = \mathbb{Z}/256\mathbb{Z}$. Starting from $S_0$, the model processes
input bytes $x_1, \ldots, x_T$ in order. At step $t$, it adds the input
contribution $b_t x_t$ and the reward contribution $c_t r_t$ to $S_{t-1}$.
The reward $r_t \in R$ is computed before the updates and can be set to zero
when no reward is supplied. The model then applies successive
$N \times N$ matrices $A_{t,1}, A_{t,2}, \ldots$ until the stopping row
$u_t$ reads the designated stop byte $s \in R$. Both $b_t$ and $c_t$ are
$N \times 1$ columns, and $u_t$ and $v_t$ are $1 \times N$ rows, all over $R$.

Every entry of $A_{t,i}, b_t, c_t, u_t,$ and $v_t$ is sampled bit by bit
from Bernoulli distributions. Each coefficient byte has eight Bernoulli
probability slots, which are eight distinct parameters if left untied.
The columns and rows are drawn once per input step and held fixed within it.
Each inner multiplication uses the next matrix draw. All vector and
matrix arithmetic is modulo 256.

$$
\begin{aligned}
P_{t,0} &= I,\qquad P_{t,n}=A_{t,n}\cdots A_{t,1}\quad(n\ge 1),\\
S_t &= P_{t,n_t}(S_{t-1} + b_t x_t + c_t r_t),\\
n_t &= \min\{n \in \mathbb{Z}_{\ge 0} :
    u_t P_{t,n}(S_{t-1} + b_t x_t + c_t r_t) = s\}.
\end{aligned}
$$

If the state immediately after adding both contributions meets the stopping
condition, then $n_t = 0$. If no such $n$ exists, the step does not halt.
When step $t$ halts, a separate $1 \times N$ row $v_t$ over $R$ reads
the output byte $y_t = v_t S_t$ from the resulting state.

See the [architecture documentation](docs/architecture.md) for derivations,
expressivity proofs, and worked examples.
