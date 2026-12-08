# Online next-byte training with REINFORCE

This proposal trains the [RRT byte-state model](architecture.md) directly on
a stream. Each tick scores the next-byte predictions and updates shared
logits. The [streaming CLI](#stream-a-corpus-with-the-current-cli) currently
uses fixed windows and does not implement this online update.

## Parallel rollouts and reward

Maintain $B$ parallel rollouts, called lanes. Use $i$ for the lane, $t$ for
the training tick, and $j$ for a shared logit. Each live lane reads
contiguous text and carries its byte state across ticks. After consuming
$x_{i,t}$, it emits $y_{i,t}$ if it reaches `STOP`. The true next byte
$x_{i,t+1}$ scores that prediction and then becomes the next input.

At the first tick, all lanes start fresh ($M_{i,1}=1$). Before each later
tick, sample an independent renewal flag
$M_{i,t}\sim\operatorname{Bernoulli}(\rho)$ for every lane, including idle
ones. The small probability $0<\rho<1$ is fixed independently of the model.
A flagged lane draws a fresh $S_0$ and clears its trace and feedback byte.
The shared logits and moving averages persist.

Summing the $B$ independent flags gives a binomial renewal count with
mean $B\rho$. A cycle lasts more than $k$ ticks if the next $k$ renewal
flags are zero, so $\Pr(H>k)=(1-\rho)^k$ for $k\ge0$. Summing this
geometric series gives $\mathbb E[H]=1/\rho$. With $B=100$ and $\rho=0.01$,
that is one renewal per tick and 100 ticks per cycle, both on average.

The reward for an emitted byte is the number of matching bits:

$$
r_{i,t}=8-d_H(y_{i,t},x_{i,t+1})
       =8-\operatorname{popcount}(y_{i,t}\oplus x_{i,t+1}).
$$

An exact match earns $8$; eight wrong bits earn $0$. If the lane does not
reach `STOP` within the allowed number of matrix updates, it incurs a
separate penalty $r_{i,t}=-\lambda$ and makes no more draws or predictions
until renewal. These idle ticks earn zero.

For a single lane and cycle, omit the lane index and number its ticks
$1,\ldots,H$. A draw at tick $s$ is credited with the rewards from that
tick through the end of the cycle:

$$
G_s=\sum_{t=s}^{H}r_t.
$$

For example, immediate rewards of $6$, $4$, and $8$ give a return of
$18$ for the first draw, $12$ for the second, and $8$ for the third.

For fixed logits $\theta$ and a common distribution of text spans across
cycles, the long-run reward per tick is the total reward divided by total
ticks. In expectation per cycle, divide expected total reward by expected
cycle length.
Thus maximize
$J(\theta)=\mathbb E_\theta[G_1]/\mathbb E[H]=\rho\,\mathbb E_\theta[G_1]$,
where the expectation includes text spans, model draws, and renewal times.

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

The probability of a realized cycle, given its text and renewal flags,
is the product of the probabilities of its actual draws. Thus its
log-probability gradient is $\sum_{s=1}^{H} z_s$. Differentiating the
expectation in $J$ uses $\nabla P=P\nabla\log P$: multiply the total
reward by this score and take its expectation. This is the
[REINFORCE identity][williams].

For the score at tick $s$, earlier rewards have zero expected product
with $z_s$ because they were known before its draws. The same holds for
a baseline $b$ chosen before the cycle. This lets us replace $G_1$ by
$G_s-b$ for that score. Expanding $G_s$ and grouping terms by the tick
at which the reward arrives gives

$$
\begin{aligned}
\nabla_\theta J
&=\rho\,\mathbb E_\theta\!\left[\sum_{s=1}^{H}(G_s-b)z_s\right]\\
&=\rho\,\mathbb E_\theta\!\left[
 \sum_{t=1}^{H}\left(r_t\sum_{s=1}^{t}z_s-bz_t\right)\right].
\end{aligned}
$$

The inner sum becomes the eligibility trace $e_{i,t}$: keep the previous
sum when $M_{i,t}=0$, clear it when $M_{i,t}=1$, then add the current
score. Each lane contributes the corresponding term above, and averaging
across the $B$ lanes gives the estimate per tick:

$$
\begin{aligned}
e_{i,t} &= (1-M_{i,t})e_{i,t-1}+z_{i,t},\\
\widehat g_t&=\frac{1}{B}\sum_{i=1}^{B}
\left(r_{i,t}e_{i,t}-b_i z_{i,t}\right).
\end{aligned}
$$

The factor $\rho$ is already accounted for when averaging over ticks:
one cycle's expected contribution is spread over $1/\rho$ ticks. Each
reward credits the lane's scores since renewal without storing the draws.

![Three ticks show how to sum the draw scores and use the eligibility trace, reward, and baseline to compute a gradient contribution.](training/figures/score-credit.svg)

## Moving averages and logit updates

An exponentially weighted moving average (EWMA) keeps a fraction
$\beta$ of its old value and takes $1-\beta$ of the new observation.
Repeating this update gives an observation from $k$ updates ago weight
$(1-\beta)\beta^k$. Use separate coefficients for the return baseline and
the gradient.

To observe completed returns, maintain a running sum $C_{i,t}$ in each
lane. Like the score trace, it clears at renewal and then adds the current
observation, here the reward:

$$
C_{i,t}=(1-M_{i,t})C_{i,t-1}+r_{i,t}.
$$

On tick $t$, before clearing the renewed lanes' accumulators, let $c_t$
be the mean of their completed sums $C_{i,t-1}$. Update the baseline
EWMA and give each renewed lane its new value:

$$
\bar G_t=\beta_r\bar G_{t-1}+(1-\beta_r)c_t,
\qquad 0\le\beta_r<1.
$$

Initialize $\bar G_0$ and all lane accumulators to zero. If no cycle
completes, including at the first tick, keep $\bar G_t=\bar G_{t-1}$.
A renewed lane takes $b_i=\bar G_t$ before drawing its new $S_0$ and
keeps that baseline for the cycle. The model's optional feedback byte,
by contrast, receives the previous prediction's immediate reward.

The gradient EWMA uses the tick estimate $\widehat g_t$ as its observation.
Starting with $m_0=0$, take a step of size $\alpha>0$ along the smoothed
gradient to increase the objective:

$$
m_t=\beta_g m_{t-1}+(1-\beta_g)\widehat g_t,\qquad
\theta_{t+1}=\theta_t+\alpha\,m_t,\qquad 0\le\beta_g<1.
$$

If using Adam, its first moment supplies the gradient EWMA: pass
$-\widehat g_t$ to the descent optimizer. Updates within a cycle reuse
scores computed under earlier logits, so the online update approximates
the fixed-logit gradient derived above.

## Stream a corpus with the current CLI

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
