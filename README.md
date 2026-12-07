# RRT

Reinforced Random Transition

## Train a next-byte predictor

```sh
uv sync
uv run rrt train --input corpus.bin --output output/model.pt
```

Use any raw byte file, or omit `--input` for a built-in example. The command
uses the Torch CPU backend by default on machines without CUDA and Triton.
On a compatible Linux CUDA machine, select the fused kernel explicitly with
`--backend triton`. See `uv run rrt train --help` for options and defaults.
The [training guide](docs/training.md) explains the objective, gradient, and
checkpoint.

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
