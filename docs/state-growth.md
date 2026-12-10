# Start small, then grow the state

RRT can expand a trained state from $N$ to $N+k$ bytes and start the
larger model with the same prediction and stopping behavior. This page
describes the migration and how to make the new coordinates useful.
The current `--resume` restores the saved width; a width migration
needs an explicit checkpoint transformation.

## Before growing: verify the smaller model predicts

In the December 10 Wikipedia follow-up (`run-wrfojsjj`, about 5.89–6.54
million scored bytes), reward stayed near 3.98 while about 99.6% of lanes
reached `STOP`. Emitted bytes still averaged about four wrong bits. This
is chance-level Hamming error for a uniform output byte, so greater
stopping reliability has little left to contribute to reward.

The readout itself is a useful diagnostic. Given a fixed saved state
$S$, the sampled row $v$ adds a contribution of $2^j S_i\pmod{256}$
for each sampled bit $j$ of coefficient $v_i$. Starting at a point mass
at zero, convolve one bit at a time: a bit with probability $p$ and
contribution $d$ replaces the probability mass at byte $y$ by

$$
P_{\mathrm{next}}(y)=(1-p)P(y)+pP(y-d\bmod 256).
$$

This gives the distribution of $vS$ without sampling. For all eight
live states in the follow-up checkpoint at 6,535,000 scored bytes,
that distribution was uniform to numerical precision. Those saved
states could still carry useful information, but the dense sampled
readout did not expose it.

For the next comparison, start with **width 32 and 32 lanes**. The
matrix workload factor $B N^2$ is one sixteenth of width 256 with
eight lanes, while each byte gets four times as many rollout samples.
More lanes can reduce sampling noise; they cannot make a uniform
readout informative. Make the readout select one designated state byte,
or use a small, explicitly sparse row, before widening. If you also need
to make the initial state informative, give the model a deterministic
copy or shift path for recent bytes and add learned connections in a
small number of places. Keep the stopping mechanism fixed for this
comparison. Evaluate Hamming error on emitted bytes and stop rate
separately against a per-bit majority or previous-byte baseline on the
same held-out text.

## Embed the old computation

All entries below are over $R=\mathbb Z/256\mathbb Z$. Append the new
coordinates after the old ones. Embed the initial state, input and
feedback columns, and stopping and output rows as follows:

$$
S'_0=\begin{pmatrix}S_0\\0\end{pmatrix},\qquad
b'_t=\begin{pmatrix}b_t\\0\end{pmatrix},\qquad
c'_t=\begin{pmatrix}c_t\\0\end{pmatrix},\qquad
u'_t=(u_t,\ 0),\qquad v'_t=(v_t,\ 0).
$$

For each inner update, start with a block-diagonal matrix:

$$
A'_{t,i}=
\begin{pmatrix}
A_{t,i} & 0\\
0 & I_k
\end{pmatrix}.
$$

Copy the old **Bernoulli logits** into the corresponding prefix or
top-left block of each tensor. Keep the old clock coordinate where it
was; do not reinitialize it at the end of the wider state. The new
zeros and identity entries are deterministic bytes. They need explicit
fixed-bit masks or equivalent structural settings: a logit of zero
would sample a fair bit.

The first $N$ coordinates after injection equal the old injected state.
Every matrix update applies the old $A_{t,i}$ to those coordinates, so
by induction they equal the old state at every stopping test. The
stopping row sees only those coordinates, so it hits the same `STOP`
at the same iteration and the output row emits the same byte. With the
same cap, reboot flags, and old draws, timeouts and feedback also match.
Copying logits preserves this **distribution**. An ordinary seed does
not guarantee the same realized draws after changing a tensor shape;
use explicit paired old draws or a separate old-block RNG stream if a
bit-for-bit comparison is needed.

## Initialize useful new coordinates, then connect them

1. **Run the new state without affecting the old computation.** Replace
   the bottom row of matrix blocks with $(C_{t,i},D_{t,i})$, and give the
   new coordinates their own input or feedback entries if useful. For
   example, use a deterministic $C$ to copy selected old registers into
   new ones and a sparse $D$ to shift or retain them. Keep the upper-right
   block and the extensions of $u_t$ and $v_t$ zero. The new registers
   can collect information while the old predictions remain intact.
2. **Give the new state a measurable effect on prediction.** A disconnected
   register gets no expected task credit. Expose a small number of new
   coordinates to a candidate readout, and score that readout on the same
   next-byte targets. A simple option is to try it on a small, explicitly
   scheduled fraction of predictions while keeping the old stopping rule.
   Fixed bits have score $B-p=0$; give only the selected trainable bits
   finite logits when they are enabled.
3. **Let new registers affect old ones after the readout improves.**
   Enable selected upper-right entries only after the candidate is useful.
   Recheck timeout rate and iterations per byte separately before letting
   the stopping row read the new registers. Modulo 256, a new contribution
   can change many output bits at once. Start with a few connections or
   gate their use explicitly; adding tiny independent probabilities to
   thousands of entries can still make at least one change almost certain.

If freezing old logits during these stages, freeze the optimizer's updates
to those entries as well. An existing Adam moment can move a parameter
even on a step with zero current score.

## Migrate a checkpoint at an optimizer boundary

- **Choose the boundary.** Use a snapshot just after an optimizer update,
  when block credit has been cleared. If the available checkpoint is
  mid-block, either apply its pending update in the old shape before
  migrating or explicitly discard the partial block. Those choices
  produce different starting weights; a block boundary avoids the choice.
- **Carry the stream and lanes.** Preserve the consumed-byte cursor, last
  byte, schedule position, existing lane states, idle flags, feedback bytes,
  and reward baselines. Append zero coordinates to each lane state and
  allocate empty traces and score accumulators at the new shapes. Restart
  from the same corpus and saved byte position. Change lane count in a
  separate experiment so the effect of added state is measurable.
- **Choose how to initialize Adam.** Resetting Adam for the widened model
  is a simple first experiment and preserves the initial predictions.
  To keep momentum, copy old first and second moments along the same
  tensor slices and zero the new slots. Treat the old and new optimizer
  ages separately if the new slots need fresh bias correction.
- **Write a new checkpoint and verify it.** Record the expanded width
  and any fixed-bit masks with the migrated state. Check predictions,
  `STOP` times, and timeouts using paired draws before training on the
  new connections. Then compare held-out prediction error, coverage, and
  bytes per second before expanding again. At fixed lane count, doubling
  the width roughly quadruples dense matrix work and eligibility memory.
