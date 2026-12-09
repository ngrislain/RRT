# RRT computation model

RRT processes a byte stream with a persistent vector of bytes. Each input step
adds an input byte and an optional reward to the state, applies a sequence of
sampled update matrices until a stopping test passes, and emits one byte.
Each coefficient byte is sampled bit by bit. The stopping time provides
branching even when the sampling probabilities specify a deterministic program.

## State, input, and output

Let $R = \mathbb{Z}/256\mathbb{Z}$. All scalar, vector, and matrix arithmetic
below is over $R$ unless stated otherwise. The ring has zero divisors:
$2 \cdot 128 = 0$ in $R$. The update only needs addition and multiplication,
so it does not require division or an invertible matrix. See
[Judson, §3.1][judson] for modular arithmetic.

- $S_0 \in R^N$ is the initial state, and $S_t \in R^N$ is the column state
  after step $t$.
- $x_t,r_t \in R$ are the input and reward bytes, with $r_t=0$ when there is
  no reward. The reward is available before the updates for step $t$.
- $b_t,c_t \in R^{N \times 1}$ inject the input and reward. For $i\ge 1$,
  $A_{t,i} \in R^{N \times N}$ is the matrix for the $i$-th multiplication
  in step $t$.
- $u_t,v_t \in R^{1 \times N}$ are the stopping and output rows. The scalar
  $s \in R$ is the designated `STOP` byte; $y_t \in R$ is the emitted byte.

![Flow of one input step: add input and reward, test the state, apply the next sampled matrix on failure, and emit on success.](architecture/figures/input-step.svg)

*Figure 1. The stopping test runs before the first multiplication and after
each subsequent multiplication.*

### Bernoulli sampling and parameter count

Draw $b_t,c_t,u_t,v_t$ once per input step. Each multiplication uses its
own draw of $A_{t,i}$. For any coefficient byte $w$ in these objects, let
$B_{w,j}$ be its $j$-th bit and $p_{w,j}$ the probability that this bit is
one, for $j=0,\ldots,7$. With the probabilities fixed for the draw,

$$
B_{w,j}\sim\operatorname{Bernoulli}(p_{w,j}),\qquad
w=\sum_{j=0}^{7} 2^j B_{w,j} \pmod{256}.
$$

See [Blitzstein and Hwang, §3.3][probability] for the Bernoulli distribution.
The sampling rule can make the probabilities depend on the input. Bitwise
marginals alone leave the dependence between draws unspecified; examples
that need independence state that assumption.

There are **eight Bernoulli probability slots per coefficient byte**. For
example, specifying $k$ matrix slots for a step means specifying $kN^2+4N$
coefficient bytes across the matrices, two injection columns, and two
readout rows. That makes $8(kN^2+4N)$ probability parameters if all slots
are untied. Tying probabilities across entries, steps, or iterations
reduces the number of distinct parameters without reducing the number of
bits sampled.

### Deriving the recurrence

Define $Z_t$ as the state just after the input and reward are added. Write
$W_{t,k}$ for the state after $k$ multiplications in step $t$:

$$
\begin{aligned}
Z_t &= S_{t-1} + b_t x_t + c_t r_t,\\
W_{t,0} &= Z_t,\\
W_{t,k+1} &= A_{t,k+1} W_{t,k}.
\end{aligned}
$$

For a realized sequence of matrix draws, define the ordered product
$P_{t,0}=I$ and $P_{t,k}=A_{t,k}\cdots A_{t,1}$ for $k\ge 1$. The first
matrix applied appears rightmost. By induction, $W_{t,k}=P_{t,k}Z_t$:
the base case uses $P_{t,0}=I$, and
$W_{t,k+1}=A_{t,k+1}P_{t,k}Z_t=P_{t,k+1}Z_t$.
Taking the first state for which $u_tW_{t,k}=s$ gives

$$
\begin{aligned}
n_t &= \min\{n \in \mathbb{Z}_{\ge 0} : u_t P_{t,n} Z_t = s\},\\
S_t &= P_{t,n_t}(S_{t-1} + b_t x_t + c_t r_t),\\
y_t &= v_t S_t.
\end{aligned}
$$

The product describes the sequence of updates; evaluating a step only
requires applying each matrix to the current state vector. If $u_t Z_t=s$,
then $n_t=0$ and the step emits directly from $Z_t$. If no iterate meets
the test, write $n_t=\infty$; the step does not halt and emits no byte.
Finite counts are ordinary integers, not residues modulo 256.

## Stopping and fixed-width memory

**Width alone does not bound the first hit.** A repeated vector can be
followed by a different matrix draw. At width one take $Z_t=(1)$,
$u_t=(1)$, and $s=0$. Independently at each iteration, sample the low
bit of the single entry of $A_{t,i}$ with probability $p$ and set all
other bits to zero. Until the first zero draw the state stays at $(1)$;
that draw changes it to $(0)$, so the test passes. For $0<p<1$ and
integer $k\ge 0$,

$$
\Pr(n_t>k)=p^k,\qquad
\Pr(n_t=k+1)=p^k(1-p).
$$

Surviving $k$ draws requires $k$ consecutive ones; stopping on the next
draw also requires a zero. This is the first-success distribution
([Blitzstein and Hwang, §4.3][probability]). The step halts almost surely
because $p^k\to0$, but it can exceed any finite iteration limit with
positive probability. At $p=1$ it never halts.

**When a fixed stopping row skips updates.** If step $t-1$ halted and
$u_t=u_{t-1}=u$, then

$$
uZ_t = uS_{t-1} + (ub_t)x_t + (uc_t)r_t
     = s + (ub_t)x_t + (uc_t)r_t.
$$

Thus $n_t=0$ exactly when $(ub_t)x_t+(uc_t)r_t=0$ in $R$, regardless of
the matrix sequence. In particular, a zero input with no reward leaves
the vector unchanged if the sampled stopping row equals the previous row.

**Finite-state upper bound.** The persistent vector stores at most $8N$
bits. Suppose the sampler carries only a finite control state $C$ between
steps, and the law of its draws on a step depends only on that control state,
the RRT vector, and the current input and reward. Each configuration in
$R^N \times C$ and each pair of arriving bytes then determine a probability
law over the next configuration and output byte, with any remaining mass
corresponding to nontermination. This is a stochastic finite-state
transducer at step boundaries, with at most $256^N |C|$ configurations.
Its deterministic special case is a finite-state machine with an output
per input transition; see [Mealy][mealy]. Any extra history used by the
sampler or the reward source is memory of the surrounding system.

## Expressivity

Taking a bit probability of $0$ or $1$ pins the bit to a constant. The
following constructions use those endpoints to specify deterministic
draws. If a sampling rule excludes the endpoints, the proofs do not
establish exact simulation for that restricted rule.

### Any finite-state byte transducer with input-selected matrices

Suppose a transducer has finite state set $Q$, transition $\delta(q,x)$,
and byte output $\lambda(q,x)$. Use a one-hot column $p=e_q$, an output
register $w$, and a two-byte clock $d$. For each input byte $x$, define

$$
D_x e_q=e_{\delta(q,x)},\qquad L_x e_q=\lambda(q,x),\qquad
J=\begin{pmatrix}0&1\\1&0\end{pmatrix}.
$$

These column assignments define $D_x$ and the row $L_x$. Set the probabilities
for $A_{t,1}$ to pin the matrix with linear action
$(p,w,d)\mapsto(D_{x_t}p,L_{x_t}p,Jd)$, where the tuple denotes stacked
coordinates. Pin $b_t=c_t=0$, take $s=0$, and initialize
$d=(1,0)^{\mathsf T}$. On odd steps, $u_t$ reads the first clock byte;
on even steps, it reads the second. The selected clock byte starts at $1$
and becomes $0$ after the swap, so every step halts at $n_t=1$. The new
one-hot column encodes $\delta(q,x_t)$, and the output row $v_t$ selects
$w=\lambda(q,x_t)$. Starting from the one-hot encoding of the initial
machine state, induction on the number of input bytes proves that the two
machines emit the same stream. The construction uses $|Q|+3$ state bytes.

### A NAND gate without input-selected matrices

For fixed draws and a fixed count, $Z_t\mapsto P_{t,n} Z_t$ is linear.
Choosing the count using the stopping test can make the step nonlinear.
To compute NAND on two stored bits $a,b$, keep a constant coordinate $k=1$
and two fresh coordinates $h=g=0$. On this step set $b_t=c_t=0$, use $s=0$,
and choose the following stopping row and update on the coordinates
$(a,b,k,h,g)$:

$$
u_t=(1,\ 1,\ -2,\ 1,\ 0),\qquad
A_{t,1}=\begin{pmatrix}
 1 &  0 & 0 & 0 & 0\\
 0 &  1 & 0 & 0 & 0\\
 0 &  0 & 1 & 0 & 0\\
-1 & -1 & 2 & 0 & 0\\
 0 &  0 & 1 & 0 & 0
\end{pmatrix}.
$$

Extend the row by zero on all other coordinates and leave those coordinates
unchanged under $A_{t,1}$. The initial test value is $a+b-2$. If $(a,b)=(1,1)$,
the step halts immediately, so $g=0$. Otherwise the initial test value is
nonzero modulo 256. One multiplication sets $h=2k-a-b$ and $g=k=1$,
so the new test value is $a+b-2k+(2k-a-b)=0$. The output row can now
select $g=\operatorname{NAND}(a,b)$.

![NAND from the stopping test: both bits set gives zero multiplications and output zero; all other cases give one multiplication and output one.](architecture/figures/nand-from-stop.svg)

*Figure 2. The test determines whether the output byte remains at zero or is
set to one by the matrix.*

No affine expression $\alpha a+\beta b+\gamma$ over $R$ agrees with this
gate on bits: the outputs on $(0,0)$, $(1,0)$, and $(0,1)$ force
$\gamma=1$ and $\alpha=\beta=0$, contradicting the output on $(1,1)$.

**Circuit simulation.** A two-input NAND is functionally complete
([MIT Computation Structures][nand]). For a single-output circuit with
$m$ Boolean inputs and $G$ NAND gates, allocate $m$ input coordinates,
two fresh coordinates per gate, and the shared constant coordinate.
During the first $m$ steps, inject each input bit into its initially zero
coordinate using $b_t$ and take $u_t=0$, $s=0$ so that $n_t=0$.
Then supply one dummy byte per gate and schedule the gate steps in
topological order. If a gate reads the same wire twice, add the two
coefficients for that wire. Each gate preserves previously computed wires
and writes its NAND result, so induction over the gate order proves that
the final readout can select the circuit output. This uses $N=m+2G+1$
state bytes, $m+G$ steps, and at most one multiplication per step.
The probabilities depend on the circuit and the step index; they can all be
chosen before any input arrives. The dummy steps are part of the construction.

## Worked example: accumulating inputs and rewards

Use three coordinates $(d,z,k)$ for a countdown, an accumulated byte, and a
constant. Take $S_0=(0,0,1)^{\mathsf T}$, $b_t=c_t=(1,0,0)^{\mathsf T}$,
$u_t=(1,0,0)$, $s=0$, and $v_t=(0,1,0)$ at every step. Pin each matrix
draw to the same value:

$$
A_{t,i}=\begin{pmatrix}1&0&-1\\0&1&1\\0&0&1\end{pmatrix}.
$$

Each completed step has $d=0$ and $k=1$. Immediately after injection,
$d=x_t+r_t$ in $R$. Each multiplication subtracts one from $d$ and
adds one to $z$, so after $j$ multiplications

$$
W_{t,j}=(x_t+r_t-j,\ z_{t-1}+j,\ 1)^{\mathsf T}.
$$

The first hit is at the integer representative of $x_t+r_t$ in
$\{0,\ldots,255\}$. The emitted byte is
$y_t=z_{t-1}+x_t+r_t=y_{t-1}+x_t+r_t$ in $R$, with $y_0=0$ for this example.

- With $(x_1,r_1)=(3,2)$, the countdown starts at $5$; $n_1=5$ and $y_1=5$.
- With $(x_2,r_2)=(254,2)$, the contributions sum to zero modulo 256;
  $n_2=0$ and $y_2=5$.

## Scope of the model

The constructions establish expressivity under specific sampling rules.
A direct dense implementation costs $O(N+n_tN^2)$ ring operations per
completed step, excluding the cost of drawing bits and generating probabilities
or rewards. Finding small widths, short stopping times, and reusable sampling
rules for a task remains a separate design problem.

The reward byte changes the state through $c_t r_t$. A learning mechanism
would also need to specify how feedback changes the Bernoulli probabilities.
The [training guide](training.md) derives the online REINFORCE update
for shared Bernoulli logits, including scheduled budgets and lane reboots.

## Implementation option: sample inside a Triton kernel

Load a tile of probabilities, generate its bits using Triton's counter-based
Philox RNG, pack the bits into coefficient bytes, and multiply the tile by
the current state. This avoids writing the sampled $A_{t,i}$ to device memory.
Draw the four smaller columns and rows once per input step and reuse them.
Assign distinct seed/offset/output-lane combinations to distinct draws,
using logical indices for the trajectory, outer step, inner iteration,
coefficient object, entry, and bit. The same logical draws can then be
reproduced under different tilings. Triton's [seeded dropout tutorial][dropout]
uses the same on-demand RNG pattern.

- **General probabilities.** Generate a separate uniform variate per bit
  with [`tl.rand`][rand] and compare it with that bit's probability. A single
  shared variate would correlate the bits.
- **Fair bits.** When all eight probabilities for a byte are $1/2$, use a
  random byte directly. [`tl.randint4x`][randint4x] supplies four 32-bit
  words per counter, which can be split into sixteen such bytes.
- **Quantized probabilities.** If $p_j=q_j/256$ with $0\le q_j\le256$,
  compare a uniform random byte $U_j$ with $q_j$ for each bit:
  $B_j=\mathbf{1}\{U_j<q_j\}$. Exactly $q_j$ of the 256 possible byte values
  pass, so the success probability is $q_j/256$. Rounding general $p_j$ to
  this grid changes each bit probability by at most $1/512$. The comparison
  must accommodate the endpoint $q_j=256$.

Signed `int8` representatives give the same residues modulo 256 as the
original bytes. Accumulate products as integers and keep the low eight bits
of each result. Use a wide enough accumulator or reduce partial sums modulo
256 before they overflow. [`tl.dot`][dot] supports `int8` operands and
`int32` accumulators for suitable matrix tiles. A direct multiply-and-reduce
is a simpler starting point for a single state vector. If multiple states
intentionally share one matrix draw, packing them as columns can amortize
sampling and use matrix–matrix tiles.

When one Triton program can hold a full trajectory's state and compute its
update, it can loop locally and check `STOP` without a host round trip per
iteration. When the update is split across programs, complete the vector
and the stopping reduction before starting the next iteration, for example
with separate kernel launches. A finite execution budget would need to
distinguish a timeout from a successful stop.

Fusion saves sampled-matrix traffic, but an untied matrix still has eight
probabilities per entry: storing them as `float32` takes 32 bytes per
coefficient. Probability sharing or quantization can reduce that traffic.
The experimental Triton backend implements the general-probability matrix
draw with each matvec and accumulates its scores in the same kernel. The
[CLI trainer](training.md#compiled-online-updates) defaults to the compiled
PyTorch update. Online training samples large matrices in row tiles and
compiles the per-tile reward-credit reduction. Fair-bit and quantized
sampling remain implementation options.

## References

1. Thomas W. Judson, *Abstract Algebra: Theory and Applications*,
   [§3.1, “Integer Equivalence Classes and Symmetries”][judson].
2. George H. Mealy, [“A Method for Synthesizing Sequential Circuits”][mealy],
   *Bell System Technical Journal* 34(5), 1045–1079, 1955.
3. Chris Terman, [“Combinational Logic,” annotated slides][nand],
   MIT OpenCourseWare 6.004, *Computation Structures*, Spring 2017.
4. Joseph K. Blitzstein and Jessica Hwang, [*Introduction to Probability*][probability],
   2nd ed., Chapman & Hall/CRC, 2019, §§3.3 and 4.3.
5. Triton documentation, [“Low-Memory Dropout”][dropout], and API references for
   [`tl.rand`][rand], [`tl.randint4x`][randint4x], and [`tl.dot`][dot].

[judson]: https://twjudson.github.io/aata-files/aata-html/groups-section-mod-n-sym.html
[mealy]: https://doi.org/10.1002/j.1538-7305.1955.tb03788.x
[nand]: https://ocw.mit.edu/courses/6-004-computation-structures-spring-2017/pages/c4/c4s1/
[probability]: https://doi.org/10.1201/9780429428357
[dropout]: https://triton-lang.org/main/getting-started/tutorials/04-low-memory-dropout.html
[rand]: https://triton-lang.org/main/python-api/generated/triton.language.rand.html
[randint4x]: https://triton-lang.org/main/python-api/generated/triton.language.randint4x.html
[dot]: https://triton-lang.org/main/python-api/generated/triton.language.dot.html
