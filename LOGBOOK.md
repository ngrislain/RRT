# RRT experiment log

Commands and defaults below describe the tested revisions. The current
training interface is documented in [the training guide](docs/training.md).

## 2026-12-19 — Buffered online lane deadlines

**Question.** Can lanes advance through buffered windows independently,
and which relative deadline makes better use of the batched computation?

**Setup.** Compiled CPU runs on Apple silicon, PyTorch 2.15, one Torch
thread, state widths 2, 4, and 8, and 16 lanes. Train with Adam 0.03 on
repeated `aaaaab`, seeds 0–2, and 32 blocks of 16 targets per run after
four warm-up blocks on a separate trainer. The scheduled cap was four
per byte (64 hard matrix rounds per buffered block), with reboot
probability `1/8`. Test default initialization and a stopping-row
stress condition (`eps_u = 0.06`). Both buffered prototypes used the
same joint-score estimator. A shorter sweep used eight blocks and
selected the best tested setting of each deadline for this comparison.

**Result.** With a 12-round grace period after the first finish, the mean
was **2.28 ms/block**, **21.15** matrix rounds per block, **72.2%** lane
coverage, and **1.237** ensemble wrong bits per target. The alternative
byte-lag prototype's best tested setting averaged **3.51 ms/block**,
**35.31** rounds, **61.4%** lane coverage, and **1.776** wrong bits.
The original byte-at-a-time trainer averaged **6.08 ms/block**, with
**83.3%** lane coverage and **1.127** wrong bits. These are averages over
widths, seeds, and both initialization conditions. A matrix round
launches batched work, so fewer rounds need not mean fewer actual lane
draws: the two buffered modes used 17.23 and 15.74 draws per target,
respectively.

**Conclusion.** Keep matrix-round grace for buffered online training.
It gave better accuracy and coverage at lower runtime than the
alternative in this comparison. The byte-at-a-time baseline had higher
coverage at higher runtime.
The comparison does not measure GPU runtime or long-run convergence.
Re-running the retained code reproduced the rewards, coverage, Hamming
loss, and work counts in all six cases; the separate replay averaged
3.20 ms per block.

**Repeat.** The retained driver and raw metrics are in
`output/buffered-deadline-20261219/`. Run the winner with:

```sh
uv run --locked --no-sync python output/buffered-deadline-20261219/benchmark.py \
  --blocks 32
```

## 2026-12-19 — Exact gradient and dense learning on repeating bytes

**Question.** Does the online REINFORCE estimator approach an exact
reference at widths 2, 4, and 8, and does dense training learn `aaaaab`
or `ab`?

**Exact gradient check.** At commit `c76e831`, pin all logits except
one matrix bit with probability $p=1/4$. In each width the same
one-byte accumulator adds $Xx_t$ modulo 256, with $X$ sampled from
that bit and one matrix update per target. Additional registers are
inactive. Use `aaaaab` repeated five times (29 targets), with a fresh
start and a reboot probability of `1/8` thereafter. Propagating the
256 accumulator probabilities and their logit derivatives gives an
exact reward gradient per target of **−0.185629**. The dynamic program
also matched enumeration over 2,048 histories on the six-target prefix.

Using 24 independent seeds per width and lane count, the production
trainer's gradient RMSE fell at every increase in lanes. From 32 to
2,048 lanes it went from **0.4433 to 0.0751** at width 2,
**0.5126 to 0.0631** at width 4, and **0.6240 to 0.0800** at width 8.
At 2,048 lanes, the means were −0.1911, −0.1891, and −0.1571,
respectively, each within two standard errors of the exact reference.
This checks one shared logit and its delayed credit, with the same
recurrence padded to each width.

**Dense training.** Start from the default template at each width and
train all logits with the existing online estimator, eager CPU, 32
lanes, 16-target blocks, cap 4, reboot probability `1/8`, and Hamming
reward feedback. Use Adam at 0.03 and 0.1, seeds 0–2, and 6,144 targets
from each periodic stream. Evaluate frozen models on 600 targets from
the same period shifted by one byte, with 128 fresh lanes and seed
20261219. Evaluate at 0, 384, 1,536 and 6,144 training targets.

- **`aaaaab`:** All 18 runs stayed at **0.6667** ensemble wrong bits
  per byte, equal to copying and above the **0.3333** for always
  predicting `a`. No `b` target was predicted correctly at the end.
  Every run improved mean lane reward, which is what the trainer
  optimizes. Windowed gradient RMS at rate 0.03 went from **0.119 to
  0.105** at width 2, **0.107 to 0.102** at width 4, and **0.066 to
  0.067** at width 8. At rate 0.1 it rose at all widths from the first
  to the last measurement.
- **`ab`:** The best final run (width 2, rate 0.1, seed 1) scored
  **1.3317** wrong bits per byte, better than copying (**2.0**) but
  above either constant byte (**1.0**). No run correctly predicted a
  `b` target in the final evaluation. All evaluations had full coverage.

Gradient RMS is the root mean square across logits of the gradient
passed to Adam, averaged over the last 24 blocks and then over seeds.
The falling sampling error in the frozen check is consistent with
convergence to its exact gradient. These dense runs show neither
gradients tending to zero nor successful learning of either period
within the tested budget.

**Repeat.** The driver and raw results are in
`output/pattern-gradients-20261219/`. The sequences are generated in the
driver; no external dataset is used.

```sh
cd output/pattern-gradients-20261219
uv run --locked --no-sync python probe.py exact > exact.jsonl
uv run --locked --no-sync python probe.py aaaaab > aaaaab.jsonl
uv run --locked --no-sync python probe.py ab > ab.jsonl
```

## 2026-12-16 — Small-state online next-byte learning

**Question.** Can a small dense RRT learn a next-byte rule, and does the
same trainer move beyond the previous-byte baseline on Wikipedia?

**Setup.** Commit `7e9269b`, eager CPU, one thread per process, 32 lanes,
16-target Adam blocks, and training and evaluation seeds 0 and 1. Sweep
state widths 2, 4, and 8 and Adam rates 0.003, 0.01, 0.03, and 0.1 from
the default initialization. Evaluate frozen models with fresh lanes.

- **Positive control.** Train on 4,096 targets from the recurrence
  $x_{t+1}=3x_t\bmod256$, starting at 1, with a cap of 2 and reboots
  every byte. Evaluate 512 targets each starting at 5 and 2. Neither
  evaluation orbit contains training inputs. At 0.03 and 0.1, every
  width and seed scored **0 errors in 1,024 targets**, versus copy loss
  of 2.78125 and 2.43750 wrong bits per byte on the two orbits. At 0.01,
  widths 2 and 4 improved over copy on both orbits in both seeds; at
  0.003 all predictions still copied the input.
- **Dense Wikipedia.** Train on 8,192 targets from zero-based snapshot
  offsets `[2050:10243)`, with matrix cap 4 and reboot probability `1/8`.
  The 1,024- and 2,048-target validation slices start at offsets 0 and
  65,536. All 24 trained models copied every validation input, at losses
  **2.72168** and **2.75732**. The constant byte picked by training-set
  bitwise majority scored **2.25000** and **2.29297**.

**Gradient check.** Pin a width-2 recurrence except for one Bernoulli
matrix bit $B$, so its readout accumulates $Bx_t$. For the stream
`1, 1, 2`, enumerate the four draw pairs at logit zero. The expected
reward gradient per target is **+0.25000**. Over 256 independent
128-lane blocks, the current estimator gave **+0.22150** (SE 0.02358).
Subtracting the other lanes' mean reward from the full eligibility trace
gave **+0.24873** (SE 0.00161); the sampled gradient standard deviation
fell from **0.37735** to **0.02579**. Both agree with the exact derivative
within sampling error. This variance result is specific to this example.
On dense Wikipedia (widths 2 and 4, same rate grid and two seeds),
the peer baseline still produced no configuration that beat copy on
both validation slices.

**Structured Wikipedia follow-up.** Use width 6 or 10 and reboot every
byte. Pin the transition and STOP logits: inject $256x_t/m$ into the
clock modulo 256 for $m=4$ or $8$. Each update subtracts $256/m$ from the
clock and advances a one-hot state register. STOP selects register
$x_t\bmod m$. Exhaustively checked all 256 inputs for both widths. Only
the eight readout bits per register can learn; each starts at probability
one half. Keep the same 8,192 training targets, use a cap of 7 and 128
evaluation lanes, and try the peer baseline at rates 0.01, 0.03, and
0.1. At 0.03, width 6 averaged **2.21924** and **2.23730**, and width 10
averaged **2.16016** and **2.21436** on the two validation splits. Both
beat copy and the training-set bitwise-majority byte in both seeds.

Confirm width 10 and Adam 0.03 with seeds 2 and 3 on two slices held out
from this sweep, `[1025:2050)` and `[100001:104098)`. The original online
gradient averaged **2.27588** and **2.45776** wrong bits per byte, versus
**2.34863** and **2.50610** for the majority byte and **2.85352** and
**2.90649** for copy. The peer baseline averaged **2.29443** and
**2.45728**. Each estimator beat both baselines separately in each seed
on both slices, with 100% coverage. This shows learned next-byte
information from the low three input bits on these slices. The frozen
routing was hand-designed, so this does not show that dense training
learned how to route or use longer history.

**Conclusion.** The existing gradient can learn the synthetic rule and
the structured Wikipedia readout. The peer baseline reduced gradient
variance in the toy check but did not improve the dense Wikipedia
comparison. The default dense training rule and configuration are
unchanged.

**Repeat.** Use `output/wiki-history-lr-20261211/prefix.txt` from the
December 1 English Wikipedia snapshot (SHA-256 below in the [dense
pilot](#2026-12-12--dense-width-32-learning-rate-pilot)). The local drivers
and raw results are in `output/small-state-20261216/`.

```sh
cd output/small-state-20261216
uv run --locked --no-sync python sweep.py times3 --targets 4096 --seeds 0 1 \
  --cap 2 --restart 1
uv run --locked --no-sync python sweep.py wikipedia --seeds 0 1
uv run --locked --no-sync python check_gradient.py
uv run --locked --no-sync python sweep.py wikipedia --widths 2 4 --seeds 0 1 \
  --estimator peer
uv run --locked --no-sync python sweep.py wikipedia --widths 6 10 \
  --rates 0.01 0.03 0.1 --seeds 0 1 --init residue --estimator peer \
  --cap 7 --restart 1 --eval-lanes 128
for estimator in online peer; do
  uv run --locked --no-sync python sweep.py wikipedia --widths 10 \
    --rates 0.03 --seeds 2 3 --init residue --estimator "$estimator" \
    --cap 7 --restart 1 --eval-lanes 128 --confirm
done
```

## 2026-12-12 — Learning-rate grids until validation changes

**Question.** At what tested rate does the dense width-32 ensemble
first change validation loss, and does test loss move in the same direction?

**Setup.** Use the [dense width-32 pilot](#2026-12-12--dense-width-32-learning-rate-pilot)
unchanged: commit `6d89470`, one CPU thread, the same 16,384 training
targets, and seeds 0 and 1. Finish both seeds at each candidate rate.
Stop at the first exact loss difference from copy on either validation
split, then evaluate that rate on the dashboard's 1,024-target test split.
The ascending grid stopped at `0.15`; the doubling grid starting from
the already-measured `0.10` stopped at `0.20`.

**Result.** Across the two seeds, the dashboard validation and test
losses were **2.98340** and **3.10107** at `0.15`, and **3.42676** and
**3.51270** at `0.20`, in wrong bits per byte. The copy baselines were
**2.72168** and **2.85352**, respectively. Both rates were worse than
copy at both validation splits and on test in each seed. All
evaluations had full coverage.

**Conclusion.** These rates can move the ensemble away from copying,
but the new predictions increase errors. `0.15` is the smallest rate
tested that changed validation loss in this pilot.

**Repeat.**

```sh
set -o pipefail
uv run --locked python -u output/wiki-lr-pilot-20261212/pilot.py \
  --grid 0.15 0.2 0.3 0.5 0.75 1.0 1.5 2.0 |
  tee output/wiki-lr-pilot-20261212/grid.jsonl
uv run --locked python -u output/wiki-lr-pilot-20261212/pilot.py \
  --grid 0.2 0.4 0.8 1.6 |
  tee output/wiki-lr-pilot-20261212/doubling-grid.jsonl
```

## 2026-12-12 — Dense width-32 pilot at Adam 0.1

**Question.** Can a tenfold increase over `0.01` improve the ensemble?

**Setup.** Repeat the [dense width-32 pilot](#2026-12-12--dense-width-32-learning-rate-pilot)
at `0.1` using the same commit, CPU backend, training bytes, 16,384-target
budget, seeds 0 and 1, and two validation splits.

**Result.** The ensemble copied the previous byte on all 5,120
validation targets in each seed, with full coverage. Loss stayed at
**2.72168** wrong bits per byte on the dashboard split and **2.90649**
on the extra split. Mean lane reward on the dashboard split was
**4.9906/8**, down from **5.1314/8** at `0.03`. One Bernoulli bit changed
its most likely value in seed 0, and none did in seed 1.

**Conclusion.** `0.1` did not improve ensemble predictions and earned
less lane reward than `0.03` at this budget.

**Repeat.**

```sh
set -o pipefail
uv run --locked python -u output/wiki-lr-pilot-20261212/pilot.py --rate 0.1 |
  tee output/wiki-lr-pilot-20261212/rate-0.1.jsonl
```

## 2026-12-12 — Dense width-32 learning-rate pilot

**Question.** Does increasing Adam from `0.01` to `0.03` move the dense
model's ensemble past the previous-byte baseline?

**Setup.** Commit `6d89470`, eager CPU, one thread, width 32, 32 lanes,
block size 64, seeds 0 and 1, automatic bit-flip probabilities, and no
reward feedback. Start both rates from the same initialization and
training RNG seed in each pair. Train on 16,384 targets starting after
the first 2,050 bytes of the December 1 English Wikipedia snapshot, using
the matrix-cap and reboot schedules in [`rrt.toml`](rrt.toml). This is a
fresh-start comparison. The existing 5,820,082-target checkpoint was
left intact.

**Evaluation.** Score the dashboard's 1,024-target validation set and
an extra 4,096 targets from snapshot offsets `[100001:104098)` (zero-based
bytes, including the first input). Neither slice overlaps pilot training.
Start fresh lanes for each evaluation with RNG seed `seed ^ 0x4556414C`,
cap 16, and reboot probability `1/64`. The test split was not scored.

**Result.** At initialization and at both rates, both seeds copied the
input on all 5,120 validation targets, with full coverage. Ensemble
loss matched copy at **2.72168** wrong bits per byte on the dashboard
slice and **2.90649** on the extra slice. On the dashboard slice, mean
lane reward rose from **4.9576/8** at `0.01` to **5.1314/8** at `0.03`,
averaged over seeds. No Bernoulli bit changed its most likely value
relative to initialization.

**Conclusion.** A larger rate improved lane reward faster at this
budget, without changing the ensemble forecast. This pilot gives no
validation reason to raise the rate; it does not establish what a
longer run or a higher-rate continuation would do.

**Repeat.** Reuse `output/wiki-history-lr-20261211/prefix.txt` (120,003
bytes, SHA-256
`456133478e78d5c16d6dcad4d5f05ede9b26a80a9c5679dc12932e0d6c15a48e`)
and `output/wikipedia-en/validation.txt`. The driver checks the saved
validation and test files against the first 2,050 snapshot bytes.

```sh
set -o pipefail
uv run --locked python -u output/wiki-lr-pilot-20261212/pilot.py |
  tee output/wiki-lr-pilot-20261212/results.jsonl
```

## 2026-12-11 — Four-lag initialization and Adam sweep

**Setup.** This experiment used the retired four-lag readout (`b49e9af`),
with width 256, 32 lanes, block size 64, and the schedules from the run
below. Use the first 50,001 bytes of its training file for all runs. Train each
combination of initial bit probability (`0.001`, `0.005`, `0.02`, `0.08`) and
Adam rate (`0.001`, `0.003`, `0.01`, `0.03`) with seeds 0 and 1, on CPU.
Score the two disjoint 10,001-byte halves of its held-out file as
validation and test, with fixed rollout seeds 177 and 197. Evaluate a
frozen model at each initialization probability as well.

**Result.** No trained setting beat copying the previous byte. Fifteen
of sixteen settings produced exactly the copy predictions on both
splits, in both seeds: **2.8501** validation and **2.8210** test wrong
bits per byte. Initial probability `0.08` with Adam `0.001` stayed noisier and
averaged **2.93485** on test. The best test lane reward was
**5.1781/8** at initial probability `0.001`, Adam `0.03`, versus **5.1790/8**
for copying. That setting reduced the expected active history bits per
readout from **0.0320** to **0.000906**.

A direct check enumerated all 1,020 deterministic readouts with one
nonzero lag coefficient and selected the best on the training split,
without reboots. Even that readout (lag 3, coefficient 128) had
**3.3357** test wrong bits per byte versus **2.8210** for copying.
This checks one-coefficient corrections, not all four-coefficient
combinations.

**Conclusion.** On this split, the hyperparameters control how quickly
lanes stop perturbing the current byte. The sweep found no improvement
in the ensemble prediction. The original driver and per-seed results
are in `output/wiki-history-sweep-20261211/`.

## 2026-12-11 — Learning rate with a fixed copy path and sparse history

**Question.** Can REINFORCE improve next-byte prediction when only four
history coefficients explore, and does Adam at `0.003` or `0.01` work
better?

**Setup.** Working tree based on `281e4b8`. Read the first 120,003
extracted bytes of the December 1 English Wikimedia snapshot with
`rrt data --corpus wikipedia --language en --snapshot 20261201 --no-cache`.
Use the first 100,001 bytes for both training runs and the next 20,002
for evaluation. The bounded read does not verify the full archive.
Local files and logs are in `output/wiki-history-lr-20261211/`.

Both runs used the retired four-lag readout on MPS, width 256, 32 lanes,
block size 64, seed 0, no reward feedback, and a 0.02 initial probability
per lag bit. Adam rates were `0.003` and `0.01`.

**Evaluation.** Reset the lanes for each model, use the same evaluation RNG
seed `177`, matrix cap `16`, and reboot probability `1/64`. Score the held-out
20,001 targets on CPU without any optimizer updates. The local
`evaluate.py` in the experiment directory also measures a previous-byte
predictor. The frozen initializer scores **4.6746/8** per lane and
**2.8367** ensemble Hamming bits per byte. Copying the previous byte gives
**2.8356** bits per byte.

**Wikipedia results.** Both runs reached 100,000 scored bytes. Adam
`0.003` (`run-z_9l3cvy`) scored **5.1137/8** per lane on the held-out
slice; `0.01` (`run-fq48wx13`) scored **5.1559/8**. Both ensembles had
**2.8356** Hamming bits per byte, exactly matching the previous-byte
baseline on this slice. Expected active history bits per readout fell
from **0.640** at initialization to **0.0530** at `0.003` and **0.0086**
at `0.01`. Lane coverage was 100% for all evaluations. The higher rate
moved toward the copy predictor faster; neither rate demonstrated
better ensemble prediction than copying.

**Sanity check.** On 20,001 targets from the modular recurrence
`x[t+1] = (x[t] + x[t-1]) % 256` seeded with `1, 1`, the one-lag
model (width 3, 32 lanes, block size 64, cap 1, reboot `1/64`, seed 0,
Adam `0.01`) raised mean reward from **4.10** in the first 2,000 targets
to **6.58** in the last 2,000. The low bit of its lag coefficient
rose from probability **0.02** to **0.71**. The synthetic stream is a
check that the estimator can find a lag rule the model can represent.

## 2026-12-08 — Torch-only online memory and throughput

Repeat the width-1,024, eight-lane Metal trial below with `compiled=True`
on `OnlineTrainer`, four warm-up bytes and twelve measured bytes per
trial. The estimator now accumulates the baseline correction into shared
buffers and compiles the tiled draw and reward reduction.

Across three warm trials, median throughput rose from **56.876 to
83.312 bytes/s**, and sampled driver allocation fell from **2.008 to
1.008 GiB**. Each trial still used exactly one matrix draw per lane per
byte. Raw samples are in `output/benchmark-width-2026-12-08.jsonl`.

## 2026-12-08 — Eight-lane Torch and JAX benchmark

Historical comparison from before the experimental JAX backend was
removed. The JAX invocations below describe the earlier setup.

**Question.** How fast is online training at width 1,024, and what wider
states fit on this Mac's GPU?

**Setup.** JAX backend working tree based on `99013c0`, Apple M4 Max
with 64 GiB unified memory, Torch 2.15.0 and JAX 0.12.1. Use eight lanes,
one allowed matrix update per byte, block size four, Adam learning rate
0.01, seed zero, discount one and reboot probability `1/64`. Repeat
`RRT benchmark on a fixed byte stream.\n`. Pin the input clock
coefficient and stop row to select the last coordinate, and pin the
last rows of `A`, `S0`, and `c` to clear that coordinate. This forces
each lane to use exactly one matrix draw and stop at every byte.
Time complete `predict`/`score` calls, including Adam steps but excluding
four warm-up bytes. Use 12 measured bytes at width 1,024 and eight for
the GPU memory sweep. For the repeated width-1,024 measurements,
synchronize compiled work before and after timing. Metal memory figures
are the highest sampled driver allocations after synchronization,
including cached allocations.

Local driver and raw results:
`output/benchmark-online-width.py` and
`output/benchmark-width-2026-12-08.jsonl`.
To rerun the width-1,024 CPU comparison:

```sh
uv run --locked --extra jax python output/benchmark-online-width.py torch cpu 1024
uv run --locked --extra jax python output/benchmark-online-width.py jax cpu 1024
```

**Width 1,024.** Median stream throughput across three isolated runs:

- Compiled Torch on CPU: **10.056 bytes/s**.
- Compiled JAX on the same CPU: **2.220 bytes/s**.
- Compiled Torch on Metal: **56.876 bytes/s**, with **2.01 GiB** of sampled
  driver memory.

**GPU sweep.** With the Torch allocation cap set to 80% of Metal's
recommended working set (41.47 GiB), width 5,376 completed at
0.595 bytes/s and 41.17 GiB of sampled driver memory. Width 5,632
exceeded the cap during score accumulation. At the full recommended cap
of 51.84 GiB, width **6,144** completed at **0.700 bytes/s** and **49.54 GiB**
of sampled driver memory. Width **6,208** ran out of memory during score
accumulation. This brackets the largest successful tested width for the
eight-lane benchmark; it is not a limit measured for an entire corpus.

```sh
uv run --locked --extra jax python output/benchmark-online-width.py \
  torch mps 6144 --steps 8 --memory-fraction 1.0
```

**JAX Metal.** Apple's `jax-metal` 0.1.1 plugin detected the GPU, but
rejected the StableHLO emitted by JAX 0.12.1 on even an integer scalar
test. With JAX 0.4.35 in an isolated environment, the scalar test passed
but a width-four rollout did not return after 90 seconds. The community
`metaljax` 0.12.0 plugin, with JAX 0.12.0.1, subsequently passed a compiled
integer smoke test, a width-32, two-lane RRT run, and the width-1,024
benchmark on `MetalDevice(id=0)`. Median throughput across three warm,
synchronized runs was **16.095 bytes/s**, versus **56.876 bytes/s** for
Torch on the same GPU.

```sh
JAX_PLATFORMS=metal uv run --locked --with 'metaljax==0.12.0' \
  python output/benchmark-online-width.py jax mps 1024
```

## 2026-12-07 — Longer windows on repository text

**Question.** Does the loss improve with 128 prediction targets per
rollout and a larger corpus?

**Setup.** From commit `63c8c62`, take `AGENTS.md`, `README.md`, and
tracked `.md` and `.py` files under `docs/`, `src/`, and `tests/`, in
`git ls-tree -r --name-only` order. Skip files under 512 bytes. Split each
file at `len(blob) * 4 // 5`, then join the training prefixes and held-out
suffixes separately with two newlines. The resulting `train.txt` and
`eval.txt` contain 70,893 and 17,742 bytes respectively, from 10 files.

```sh
uv run --locked rrt train --config rrt.toml --non-interactive \
  --device cpu --backend torch --input output/repo-text-stream-2026-12-07/train.txt \
  --steps 200 --width 8 --batch-size 32 --sequence-length 129 \
  --max-updates 8 --stop 0 --learning-rate 0.01 --timeout-penalty 1 \
  --feedback none --seed 0 --output output/repo-text-stream-2026-12-07/model.pt \
  --log-dir output/tensorboard
```

**Evaluation.** Sample 256 fixed starts in the held-out byte array with
`torch.randint(len(corpus) - 128, (256, 1))`, using a CPU generator seeded
with `20261207`. Add `torch.arange(129)` to each start to get the window
indices. Compare the initial and trained models with the same evaluation
procedure as the demo below, using `max_updates=8` and seeds `1000` through
`1007`. The events are in `output/tensorboard/run-_dgz229b`.

**Result.** Held-out penalized sequence loss fell from **807.08 to
701.77** (13.0%). Timeouts fell from **1,776/2,048 to 1,270/2,048**
(86.72% to 62.01%), and the fraction of targets that got a prediction
rose from **42.58% to 63.09%**. Hamming error on emitted bytes stayed at
**4.00 bits per byte**. The first and last 50 training batches averaged
**800.17** and **701.44** in sequence loss respectively.

**Conclusion.** The longer rollouts reached more prediction targets
before timing out. The loss gain again came primarily from stopping
success; byte prediction accuracy did not improve meaningfully.

## 2026-12-07 — Demo corpus training

**Question.** Does the compiled Torch trainer reduce the penalized next-byte
loss on the built-in `1, 2, 3, 4` repetition?

**Setup.** Run the CLI included in `0.2.0` on CPU with the default model initialization.
The training corpus consists of 16,384 bytes. Use 300 optimizer updates
with 64 windows per batch and eight prediction targets per window:

```sh
env -u RRT_INPUT uv run --locked rrt train --config rrt.toml --non-interactive \
  --device cpu --backend torch --steps 300 --width 8 --batch-size 64 \
  --sequence-length 9 --max-updates 4 --stop 0 --learning-rate 0.01 \
  --timeout-penalty 1 --feedback none --seed 0 \
  --output output/demo-loss-2026-12-07.pt --log-dir output/tensorboard
```

The original run wrote its events to `output/tensorboard/run-mte0v9qv`.
The checkpoint path must be unused for a fresh run.

**Evaluation.** Compare the initial and trained models on 1,024 windows
per seed, balanced across the four starting phases. Use eight fixed
evaluation seeds and weight Hamming error by the number of completed
predictions:

```sh
uv run --locked python - <<'PY'
import statistics

import torch

from rrt.training import RRT

checkpoint = torch.load(
    "output/demo-loss-2026-12-07.pt", map_location="cpu", weights_only=True
)
initial = RRT(checkpoint["width"], stop=checkpoint["stop"])
trained = RRT(checkpoint["width"], stop=checkpoint["stop"])
trained.load_state_dict(checkpoint["model"])
phases = [[1 + (phase + i) % 4 for i in range(9)] for phase in range(4)]
windows = torch.tensor(phases * 256, dtype=torch.uint8)
for label, model in (("initial", initial), ("trained", trained)):
    estimates = [
        model.estimate(
            windows, max_updates=4, generator=torch.Generator().manual_seed(seed)
        )
        for seed in range(1000, 1008)
    ]
    print(label, "sequence loss:", statistics.mean(e.loss for e in estimates))
    print("Hamming bits per emitted byte:",
          sum((e.mean_hamming or 0) * e.predictions for e in estimates)
          / sum(e.predictions for e in estimates))
    print("timeouts:", sum(e.timeouts for e in estimates), "/", len(windows) * len(estimates))
PY
```

**Result.** Penalized sequence loss fell from **34.805 to 33.394** (4.1%).
Timeouts fell from **1,174/8,192 to 569/8,192** (14.33% to 6.95%).
Hamming error on emitted bytes was essentially unchanged: **4.008 to
4.009 bits per byte**. Loss fell in all eight evaluation seeds.

**Conclusion.** The improvement came from reaching `STOP` more often.
This run did not demonstrate improved byte prediction. The evaluation
uses the same short pattern as training.
