# RRT experiment log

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
