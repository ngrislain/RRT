# Changelog

## [Unreleased]

### Added

- `rrt data` streams or caches English and French article dumps from
  Wikimedia and smaller sentence corpora from OPUS.
- `rrt train --input -` consumes sequential batches from stdin; file
  inputs are memory-mapped. `--until-eof` trains on the entire stdin stream.
- Training progress and TensorBoard report the reward per emitted byte and
  the mean sequence return.
- `rrt online` maintains independent lanes on one byte stream, with
  REINFORCE eligibility traces and scheduled matrix caps and reboot rates.
  The default is 32 lanes with a 256-byte state per lane.
- Online training saves resumable checkpoints periodically and on Ctrl-C,
  controlled by `[online].checkpoint_every`.
- Online training can log validation and test loss on separate byte files,
  alongside prediction coverage and the previous-byte baseline.

### Changed

- Online training uses compiled Torch row tiles and reward reduction with
  autograd disabled. Progress and TensorBoard log every ten scored bytes
  by default.
- `rrt online` writes one resumable checkpoint to `--output`. `--resume`
  reads the starting checkpoint without changing it, including legacy
  `.resume.pt` files.
- Fresh models use a sparse near-identity and copy-readout initialization,
  with separate configurable bit-flip probabilities for each tensor.
- Fresh online and fixed-window runs default to an Adam learning rate of `0.1`.
- Passing training flags without a subcommand selects `rrt online`.

## [0.2.0] — 2026-12-07

### Added

- Rich training progress, an interactive corpus picker, and `rrt.toml`
  configuration. The CLI reports effective defaults and their sources.
- TensorBoard event logs for each training run and a local `rrt monitor`
  command.
- Reproducible demo and longer-window training comparisons in
  [LOGBOOK.md](LOGBOOK.md).

### Changed

- The CLI compiles the PyTorch inner rollout update by default. Use
  `--device mps` for an Apple GPU, `--device cuda` for CUDA, or
  `--backend eager` to skip compilation.
- The custom Triton kernel remains experimental in the Python API.
  Replace `rrt train --backend triton` with `rrt train --device cuda`.

[Unreleased]: https://github.com/ngrislain/RRT/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/ngrislain/RRT/compare/bbb21fd...v0.2.0
