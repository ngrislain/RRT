# Changelog

## [Unreleased]

### Added

- `rrt data` streams or caches English and French article dumps from
  Wikimedia and smaller sentence corpora from OPUS.
- `rrt data --corpus cyclic` generates a local, reproducible corpus with
  a repeating character pattern on each row.
- `rrt online` buffers optimizer blocks so lanes advance independently
  on one stream. The first lane to finish leaves up to 32 matrix rounds
  within the shared deadline. The default is 32 lanes with a 256-byte
  state per lane.
- Online training saves resumable checkpoints periodically and on Ctrl-C,
  controlled by `[online].checkpoint_every`.
- Online training can log validation and test loss on separate byte files,
  alongside prediction coverage and the previous-byte baseline.

### Changed

- Online training is the only training mode. It requires compiled GPU
  execution and selects CUDA, then MPS, automatically.
- Online training uses compiled row tiles and joint score accumulation
  with autograd disabled. Progress and TensorBoard log every ten scored bytes
  by default.
- `rrt online` writes one resumable checkpoint to `--output`. `--resume`
  reads the starting checkpoint without changing it, including legacy
  `.resume.pt` files.
- Fresh models use a sparse near-identity and copy-readout initialization,
  with separate configurable bit-flip probabilities for each tensor.
- Fresh runs default to an Adam learning rate of `0.1`.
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
