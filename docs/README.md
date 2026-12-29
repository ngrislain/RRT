# RRT documentation

![The online loop reads input bytes, advances the sampled byte-state model, scores buffered predictions, and updates the logits for the next block.](figures/documentation-map.svg)

- [RRT report](report.md): the illustrated byte-state model, complete
  block REINFORCE derivation and convergence analysis, and experiments.
- [Research notes index](research/README.md): individual notes on long-horizon
  credit, variance reduction, and proposed training and model extensions.
- [Architecture](architecture.md): the byte-state recurrence, Bernoulli parameters,
  stopping semantics, expressivity proofs, and worked examples.
- [Online training](training.md): independent lane cursors, the shared
  deadline, Hamming rewards, and joint REINFORCE credit.
- [PPO vs. REINFORCE](ppo-vs-reinforce.md): joint likelihoods for
  independent Bernoulli actions and how PPO could reuse RRT rollouts.
- [State growth](state-growth.md): choosing a starting width and migrating
  a checkpoint to a larger state while preserving its initial behavior.

From the repository root, run `make` to build the report and every
research note as PDFs and export every page as HTML. Use `make pdf`
or `make html` to build just one format. Only pages with YAML front
matter are compiled to PDF. The outputs mirror the `docs/` tree under
`output/`; for example, `make output/research/reboot-cycle-credit.pdf`
builds just the reboot-cycle note.

The builds use Pandoc; PDF rendering also needs a LaTeX engine.
Give each page an SVG chart or diagram that explains part of its subject.
Keep shared figures in `docs/figures/`. A folder of notes can use its own
`figures/` subfolder, such as `docs/research/figures/`. From a note in
`docs/research/`, use `figures/name.svg` for a local figure or
`../figures/name.svg` for a shared one.
The illustrated report uses `rsvg-convert`; the SVGs use Arial with
sans-serif fallbacks to keep labels positioned correctly in PDF exports.
