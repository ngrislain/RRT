# RRT documentation

- [RRT report](report.md): the illustrated byte-state model, complete
  block REINFORCE derivation and convergence analysis, and experiments.
- [Research notes](research-notes.md): reboot-cycle credit, discounted
  rollouts, variance reduction, and proposed training and model extensions.
- [Architecture](architecture.md): the byte-state recurrence, Bernoulli parameters,
  stopping semantics, expressivity proofs, and worked examples.
- [Online training](training.md): independent lane cursors, the shared
  deadline, Hamming rewards, and joint REINFORCE credit.
- [PPO vs. REINFORCE](ppo-vs-reinforce.md): joint likelihoods for
  independent Bernoulli actions and how PPO could reuse RRT rollouts.
- [State growth](state-growth.md): choosing a starting width and migrating
  a checkpoint to a larger state while preserving its initial behavior.

Run `make pdf` for the PDF editions of both documents, `make html`
for the HTML editions, or `make docs` for all four files under
`output/`. To build just the notes PDF, run `make output/research-notes.pdf`.
The builds use Pandoc; PDF rendering also requires a LaTeX engine,
and the illustrated report uses `rsvg-convert`.
SVG figures use Arial with static sans-serif fallbacks because the
macOS system font displaced labels in the exported PDF.
