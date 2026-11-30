# Contributing

Contributions that keep the physics honest and the code simple are welcome.

## Guidelines
1. Read `.claude/skills/careful-coding/SKILL.md` and `.claude/skills/human-prose/SKILL.md` before submitting large edits.
2. Any change in `sim/` must pass `python run.py validate` and `python run.py test`.
3. Do not modify `eval.py` when comparing new acquisition functions or model architectures. Log new runs in `results.tsv`.

## Good Next Steps
- Test Bayesian Optimization / Expected Information Gain acquisition against pure epistemic variance in `active_loop.py`.
- Generate clumpy, fractal initial clusters (non-Plummer) and re-run the Particle GNN vs. parametric MLP comparison where graph structure carries extra information.
- Add temperature scaling on a calibration split to bring the raw `±1σ` coverage from ~48% up to ~68%.
