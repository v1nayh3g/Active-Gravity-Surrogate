# AGENTS.md — Active Gravity Surrogate

## Goal
Test whether an uncertainty-aware surrogate model can pick its own GPU star-cluster simulations and beat random Latin Hypercube sampling on a fixed compute budget, then compare that parametric ensemble against a lightweight particle Graph Neural Network.

## Hard Rules
1. **Units everywhere:** parsecs (`pc`), solar masses (`M_sun`), megayears (`Myr`), velocities in `pc/Myr` (converted to `km/s` for outputs). `G = 0.00449850215 pc^3 / (M_sun * Myr^2)`.
2. **Physics before ML:** Every run starts from `sim/validate.py`. Energy conservation (`|dE/E0| < 2e-3`), COM stability (`< 1e-10 pc`), and timestep convergence must pass before collecting training data.
3. **Locked test set (`eval.py`):** The 48-cluster blind test set is generated once and never touched during acquisition or training. Every active-learning round and baseline run is logged to `results.tsv`.
4. **Honest hardware reporting:** On Windows, JAX runs on CPU while PyTorch uses the RTX 4070 CUDA GPU. Report both honestly in the speed benchmark.
5. **Human writing:** Follow `.claude/skills/human-prose/SKILL.md` and pass `python scripts/check_prose.py`.
