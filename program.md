# program.md — Experiment Plan

## Question
Running a 1,000-star gravitational simulation in a Milky Way tidal field costs real GPU time. Given a strict budget of **100 simulations**, how much accuracy do we gain if a neural surrogate inspects its own epistemic uncertainty and chooses which clusters to simulate next, instead of laying down 100 Latin Hypercube points up front?

## Physical System (`sim/cluster_sim.py`)
- **Cluster:** 1,000 stars drawn from a Kroupa (2001) IMF (`0.20–20 M_sun`, total mass ~780 M_sun) in a Plummer sphere, evolved for **80 Myr** with symplectic Kick-Drift-Kick Leapfrog (`dt = 0.04 Myr`, softening `eps = 0.12 pc`) inside a 3-component Milky Way gravitational potential.
- **Input parameters (3D box):**
  - `Q0` in `[0.25, 1.50]`: initial virial ratio (cold collapse to warm expansion)
  - `r0` in `[0.6, 4.5]` pc: initial Plummer scale radius
  - `R_gal` in `[4.0, 14.0]` kpc: Galactocentric orbital radius (strong inner-Galaxy tides vs. quiet outer disk)
- **Targets (16 radial profile outputs across 8 log-spaced shells from 0.8 to 24 pc):**
  - 8 bins of cumulative enclosed mass `log10(M(< r_k) + 1)`
  - 8 bins of 1D velocity dispersion `sigma_v(r_k)` in `km/s`

## Controlled Comparison
1. **Active Learning (Epistemic Acquisition):** Start with 20 LHS clusters, then run 16 sequential rounds of 5 GPU simulations (total 100). Each round scores 2,500 Sobol candidates using ensemble epistemic variance (explicitly ignoring aleatoric noise) and simulates the 5 highest-uncertainty clusters with diversity spacing.
2. **Random LHS Baseline:** Train the exact same 5-member heteroscedastic MLP ensemble on fresh LHS designs of size 20, 35, 50, 65, 80, and 100.
3. **Architecture Comparison (at N = 100):** Compare the heteroscedastic parametric ensemble against a lightweight E(3)-invariant **Particle GNN** (`ParticleClusterGNN`) that reads a 64-particle initial snapshot directly.
4. **Hardware Benchmark:** Time a single cluster forward pass across `N = 30, 120, 500, 1500, 3000, 5000` stars on CPU JAX, RTX 4070 CUDA, and the trained neural surrogate.

## Locked Gates (`eval.py`)
- All 4 physics validation gates pass before training.
- Both arms evaluated on the same 48-cluster blind test set (`test_rmse`, `test_nll`, `cov68`).
- `scripts/check_prose.py` passes with zero AI-writing flags.
