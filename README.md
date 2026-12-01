# Active Gravity Surrogate

[![CI](https://github.com/v1nayh3g/Active-Gravity-Surrogate/actions/workflows/ci.yml/badge.svg)](https://github.com/v1nayh3g/Active-Gravity-Surrogate/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-38bdf8.svg)](LICENSE)
[![Live Browser Explorer](https://img.shields.io/badge/Live%20Explorer-GitHub%20Pages-fbbf24)](https://v1nayh3g.github.io/Active-Gravity-Surrogate/)
[![HF Space](https://img.shields.io/badge/🤗%20Space-Live%20Surrogate-blue)](https://huggingface.co/spaces/v1nayh3g/active-gravity-surrogate)
[![HF Dataset](https://img.shields.io/badge/🤗%20Dataset-milkyway--cluster--active--learning-green)](https://huggingface.co/datasets/v1nayh3g/milkyway-cluster-active-learning)
[![HF Model](https://img.shields.io/badge/🤗%20Model-5--MLP%20Ensemble-purple)](https://huggingface.co/v1nayh3g/active-gravity-surrogate)

Can a neural surrogate look at its own uncertainty and choose which 1,000-star GPU simulations to run next?

Running direct N-body star-cluster simulations inside a Milky Way tidal field gets expensive fast. If you only have compute for 100 runs, laying down a fixed Latin Hypercube grid wastes simulations on easy, smooth regions while undersampling steep transitions like cold collapse or strong inner-Galaxy tidal stripping.

This project compares **epistemic active learning** against **random Latin Hypercube sampling** and an **E(3)-invariant Particle GNN** on a locked 48-cluster blind test set.

- **Try all 5 trained networks live in your browser (0.13 ms):** [GitHub Pages Explorer](https://v1nayh3g.github.io/Active-Gravity-Surrogate/) or [Hugging Face Space](https://huggingface.co/spaces/v1nayh3g/active-gravity-surrogate)
- **Download the 248-cluster dataset:** [`v1nayh3g/milkyway-cluster-active-learning`](https://huggingface.co/datasets/v1nayh3g/milkyway-cluster-active-learning)
- **Download the trained ensemble weights:** [`v1nayh3g/active-gravity-surrogate`](https://huggingface.co/v1nayh3g/active-gravity-surrogate)

<p align="center">
  <img src="outputs/figures/curiosity_map.gif" width="92%" alt="Active learning curiosity map animation"/>
</p>

## What Actually Happened

All runs simulated 1,000 Kroupa-IMF stars for 80 Myr (`dt = 0.04 Myr`) in a 3-component Milky Way gravitational potential across three birth parameters: initial virial ratio `Q0` (`[0.25, 1.50]`), scale radius `r0` (`[0.6, 4.5] pc`), and Galactic orbital radius `R_gal` (`[4, 14] kpc`). The target is a 16-point radial profile (8 enclosed mass shells + 8 velocity dispersion shells from `0.8` to `24 pc`).

### 1. Active Learning vs. Baselines (48 Blind Test Clusters)

| Method | GPU Runs | Standardized RMSE (↓) | Mean Profile R² (↑) | Gaussian NLL (↓) |
| :--- | :---: | :---: | :---: | :---: |
| Linear OLS baseline | 100 | 0.535 | 0.714 | — |
| E(3)-Invariant Particle GNN (64 stars) | 100 | 0.573 | 0.672 | — |
| Random LHS + 5-MLP Ensemble | 100 | 0.395 | 0.844 | -0.941 |
| **Active Learning (5-MLP Ensemble)** | **25** | **0.381** | **0.855** | -1.283 |
| **Active Learning (5-MLP Ensemble)** | **50** | **0.311** | **0.903** | **-2.162** |
| **Active Learning (5-MLP Ensemble)** | **100** | **0.320** | **0.898** | -1.704 |

Three findings stood out:

1. **4× simulation savings:** Active learning starting from 20 LHS clusters beat the full 100-cluster random LHS design after just 1 round (25 total clusters) and reached `R² = 0.90` at 50 clusters.
2. **Real noise floor after N = 50:** Error flattened around `RMSE ≈ 0.31` between 50 and 100 clusters. Random initial star positions create an irreducible scatter floor for 1,000-star clusters, so extra runs mostly confirm what the model already knows.
3. **Why the Particle GNN lost at N = 100:** Our rotation-invariant k-NN message-passing GNN (`ParticleClusterGNN`, verified invariant under random 3D rotations in `tests/`) scored `R² = 0.67` versus `0.90` for the 3-input ensemble. With only 100 training clusters, inferring virial balance and tidal stripping from 64 noisy subsampled stars requires more training data than reading `(Q0, r0, R_gal)` directly. A GNN pays off when clusters start with clumpy, asymmetric substructures that three global numbers cannot describe.

<p align="center">
  <img src="outputs/figures/sample_efficiency_and_speed.png" width="95%" alt="Sample efficiency and CPU JAX vs RTX 4070 speed scaling"/>
</p>

### 2. Physics Gates & Hardware Speed Scaling (RTX 4070 Laptop GPU)

Before collecting training data, the mixed-precision CUDA Leapfrog solver passed four numerical checks:
- Isolated Kroupa-IMF energy drift: `|ΔE / E0| = 1.44 × 10⁻⁴` (target `< 2 × 10⁻³`)
- Center-of-mass drift: `2.87 × 10⁻¹⁵ pc`
- Timestep convergence (`dt = 0.08 → 0.02 Myr`): `17×` tighter energy conservation
- Milky Way circular orbit error: `4.78 × 10⁻¹⁴` (`v_circ = 229.1 km/s` at 8.122 kpc)

Timing a full 2,000-step (80 Myr) cluster on this Windows laptop revealed a clear crossover:
- **Small clusters (`N ≤ 500`):** JIT-compiled JAX on CPU (`15.9 ms` at `N = 30`, `1.54 s` at `N = 500`) beat Python-loop PyTorch CUDA (`2.87 s`) because CUDA kernel-launch overhead dominates when `N` is small.
- **Larger clusters (`N ≥ 1,500`):** The RTX 4070 mixed-precision `bmm` kernel took over (`4.31 s` vs `12.75 s` on CPU JAX at `N = 1,500`) and ran `N = 5,000` stars in `21.2 s`.
- **Trained 5-MLP Surrogate:** `0.13 ms` per query on CPU (`33,500×` faster than the RTX 4070 at `N = 1,500`, and `165,000×` faster at `N = 5,000`).

### 3. Honest Calibration Note
On the blind test set, the raw 5-member ensemble achieved `47–53%` empirical coverage inside its predicted `±1σ` band. Small ensembles trained on 50–100 points tend to slightly underestimate tail uncertainty, so downstream Bayesian inference should still run a held-out temperature/variance recalibration step.

<p align="center">
  <img src="outputs/figures/profiles_and_uncertainty.png" width="95%" alt="Blind test radial profiles comparing GPU truth, ensemble uncertainty ribbons, and Particle GNN"/>
</p>

## Live In-Browser Neural Explorer
Open [`docs/index.html`](docs/index.html) directly in any browser (works offline via double-click, no server needed) to drag sliders for `Q0`, `r0`, and `R_gal`. All 5 trained neural networks execute directly in JavaScript in under 1 millisecond.

## Repo Layout & Quickstart
```text
active-gravity-surrogate/
├── .claude/skills/human-prose/SKILL.md  # Writing guardrails distilled from humanizer/antislop
├── scripts/check_prose.py               # Automated anti-AI-slop linter (run inside pytest)
├── sim/cluster_sim.py                   # Batched RTX 4070 CUDA N-body + Milky Way tides
├── sim/validate.py                      # 4 physics gates + CPU JAX vs GPU benchmark
├── models.py                            # Heteroscedastic 5-MLP ensemble + E(3)-invariant GNN
├── eval.py                              # Locked blind test evaluation harness
├── active_loop.py                       # Active Learning vs Random LHS experiment driver
├── viz.py                               # Curiosity Map GIF + dark-sky figures
├── docs/index.html                      # Live 60-fps in-browser neural surrogate explorer
└── tests/test_project.py                # Physics, SO(3) invariance & prose-lint tests
```

```bash
git clone https://github.com/v1nayh3g/Active-Gravity-Surrogate.git
cd active-gravity-surrogate
pip install -e ".[dev]"
python run.py test        # Physics tests, GNN rotation invariance & prose linter
python run.py all         # Full validation, speed benchmark, AL vs LHS run & visuals
```

## Citation
Use GitHub's **"Cite this repository"** button (backed by [`CITATION.cff`](CITATION.cff)) or:

```bibtex
@software{hegde2026_active_gravity_surrogate,
  author  = {Hegde, Vinayaka},
  title   = {Active Gravity Surrogate: Epistemic Active Learning and Particle GNN Benchmarks for GPU Star-Cluster Simulations},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/v1nayh3g/Active-Gravity-Surrogate}
}
```
