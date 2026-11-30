"""Numerical physics, ML invariance, and anti-AI-slop prose tests for Project 2."""

from __future__ import annotations
from pathlib import Path
import numpy as np
import torch

from sim import PC_MYR_TO_KMS
from sim.cluster_sim import (
    make_cluster_ic,
    mw_acceleration,
    mw_potential,
    total_energy,
    simulate_batch,
)
from models import HeteroscedasticEnsemble, ParticleClusterGNN
from scripts.check_prose import check_repo_prose


def test_mw_potential_gradient_and_solar_speed():
    pos = torch.tensor([8122.0, 150.0, -40.0], dtype=torch.float64)
    a_ana = mw_acceleration(pos).numpy()
    h = 1e-3
    a_fd = np.zeros(3)
    for k in range(3):
        dp = torch.zeros(3, dtype=torch.float64)
        dp[k] = h
        a_fd[k] = -float(mw_potential(pos + dp) - mw_potential(pos - dp)) / (2.0 * h)
    np.testing.assert_allclose(a_ana, a_fd, rtol=1e-6)

    v_sun = float(torch.sqrt(torch.linalg.norm(mw_acceleration(torch.tensor([8122.0, 0.0, 0.0], dtype=torch.float64))) * 8122.0)) * PC_MYR_TO_KMS
    assert 215.0 < v_sun < 245.0


def test_plummer_virial_and_short_gpu_batch():
    m, p, v = make_cluster_ic(0.75, 1.8, seed=3, n_stars=200, eps=0.12)
    pt = torch.tensor(p[None], dtype=torch.float64)
    vt = torch.tensor(v[None], dtype=torch.float64)
    mt = torch.tensor(m[None], dtype=torch.float64)
    T = float(0.5 * torch.sum(mt * torch.sum(vt * vt, dim=-1)))
    W = float(total_energy(pt, vt, mt, eps=0.12)[0]) - T
    assert abs((2.0 * T) / abs(W) - 0.75) < 1e-3

    out = simulate_batch(np.array([[0.8, 2.0, 8.0]]), [11], n_stars=200, t_end_myr=8.0, dt=0.08)
    assert out.profiles.shape == (1, 16)
    assert np.all(np.isfinite(out.profiles))
    # Enclosed mass must be monotonically non-decreasing with radius
    assert np.all(np.diff(out.profiles[0, :8]) >= -1e-5)


def test_particle_gnn_is_rotation_invariant():
    torch.manual_seed(0)
    gnn = ParticleClusterGNN(in_dim=5, hidden=24, out_dim=16, k=6).eval()
    feats = torch.randn(2, 32, 5)
    pos = torch.randn(2, 32, 3)

    # Random 3D SO(3) rotation matrix via QR decomposition
    q, _ = torch.linalg.qr(torch.randn(3, 3))
    if torch.det(q) < 0:
        q[:, 0] *= -1
    pos_rot = pos @ q.T

    with torch.no_grad():
        y1 = gnn(feats, pos)
        y2 = gnn(feats, pos_rot)
    torch.testing.assert_close(y1, y2, atol=1e-4, rtol=1e-4)


def test_heteroscedastic_ensemble_uncertainty_and_export():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, size=(24, 3)).astype(np.float32)
    Y = np.tile(np.sin(3.0 * X[:, :1]), (1, 16)) + 0.05 * rng.normal(size=(24, 16)).astype(np.float32)
    ens = HeteroscedasticEnsemble(n_models=3, hidden=16, seed=0).fit(X, Y, epochs=120)
    mu, epi, ale = ens.predict(X[:4])
    assert mu.shape == (4, 16) and np.all(epi >= 0) and np.all(ale > 0)
    exported = ens.export_browser_json()
    assert len(exported["members"]) == 3


def test_human_prose_lint_passes():
    root = Path(__file__).resolve().parents[1]
    issues = check_repo_prose(root)
    assert issues == [], f"AI writing tells detected: {issues}"
