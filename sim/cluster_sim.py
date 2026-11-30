"""Batched GPU N-body star-cluster simulator in a 3-component Milky Way tidal field.

Evolves N=1,000 Kroupa-IMF star clusters with:
  - Symplectic Kick-Drift-Kick Leapfrog (float64 accumulation + centered float32 bmm forces)
  - 3-component Milky Way gravitational potential at Galactocentric orbital radius R_gal
  - Main-sequence stellar mass loss over 80 Myr
  - 16-bin radial profile extraction (enclosed mass + 1D velocity dispersion)
  - 64-particle coarse-grained initial graph snapshot for Particle GNN comparison
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch

from . import (
    G_ASTRO,
    PC_MYR_TO_KMS,
    N_STARS,
    T_END_MYR,
    DT_MYR,
    EPS_PC,
    R_BINS_PC,
)

# 3-component Milky Way potential parameters (v_circ(8.122 kpc) ≈ 229 km/s)
MW = dict(
    M_bulge=5.0e9,
    a_bulge=600.0,
    M_disk=6.8e10,
    a_disk=3000.0,
    b_disk=280.0,
    M_halo=5.5e11,
    r_halo=16000.0,
)


def get_device(prefer_cuda: bool = True) -> torch.device:
    return torch.device("cuda") if (prefer_cuda and torch.cuda.is_available()) else torch.device("cpu")


def mw_potential(pos: torch.Tensor) -> torch.Tensor:
    """Milky Way potential Phi(x, y, z) in (pc/Myr)^2."""
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
    R2 = x * x + y * y
    r = torch.sqrt(R2 + z * z + 1e-12)
    phi_b = -G_ASTRO * MW["M_bulge"] / (r + MW["a_bulge"])
    zb = torch.sqrt(z * z + MW["b_disk"] ** 2)
    phi_d = -G_ASTRO * MW["M_disk"] / torch.sqrt(R2 + (MW["a_disk"] + zb) ** 2)
    phi_h = -G_ASTRO * MW["M_halo"] * torch.log1p(r / MW["r_halo"]) / r
    return phi_b + phi_d + phi_h


def mw_acceleration(pos: torch.Tensor) -> torch.Tensor:
    """Analytic Milky Way gravitational acceleration -grad(Phi) in pc/Myr^2."""
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
    R2 = x * x + y * y
    r2 = R2 + z * z + 1e-12
    r = torch.sqrt(r2)
    f_b = -G_ASTRO * MW["M_bulge"] / (r * (r + MW["a_bulge"]) ** 2)
    zb = torch.sqrt(z * z + MW["b_disk"] ** 2)
    az = MW["a_disk"] + zb
    f_d_xy = -G_ASTRO * MW["M_disk"] / ((R2 + az * az) ** 1.5)
    f_d_z = f_d_xy * (az / zb)
    u = r / MW["r_halo"]
    f_h = -G_ASTRO * MW["M_halo"] * (torch.log1p(u) - u / (1.0 + u)) / (r2 * r)
    return torch.stack([(f_b + f_d_xy + f_h) * x, (f_b + f_d_xy + f_h) * y, (f_b + f_d_z + f_h) * z], dim=-1)


def circular_velocity_pc_myr(R_gal_kpc: float) -> float:
    """Circular orbital speed in the Milky Way midplane at radius R_gal_kpc (pc/Myr)."""
    R_pc = float(R_gal_kpc) * 1000.0
    p = torch.tensor([R_pc, 0.0, 0.0], dtype=torch.float64)
    a_r = float(torch.linalg.norm(mw_acceleration(p)))
    return float(np.sqrt(a_r * R_pc))


def sample_kroupa_n(n: int, rng: np.random.Generator, m_min: float = 0.20, m_max: float = 20.0) -> np.ndarray:
    """Draw exactly n stellar masses from a two-part Kroupa (2001) IMF."""
    m_b, a1, a2 = 0.5, 1.3, 2.3
    c1 = m_b ** (a1 - a2)
    I1 = c1 * (m_b ** (1.0 - a1) - m_min ** (1.0 - a1)) / (1.0 - a1)
    I2 = (m_max ** (1.0 - a2) - m_b ** (1.0 - a2)) / (1.0 - a2)
    p1 = I1 / (I1 + I2)
    u = rng.random(n)
    us = rng.random(n)
    m1 = (m_min ** (1.0 - a1) + us * (m_b ** (1.0 - a1) - m_min ** (1.0 - a1))) ** (1.0 / (1.0 - a1))
    m2 = (m_b ** (1.0 - a2) + us * (m_max ** (1.0 - a2) - m_b ** (1.0 - a2))) ** (1.0 / (1.0 - a2))
    return np.where(u < p1, m1, m2).astype(np.float64)


def evolved_masses(m_init: torch.Tensor, t_myr: float) -> torch.Tensor:
    """Main-sequence stellar mass loss over 80 Myr (Hurley 2000 / Kalirai 2008 approximation)."""
    m = torch.clamp(m_init, min=0.08)
    tau = torch.minimum(1.0e4 * (m ** -2.85), 2.6e3 * (m ** -2.05) + 3.5)
    wd = 0.109 * m + 0.394
    ns = torch.full_like(m, 1.4)
    bh = 0.35 * m
    m_rem = torch.minimum(torch.where(m < 8.0, wd, torch.where(m < 20.0, ns, bh)), m)
    frac = torch.sigmoid((t_myr - tau) / 1.5)
    return m * (1.0 - frac) + m_rem * frac


def self_accelerations(pos: torch.Tensor, masses: torch.Tensor, eps: float) -> torch.Tensor:
    """Centered float32 bmm pairwise gravity with float64 accumulation and exact Newton's 3rd law."""
    m_sum = torch.clamp(masses.sum(dim=1, keepdim=True), min=1e-12)
    center = torch.sum(masses[:, :, None] * pos, dim=1, keepdim=True) / m_sum[:, :, None]
    p_c = (pos - center).to(torch.float32)

    r2 = torch.sum(p_c * p_c, dim=-1)
    dist2 = torch.clamp(r2[:, :, None] + r2[:, None, :] - 2.0 * torch.bmm(p_c, p_c.transpose(1, 2)), min=0.0)
    dist2 = dist2 + float(eps * eps)

    inv_d = torch.rsqrt(dist2)
    inv_d3 = inv_d * inv_d * inv_d
    inv_d3.diagonal(dim1=1, dim2=2).zero_()

    w = (float(G_ASTRO) * masses.to(torch.float32))[:, None, :] * inv_d3
    acc = (torch.bmm(w, p_c) - torch.sum(w, dim=-1, keepdim=True) * p_c).to(torch.float64)
    net_a = torch.sum(masses[:, :, None] * acc, dim=1, keepdim=True) / m_sum[:, :, None]
    return acc - net_a


def self_potential_energy(pos: torch.Tensor, masses: torch.Tensor, eps: float) -> torch.Tensor:
    """Total gravitational self-potential energy W for each cluster in batch (B,)."""
    dx = pos[:, None, :, :] - pos[:, :, None, :]
    dist = torch.sqrt(torch.sum(dx * dx, dim=-1) + eps * eps)
    inv_d = 1.0 / dist
    inv_d.diagonal(dim1=1, dim2=2).zero_()
    mm = masses[:, :, None] * masses[:, None, :]
    return -0.5 * G_ASTRO * torch.sum(mm * inv_d, dim=(1, 2))


def total_energy(pos: torch.Tensor, vel: torch.Tensor, masses: torch.Tensor, eps: float) -> torch.Tensor:
    T = 0.5 * torch.sum(masses * torch.sum(vel * vel, dim=-1), dim=-1)
    return T + self_potential_energy(pos, masses, eps)


def make_cluster_ic(
    Q0: float,
    r0: float,
    seed: int,
    *,
    n_stars: int = N_STARS,
    eps: float = EPS_PC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a Kroupa-IMF Plummer cluster scaled to exact virial ratio Q0."""
    rng = np.random.default_rng(seed)
    masses = sample_kroupa_n(n_stars, rng)

    u = rng.uniform(1e-6, 0.996, size=n_stars)
    r = r0 * (u ** (-2.0 / 3.0) - 1.0) ** (-0.5)
    cos_t = rng.uniform(-1.0, 1.0, size=n_stars)
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t ** 2))
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n_stars)
    pos = np.stack([r * sin_t * np.cos(phi), r * sin_t * np.sin(phi), r * cos_t], axis=1)
    pos -= np.average(pos, axis=0, weights=masses)

    r_c = np.linalg.norm(pos, axis=1)
    M_tot = float(masses.sum())
    sigma_1d = np.sqrt((G_ASTRO * M_tot / (6.0 * r0)) * (1.0 + (r_c / r0) ** 2) ** (-0.5))
    vel = rng.normal(0.0, 1.0, size=(n_stars, 3)) * sigma_1d[:, None]
    vel -= np.average(vel, axis=0, weights=masses)

    # Exact virial scaling Q = 2T / |W| -> Q0
    p_t = torch.tensor(pos[None], dtype=torch.float64)
    v_t = torch.tensor(vel[None], dtype=torch.float64)
    m_t = torch.tensor(masses[None], dtype=torch.float64)
    T = float(0.5 * torch.sum(m_t * torch.sum(v_t * v_t, dim=-1)))
    W = float(self_potential_energy(p_t, m_t, eps)[0])
    vel *= np.sqrt(Q0 / max((2.0 * T) / max(abs(W), 1e-12), 1e-12))
    return masses, pos, vel


def extract_gnn_snapshot(
    masses: np.ndarray,
    pos: np.ndarray,
    vel_pc_myr: np.ndarray,
    R_gal_kpc: float,
    n_nodes: int = 64,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Subsample a 64-particle coarse-grained initial snapshot for the Particle GNN.

    Returns:
      node_feats : (n_nodes, 5) -> [log10(m), r_pc, v_rad_kms, v_tan_kms, R_gal_kpc]
      node_pos   : (n_nodes, 3) -> 3D positions (pc) for invariant pairwise edge distances
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(masses), size=n_nodes, replace=False)
    p = pos[idx]
    v = vel_pc_myr[idx] * PC_MYR_TO_KMS
    m = masses[idx]

    r = np.linalg.norm(p, axis=1)
    r_hat = p / np.maximum(r[:, None], 1e-6)
    v_rad = np.sum(v * r_hat, axis=1)
    v_tan = np.linalg.norm(v - v_rad[:, None] * r_hat, axis=1)
    rgal = np.full(n_nodes, float(R_gal_kpc), dtype=np.float64)

    feats = np.column_stack([np.log10(np.maximum(m, 0.05)), r, v_rad, v_tan, rgal]).astype(np.float32)
    return feats, p.astype(np.float32)


def extract_radial_profiles(
    pos_pc: np.ndarray,
    vel_kms: np.ndarray,
    masses_msun: np.ndarray,
    guiding_center_pc: np.ndarray,
) -> np.ndarray:
    """Compute the 16-target evolved radial profile: 8 log10(M(<r)+1) + 8 sigma_v(r) [km/s]."""
    # Iterative shrinking-sphere center anchored near the guiding orbit
    center = guiding_center_pc.astype(np.float64).copy()
    for rad in (40.0, 20.0, 10.0, 5.0):
        d = np.linalg.norm(pos_pc - center, axis=1)
        mask = d < rad
        if np.sum(mask) >= 15:
            center = np.average(pos_pc[mask], axis=0, weights=masses_msun[mask])

    rel_p = pos_pc - center[None, :]
    r = np.linalg.norm(rel_p, axis=1)

    # Bulk velocity of the inner core
    inner = r < 8.0
    if np.sum(inner) < 12:
        order = np.argsort(r)[:min(30, len(r))]
        v_bulk = np.median(vel_kms[order], axis=0)
    else:
        v_bulk = np.median(vel_kms[inner], axis=0)

    dv2 = np.sum((vel_kms - v_bulk[None, :]) ** 2, axis=1)

    log_m_enc = np.zeros(len(R_BINS_PC), dtype=np.float64)
    sig_v = np.zeros(len(R_BINS_PC), dtype=np.float64)

    for k, rk in enumerate(R_BINS_PC):
        in_r = r < rk
        m_sum = float(np.sum(masses_msun[in_r]))
        log_m_enc[k] = np.log10(m_sum + 1.0)
        if np.sum(in_r) >= 8:
            # Robust 3-sigma speed clip so a single ejected escaper doesn't spike sigma_v
            sp = np.sqrt(dv2[in_r])
            med = float(np.median(sp))
            mad = float(np.median(np.abs(sp - med))) * 1.4826 + 1e-6
            keep = sp < med + 3.5 * mad
            if np.sum(keep) < 5:
                keep = np.ones_like(sp, dtype=bool)
            sig_v[k] = float(np.sqrt(np.mean(sp[keep] ** 2) / 3.0))
        else:
            sig_v[k] = sig_v[k - 1] if k > 0 else 0.25

    return np.concatenate([log_m_enc, sig_v]).astype(np.float32)


@dataclass
class SimBatchOutput:
    profiles: np.ndarray     # (B, 16) float32 evolved radial profiles
    gnn_feats: np.ndarray    # (B, 64, 5) float32 coarse initial snapshots
    gnn_pos: np.ndarray      # (B, 64, 3) float32 initial 3D coordinates


def simulate_batch(
    thetas: np.ndarray,
    seeds: list[int],
    *,
    n_stars: int = N_STARS,
    t_end_myr: float = T_END_MYR,
    dt: float = DT_MYR,
    eps: float = EPS_PC,
    device: torch.device | None = None,
) -> SimBatchOutput:
    """Run B independent star clusters in parallel on RTX 4070 CUDA (or CPU)."""
    if device is None:
        device = get_device()

    thetas = np.asarray(thetas, dtype=np.float64)
    B = len(thetas)
    pos_np = np.zeros((B, n_stars, 3), dtype=np.float64)
    vel_np = np.zeros((B, n_stars, 3), dtype=np.float64)
    m0_np = np.zeros((B, n_stars), dtype=np.float64)
    guide_p0 = np.zeros((B, 3), dtype=np.float64)
    guide_v0 = np.zeros((B, 3), dtype=np.float64)
    gnn_feats = np.zeros((B, 64, 5), dtype=np.float32)
    gnn_pos = np.zeros((B, 64, 3), dtype=np.float32)

    for b in range(B):
        Q0, r0, R_gal = float(thetas[b, 0]), float(thetas[b, 1]), float(thetas[b, 2])
        m, p, v = make_cluster_ic(Q0, r0, seeds[b], n_stars=n_stars, eps=eps)
        gnn_feats[b], gnn_pos[b] = extract_gnn_snapshot(m, p, v, R_gal, n_nodes=64, seed=seeds[b] + 999)

        R_pc = R_gal * 1000.0
        v_circ = circular_velocity_pc_myr(R_gal)
        gp = np.array([R_pc, 0.0, 0.0], dtype=np.float64)
        gv = np.array([0.0, v_circ, 0.0], dtype=np.float64)
        guide_p0[b] = gp
        guide_v0[b] = gv

        m0_np[b] = m
        pos_np[b] = p + gp[None, :]
        vel_np[b] = v + gv[None, :]

    n_steps = int(round(t_end_myr / dt))
    dt_a = t_end_myr / n_steps

    with torch.no_grad():
        pos = torch.tensor(pos_np, dtype=torch.float64, device=device)
        vel = torch.tensor(vel_np, dtype=torch.float64, device=device)
        m_init = torch.tensor(m0_np, dtype=torch.float64, device=device)
        gp = torch.tensor(guide_p0, dtype=torch.float64, device=device)
        gv = torch.tensor(guide_v0, dtype=torch.float64, device=device)

        masses = evolved_masses(m_init, 0.0)
        acc = self_accelerations(pos, masses, eps) + mw_acceleration(pos)
        ga = mw_acceleration(gp)

        for step in range(1, n_steps + 1):
            t_now = step * dt_a
            vh = vel + 0.5 * dt_a * acc
            pos = pos + dt_a * vh
            if step % 10 == 0 or step == n_steps:
                masses = evolved_masses(m_init, t_now)
            acc = self_accelerations(pos, masses, eps) + mw_acceleration(pos)
            vel = vh + 0.5 * dt_a * acc

            # Track exact guiding-center position in Milky Way
            gvh = gv + 0.5 * dt_a * ga
            gp = gp + dt_a * gvh
            ga = mw_acceleration(gp)
            gv = gvh + 0.5 * dt_a * ga

        pos_f = pos.cpu().numpy()
        vel_f = vel.cpu().numpy() * PC_MYR_TO_KMS
        m_f = masses.cpu().numpy()
        gp_f = gp.cpu().numpy()

    profiles = np.zeros((B, 2 * len(R_BINS_PC)), dtype=np.float32)
    for b in range(B):
        profiles[b] = extract_radial_profiles(pos_f[b], vel_f[b], m_f[b], gp_f[b])

    return SimBatchOutput(profiles=profiles, gnn_feats=gnn_feats, gnn_pos=gnn_pos)
