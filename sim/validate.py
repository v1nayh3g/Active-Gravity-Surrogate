"""Physics validation gates and CPU-JAX vs RTX-4070-CUDA vs Surrogate speed benchmark."""

from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
import torch
import jax
import jax.numpy as jnp
from jax import jit, lax

from . import G_ASTRO, PC_MYR_TO_KMS, DT_MYR, EPS_PC
from .cluster_sim import (
    get_device,
    make_cluster_ic,
    self_accelerations,
    total_energy,
    mw_acceleration,
    mw_potential,
    circular_velocity_pc_myr,
)


def _isolated_trace(n_stars=600, dt=DT_MYR, t_end=40.0, eps=EPS_PC, seed=7):
    device = get_device()
    m, p, v = make_cluster_ic(1.0, 2.0, seed, n_stars=n_stars, eps=eps)
    pt = torch.tensor(p[None], dtype=torch.float64, device=device)
    vt = torch.tensor(v[None], dtype=torch.float64, device=device)
    mt = torch.tensor(m[None], dtype=torch.float64, device=device)
    E0 = float(total_energy(pt, vt, mt, eps)[0])
    a = self_accelerations(pt, mt, eps)

    n_steps = int(round(t_end / dt))
    dt_a = t_end / n_steps
    max_e, max_com = 0.0, 0.0
    for step in range(1, n_steps + 1):
        vh = vt + 0.5 * dt_a * a
        pt = pt + dt_a * vh
        a = self_accelerations(pt, mt, eps)
        vt = vh + 0.5 * dt_a * a
        if step % max(1, n_steps // 60) == 0 or step == n_steps:
            E = float(total_energy(pt, vt, mt, eps)[0])
            max_e = max(max_e, abs(E - E0) / abs(E0))
            com = (torch.sum(mt[:, :, None] * pt, dim=1) / torch.sum(mt, dim=1, keepdim=True))[0]
            max_com = max(max_com, float(torch.linalg.norm(com)))
    return max_e, max_com


def run_validation_gates(out_dir: Path | None = None) -> tuple[bool, dict]:
    device = get_device()
    print(f"[validate] Running physics gates on {device}...")

    e_prod, com_prod = _isolated_trace(dt=0.04, t_end=40.0)
    e_coarse, _ = _isolated_trace(dt=0.08, t_end=40.0)
    e_fine, _ = _isolated_trace(dt=0.02, t_end=40.0)

    # Milky Way circular orbit check at R = 8.122 kpc over 80 Myr
    R_pc = 8122.0
    vc = circular_velocity_pc_myr(8.122)
    p = torch.tensor([R_pc, 0.0, 0.0], dtype=torch.float64)
    v = torch.tensor([0.0, vc, 0.0], dtype=torch.float64)
    E0_mw = float(0.5 * torch.sum(v * v) + mw_potential(p))
    a = mw_acceleration(p)
    mw_err = 0.0
    for _ in range(2000):
        vh = v + 0.5 * 0.04 * a
        p = p + 0.04 * vh
        a = mw_acceleration(p)
        v = vh + 0.5 * 0.04 * a
        E_mw = float(0.5 * torch.sum(v * v) + mw_potential(p))
        mw_err = max(mw_err, abs(E_mw - E0_mw) / abs(E0_mw))

    v_circ_kms = vc * PC_MYR_TO_KMS
    gates = {
        "isolated_energy": {"pass": e_prod < 2e-3, "max_rel_err": e_prod, "target": 2e-3},
        "com_stability": {"pass": com_prod < 1e-10, "max_com_pc": com_prod, "target": 1e-10},
        "timestep_convergence": {
            "pass": e_fine < 0.5 * e_coarse,
            "err_dt008": e_coarse,
            "err_dt002": e_fine,
        },
        "mw_orbit_conservation": {
            "pass": (mw_err < 1e-5) and (215.0 < v_circ_kms < 245.0),
            "max_orbit_err": mw_err,
            "v_circ_solar_kms": v_circ_kms,
        },
    }
    all_ok = all(g["pass"] for g in gates.values())
    report = {"device": str(device), "gates": gates, "all_passed": all_ok}
    for k, g in gates.items():
        print(f"  [{'PASS' if g['pass'] else 'FAIL'}] {k}: {g}")
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "validation_report.json").write_text(json.dumps(report, indent=2))
    return all_ok, report


# ---------------------------------------------------------------------------
# Hardware Speed Scaling: CPU JAX (JIT) vs RTX 4070 CUDA vs Surrogate
# ---------------------------------------------------------------------------

def _make_jax_runner(n_steps: int, dt: float, eps: float):
    @jit
    def run(pos, vel, masses):
        def accel(p):
            dx = p[None, :, :] - p[:, None, :]
            d2 = jnp.sum(dx * dx, axis=-1) + eps * eps
            inv3 = d2 ** (-1.5)
            inv3 = inv3.at[jnp.diag_indices(p.shape[0])].set(0.0)
            return jnp.sum(G_ASTRO * masses[None, :, None] * dx * inv3[:, :, None], axis=1)

        def step(carry, _):
            p, v, a = carry
            vh = v + 0.5 * dt * a
            p2 = p + dt * vh
            a2 = accel(p2)
            v2 = vh + 0.5 * dt * a2
            return (p2, v2, a2), None

        a0 = accel(pos)
        (pf, vf, _), _ = lax.scan(step, (pos, vel, a0), None, length=n_steps)
        return pf, vf

    return run


def run_speed_benchmark(out_path: Path, n_steps_bench: int = 200) -> dict:
    """Measure per-cluster time (extrapolated to full 2,000-step 80-Myr run) across N.

    Compares JAX on CPU, PyTorch mixed-precision bmm on RTX 4070 CUDA, and a 5-MLP
    surrogate forward pass.
    """
    device = get_device()
    N_list = [30, 120, 500, 1500, 3000, 5000]
    scale_to_full = 2000.0 / float(n_steps_bench)

    gpu_ms_full: dict[str, float] = {}
    jax_cpu_ms_full: dict[str, float] = {}

    print(f"[bench] Benchmarking CPU JAX vs {device} CUDA across N={N_list} ({n_steps_bench} steps scaled to 2000)...")
    for N in N_list:
        m, p, v = make_cluster_ic(1.0, 2.0, seed=1, n_stars=N, eps=EPS_PC)

        # 1. PyTorch CUDA RTX 4070
        pt = torch.tensor(p[None], dtype=torch.float64, device=device)
        vt = torch.tensor(v[None], dtype=torch.float64, device=device)
        mt = torch.tensor(m[None], dtype=torch.float64, device=device)
        with torch.no_grad():
            # Warmup
            a = self_accelerations(pt, mt, EPS_PC)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_steps_bench):
                vh = vt + 0.5 * DT_MYR * a
                pt = pt + DT_MYR * vh
                a = self_accelerations(pt, mt, EPS_PC) + mw_acceleration(pt)
                vt = vh + 0.5 * DT_MYR * a
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_gpu = (time.perf_counter() - t0) * 1e3 * scale_to_full
        gpu_ms_full[str(N)] = float(t_gpu)

        # 2. JAX CPU (skip N > 1500 to avoid >2 min CPU stall; O(N^2) curve is crystal clear)
        if N <= 1500:
            jax_fn = _make_jax_runner(n_steps_bench, DT_MYR, EPS_PC)
            jp = jnp.asarray(p, dtype=jnp.float32)
            jv = jnp.asarray(v, dtype=jnp.float32)
            jm = jnp.asarray(m, dtype=jnp.float32)
            # Warmup compile
            out = jax_fn(jp, jv, jm)
            out[0].block_until_ready()
            t0 = time.perf_counter()
            out = jax_fn(jp, jv, jm)
            out[0].block_until_ready()
            t_jax = (time.perf_counter() - t0) * 1e3 * scale_to_full
            jax_cpu_ms_full[str(N)] = float(t_jax)
        print(f"  N={N:4d} | RTX 4070 GPU: {t_gpu:8.1f} ms | JAX CPU: "
              f"{f'{jax_cpu_ms_full[str(N)]:9.1f} ms' if str(N) in jax_cpu_ms_full else 'skipped (>1500)'}")

    # 3. 5-MLP Surrogate forward pass (single query on CPU — what the browser/user experiences!)
    x_dummy = torch.randn(1, 3)
    mlps = [
        torch.nn.Sequential(
            torch.nn.Linear(3, 64), torch.nn.SiLU(),
            torch.nn.Linear(64, 64), torch.nn.SiLU(),
            torch.nn.Linear(64, 32),
        )
        for _ in range(5)
    ]
    with torch.no_grad():
        for _ in range(20):
            _ = [m_(x_dummy) for m_ in mlps]
        t0 = time.perf_counter()
        for _ in range(200):
            _ = [m_(x_dummy) for m_ in mlps]
        surrogate_ms = ((time.perf_counter() - t0) / 200.0) * 1e3

    bench = {
        "n_steps_full": 2000,
        "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "jax_device": str(jax.devices()[0]),
        "gpu_ms_full": gpu_ms_full,
        "jax_cpu_ms_full": jax_cpu_ms_full,
        "surrogate_ms": float(surrogate_ms),
        "speedup_surrogate_vs_gpu_N1500": float(gpu_ms_full["1500"] / max(surrogate_ms, 1e-6)),
        "speedup_surrogate_vs_gpu_N5000": float(gpu_ms_full["5000"] / max(surrogate_ms, 1e-6)),
    }
    print(f"  Surrogate (5-MLP): {surrogate_ms:.3f} ms "
          f"({bench['speedup_surrogate_vs_gpu_N1500']:.0f}x faster than RTX 4070 at N=1500, "
          f"{bench['speedup_surrogate_vs_gpu_N5000']:.0f}x at N=5000)")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bench, indent=2))
    return bench
