"""Controlled Active Learning vs Random LHS experiment + Particle GNN benchmark.

Workflow:
  1. Generate a locked 48-cluster blind test set (Sobol design over Q0, r0, R_gal).
  2. Arm A (Active Learning): start with 20 LHS clusters, then run 16 rounds x 5 GPU
     simulations picking the 5 highest-epistemic-uncertainty candidates (with diversity
     spacing), recording 2D (Q0, R_gal) curiosity heatmaps at every round.
  3. Arm B (Random LHS): evaluate matched space-filling LHS budgets N = 20, 35, 50,
     65, 80, 100 using the identical 5-MLP heteroscedastic ensemble.
  4. Compare Linear baseline, Heteroscedastic Ensemble, and ParticleClusterGNN on the
     locked blind test set, log every run to results.tsv, and export browser weights.
"""

from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
from scipy.stats import qmc

from sim import PARAM_LOW, PARAM_HIGH, R_BINS_PC
from sim.cluster_sim import simulate_batch, get_device
from models import HeteroscedasticEnsemble, train_particle_gnn
from eval import evaluate_predictions


def _lhs_box(n: int, seed: int) -> np.ndarray:
    u = qmc.LatinHypercube(d=3, seed=seed).random(n)
    return (PARAM_LOW + u * (PARAM_HIGH - PARAM_LOW)).astype(np.float64)


def _sobol_box(n_pow2: int, seed: int) -> np.ndarray:
    u = qmc.Sobol(d=3, scramble=True, seed=seed).random_base2(m=n_pow2)
    return (PARAM_LOW + u * (PARAM_HIGH - PARAM_LOW)).astype(np.float64)


def _select_diverse_epistemic_batch(
    pool: np.ndarray,
    scores: np.ndarray,
    existing: np.ndarray,
    k: int = 5,
    min_dist: float = 0.14,
) -> tuple[np.ndarray, np.ndarray]:
    """Greedily pick k high-epistemic-uncertainty points with normalized diversity spacing."""
    span = PARAM_HIGH - PARAM_LOW
    pool_u = (pool - PARAM_LOW) / span
    exist_u = (existing - PARAM_LOW) / span

    # Mildly suppress candidates sitting right on top of already-simulated clusters
    d_exist = np.min(np.linalg.norm(pool_u[:, None, :] - exist_u[None, :, :], axis=-1), axis=1)
    adj = scores * np.clip(d_exist / 0.08, 0.0, 1.0)

    chosen_idx = []
    for _ in range(k):
        best = int(np.argmax(adj))
        chosen_idx.append(best)
        # Penalize neighbors around the newly selected candidate so the batch spreads out
        d_new = np.linalg.norm(pool_u - pool_u[best], axis=1)
        adj = adj * (1.0 - np.exp(-0.5 * (d_new / min_dist) ** 2))
        adj[best] = -1.0

    idx_arr = np.array(chosen_idx, dtype=int)
    return pool[idx_arr], idx_arr


def _append_tsv(path: Path, row: list[str]) -> None:
    if not path.exists():
        path.write_text(
            "run_id\tmethod\tn_sims\tnorm_rmse\trmse_log_mass\trmse_sigma_v\tr2_mean\tgaussian_nll\tcov68\tnotes\n",
            encoding="utf-8",
        )
    with path.open("a", encoding="utf-8") as f:
        f.write("\t".join(row) + "\n")


def run_experiment(
    out_dir: Path,
    ledger_path: Path,
    *,
    n_test: int = 48,
    n_init: int = 20,
    n_rounds: int = 16,
    batch_acquire: int = 5,
    seed: int = 0,
) -> dict:
    """Run the complete Active Learning vs Random LHS + Particle GNN benchmark."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    t_start = time.perf_counter()

    # Reset experiment ledger cleanly
    ledger_path.write_text(
        "run_id\tmethod\tn_sims\tnorm_rmse\trmse_log_mass\trmse_sigma_v\tr2_mean\tgaussian_nll\tcov68\tnotes\n",
        encoding="utf-8",
    )

    # 1. Generate LOCKED 48-cluster blind test set
    print(f"[exp] Generating locked {n_test}-cluster blind test set on {device}...")
    theta_test = _lhs_box(n_test, seed=seed + 777)
    test_profiles, test_gfeats, test_gpos = [], [], []
    for s in range(0, n_test, 8):
        e = min(s + 8, n_test)
        sim_out = simulate_batch(theta_test[s:e], list(range(9000 + s, 9000 + e)), device=device)
        test_profiles.append(sim_out.profiles)
        test_gfeats.append(sim_out.gnn_feats)
        test_gpos.append(sim_out.gnn_pos)
    Y_test = np.concatenate(test_profiles, axis=0)
    G_feats_te = np.concatenate(test_gfeats, axis=0)
    G_pos_te = np.concatenate(test_gpos, axis=0)
    print(f"      Blind test set ready in {time.perf_counter() - t_start:.1f}s.")

    # Fixed 36x36 slice grid over (Q0, R_gal) at r0 = 1.8 pc for the Curiosity Map animation
    q0_grid = np.linspace(PARAM_LOW[0], PARAM_HIGH[0], 36)
    rg_grid = np.linspace(PARAM_LOW[2], PARAM_HIGH[2], 36)
    QQ, RR = np.meshgrid(q0_grid, rg_grid)
    slice_grid = np.column_stack([QQ.ravel(), np.full(QQ.size, 1.8), RR.ravel()])

    # 2. Arm A: Active Learning (Epistemic Acquisition)
    print(f"\n[exp] Arm A — Active Learning: {n_init} init + {n_rounds} rounds x {batch_acquire} = {n_init + n_rounds * batch_acquire} clusters")
    X_al = _lhs_box(n_init, seed=seed + 1)
    al_profs, al_gf, al_gp = [], [], []
    for s in range(0, n_init, 8):
        e = min(s + 8, n_init)
        so = simulate_batch(X_al[s:e], list(range(1000 + s, 1000 + e)), device=device)
        al_profs.append(so.profiles)
        al_gf.append(so.gnn_feats)
        al_gp.append(so.gnn_pos)
    Y_al = np.concatenate(al_profs, axis=0)
    G_feats_al = np.concatenate(al_gf, axis=0)
    G_pos_al = np.concatenate(al_gp, axis=0)

    cand_pool = _sobol_box(11, seed=seed + 42)  # 2,048 Sobol candidates
    al_curve = []
    epi_maps = []
    ale_maps = []
    picked_per_round = []

    for rd in range(n_rounds + 1):
        ens = HeteroscedasticEnsemble(n_models=5, hidden=64, seed=seed + 10 + rd)
        ens.fit(X_al, Y_al, epochs=420, lr=3e-3, device=device)
        pred_te, epi_te, ale_te = ens.predict(theta_test)
        metrics = evaluate_predictions(Y_test, pred_te, epi_te, ale_te)
        metrics["round"] = rd
        metrics["n_sims"] = int(len(X_al))
        al_curve.append(metrics)

        # Record 2D curiosity heatmap snapshot
        _, epi_sl, ale_sl = ens.predict(slice_grid)
        # Standardized epistemic & aleatoric map averaged over outputs
        y_scale = np.maximum(np.std(Y_test, axis=0), 1e-6)
        epi_maps.append((epi_sl / y_scale[None, :]).mean(axis=1).reshape(QQ.shape).astype(np.float32))
        ale_maps.append((ale_sl / y_scale[None, :]).mean(axis=1).reshape(QQ.shape).astype(np.float32))

        print(f"  [AL rd {rd:2d} | N={len(X_al):3d}] norm_RMSE={metrics['norm_rmse']:.4f} "
              f"| R2={metrics['r2_mean']:.3f} | NLL={metrics['gaussian_nll']:.3f} | cov68={metrics['cov68']:.2f}")

        if rd in (0, 3, 6, 9, 12, n_rounds):
            _append_tsv(ledger_path, [
                f"al_r{rd:02d}", "active_ensemble", str(len(X_al)),
                f"{metrics['norm_rmse']:.4f}", f"{metrics['rmse_log_mass']:.4f}",
                f"{metrics['rmse_sigma_v_kms']:.4f}", f"{metrics['r2_mean']:.4f}",
                f"{metrics['gaussian_nll']:.4f}", f"{metrics['cov68']:.3f}",
                "epistemic_sobol_acquisition",
            ])

        if rd < n_rounds:
            scores = ens.epistemic_score(cand_pool)
            new_x, _ = _select_diverse_epistemic_batch(cand_pool, scores, X_al, k=batch_acquire)
            picked_per_round.append(new_x.astype(np.float32))
            seed_base = 2000 + rd * 50
            so = simulate_batch(new_x, list(range(seed_base, seed_base + batch_acquire)), device=device)
            X_al = np.vstack([X_al, new_x])
            Y_al = np.vstack([Y_al, so.profiles])
            G_feats_al = np.concatenate([G_feats_al, so.gnn_feats], axis=0)
            G_pos_al = np.concatenate([G_pos_al, so.gnn_pos], axis=0)

    # Keep the final N=100 Active Learning ensemble + test predictions
    final_al_ens = ens
    final_al_pred, final_al_epi, final_al_ale = final_al_ens.predict(theta_test)

    # 3. Arm B: Random LHS Baseline at matched budgets (20, 35, 50, 65, 80, 100)
    budgets = [20, 35, 50, 65, 80, 100]
    print(f"\n[exp] Arm B — Random LHS baseline at matched budgets {budgets}...")
    X_lhs_full = _lhs_box(max(budgets), seed=seed + 303)
    # Random permutation so nested prefixes remain space-filling
    perm_lhs = np.random.default_rng(seed + 404).permutation(len(X_lhs_full))
    X_lhs_full = X_lhs_full[perm_lhs]
    lhs_profs = []
    for s in range(0, len(X_lhs_full), 8):
        e = min(s + 8, len(X_lhs_full))
        so = simulate_batch(X_lhs_full[s:e], list(range(5000 + s, 5000 + e)), device=device)
        lhs_profs.append(so.profiles)
    Y_lhs_full = np.concatenate(lhs_profs, axis=0)

    lhs_curve = []
    for nb in budgets:
        ens_b = HeteroscedasticEnsemble(n_models=5, hidden=64, seed=seed + 50 + nb)
        ens_b.fit(X_lhs_full[:nb], Y_lhs_full[:nb], epochs=420, lr=3e-3, device=device)
        p_te, e_te, a_te = ens_b.predict(theta_test)
        m_b = evaluate_predictions(Y_test, p_te, e_te, a_te)
        m_b["n_sims"] = int(nb)
        lhs_curve.append(m_b)
        print(f"  [LHS     | N={nb:3d}] norm_RMSE={m_b['norm_rmse']:.4f} "
              f"| R2={m_b['r2_mean']:.3f} | NLL={m_b['gaussian_nll']:.3f} | cov68={m_b['cov68']:.2f}")
        _append_tsv(ledger_path, [
            f"lhs_n{nb:03d}", "random_lhs_ensemble", str(nb),
            f"{m_b['norm_rmse']:.4f}", f"{m_b['rmse_log_mass']:.4f}",
            f"{m_b['rmse_sigma_v_kms']:.4f}", f"{m_b['r2_mean']:.4f}",
            f"{m_b['gaussian_nll']:.4f}", f"{m_b['cov68']:.3f}",
            "space_filling_lhs_baseline",
        ])

    # 4. Simple OLS Linear Baseline (proves nonlinearity of Milky Way tides + collapse!)
    X_lin = np.hstack([np.ones((len(X_al), 1)), X_al])
    W_lin, *_ = np.linalg.lstsq(X_lin, Y_al, rcond=None)
    pred_lin = np.hstack([np.ones((len(theta_test), 1)), theta_test]) @ W_lin
    lin_metrics = evaluate_predictions(Y_test, pred_lin)
    print(f"\n  [Linear  | N={len(X_al):3d}] norm_RMSE={lin_metrics['norm_rmse']:.4f} | R2={lin_metrics['r2_mean']:.3f}")
    _append_tsv(ledger_path, [
        "lin_n100", "linear_ols", str(len(X_al)),
        f"{lin_metrics['norm_rmse']:.4f}", f"{lin_metrics['rmse_log_mass']:.4f}",
        f"{lin_metrics['rmse_sigma_v_kms']:.4f}", f"{lin_metrics['r2_mean']:.4f}",
        "n/a", "n/a", "linear_baseline_on_al_data",
    ])

    # 5. Lightweight E(3)-Invariant Particle GNN trained on the same 100 clusters
    print(f"\n[exp] Training E(3)-invariant ParticleClusterGNN on {len(X_al)} initial 64-star snapshots...")
    _, gnn_pred_te = train_particle_gnn(
        G_feats_al, G_pos_al, Y_al, G_feats_te, G_pos_te,
        epochs=340, lr=2e-3, seed=seed, device=device,
    )
    gnn_metrics = evaluate_predictions(Y_test, gnn_pred_te)
    print(f"  [GNN     | N={len(X_al):3d}] norm_RMSE={gnn_metrics['norm_rmse']:.4f} | R2={gnn_metrics['r2_mean']:.3f}")
    _append_tsv(ledger_path, [
        "gnn_n100", "particle_gnn", str(len(X_al)),
        f"{gnn_metrics['norm_rmse']:.4f}", f"{gnn_metrics['rmse_log_mass']:.4f}",
        f"{gnn_metrics['rmse_sigma_v_kms']:.4f}", f"{gnn_metrics['r2_mean']:.4f}",
        "n/a", "n/a", "64_node_knn_invariant_gnn",
    ])

    # Compute sample efficiency gain: earliest AL budget matching or beating LHS@100
    lhs100_rmse = lhs_curve[-1]["norm_rmse"]
    al_match_n = next((m["n_sims"] for m in al_curve if m["norm_rmse"] <= lhs100_rmse), al_curve[-1]["n_sims"])
    savings_factor = float(100.0 / max(al_match_n, 1))

    # Save all experiment arrays & live browser weights
    np.savez(
        out_dir / "experiment_artifacts.npz",
        theta_test=theta_test.astype(np.float32),
        Y_test=Y_test.astype(np.float32),
        X_al=X_al.astype(np.float32),
        Y_al=Y_al.astype(np.float32),
        X_lhs=X_lhs_full.astype(np.float32),
        Y_lhs=Y_lhs_full.astype(np.float32),
        al_pred_te=final_al_pred.astype(np.float32),
        al_epi_te=final_al_epi.astype(np.float32),
        al_ale_te=final_al_ale.astype(np.float32),
        gnn_pred_te=gnn_pred_te.astype(np.float32),
        q0_grid=q0_grid.astype(np.float32),
        rg_grid=rg_grid.astype(np.float32),
        epi_maps=np.stack(epi_maps, axis=0),
        ale_maps=np.stack(ale_maps, axis=0),
        picked_per_round=np.stack(picked_per_round, axis=0),
    )

    browser_json = final_al_ens.export_browser_json()
    browser_json["r_bins_pc"] = R_BINS_PC.tolist()
    browser_json["param_low"] = PARAM_LOW.tolist()
    browser_json["param_high"] = PARAM_HIGH.tolist()
    (out_dir / "browser_surrogate.json").write_text(json.dumps(browser_json), encoding="utf-8")

    summary = {
        "total_wall_seconds": float(time.perf_counter() - t_start),
        "n_test_blind": n_test,
        "al_curve": al_curve,
        "lhs_curve": lhs_curve,
        "linear_n100": lin_metrics,
        "particle_gnn_n100": gnn_metrics,
        "al_n100": al_curve[-1],
        "lhs_n100": lhs_curve[-1],
        "al_budget_matching_lhs100": int(al_match_n),
        "sample_efficiency_ratio": savings_factor,
    }
    (out_dir / "experiment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[exp] Done in {summary['total_wall_seconds']:.1f}s | "
          f"AL@100 RMSE={al_curve[-1]['norm_rmse']:.4f} vs LHS@100 RMSE={lhs100_rmse:.4f} | "
          f"AL matches LHS@100 at N={al_match_n} ({savings_factor:.2f}x budget ratio)")
    return summary
