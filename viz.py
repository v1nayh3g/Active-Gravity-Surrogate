"""Dark-sky visualizations and live Curiosity Map animation for Project 2."""

from __future__ import annotations
import io
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio.v2 as imageio

from sim import R_BINS_PC, N_PROFILE_BINS

BG = "#070B14"
PANEL = "#0D1426"
GRID = "#1E293B"
TEXT = "#F1F5F9"
MUTED = "#94A3B8"
CYAN = "#38BDF8"
AMBER = "#FBBF24"
CORAL = "#FB7185"
MINT = "#34D399"
VIOLET = "#A78BFA"


def _style(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=MUTED, labelsize=9)
    for sp in ax.spines.values():
        sp.set_color(GRID)
        sp.set_linewidth(0.8)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)


def make_curiosity_map_gif(artifacts_npz: Path, summary_json: Path, out_gif: Path) -> Path:
    """Animate the epistemic uncertainty heatmap over (Q0, R_gal) cooling down round by round."""
    art = np.load(artifacts_npz)
    summ = json.loads(summary_json.read_text(encoding="utf-8"))

    q0_g = art["q0_grid"]
    rg_g = art["rg_grid"]
    epi_maps = art["epi_maps"]         # (R+1, 36, 36)
    picked = art["picked_per_round"]   # (R, 5, 3)
    X_al = art["X_al"]                 # (N, 3)
    al_curve = summ["al_curve"]
    lhs_curve = summ["lhs_curve"]

    vmin = 0.0
    vmax = float(np.quantile(epi_maps[0], 0.98))
    lhs_ns = [m["n_sims"] for m in lhs_curve]
    lhs_errs = [m["norm_rmse"] for m in lhs_curve]

    frames = []
    n_init = al_curve[0]["n_sims"]
    for rd in range(len(epi_maps)):
        cur_n = al_curve[rd]["n_sims"]
        cur_x = X_al[:cur_n]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 5.2), facecolor=BG, gridspec_kw={"width_ratios": [1.18, 1.0]})
        fig.subplots_adjust(wspace=0.26, top=0.82, bottom=0.13, left=0.07, right=0.96)

        # Left: Epistemic Uncertainty Heatmap + acquired pins
        _style(ax1)
        im = ax1.imshow(
            epi_maps[rd],
            origin="lower",
            extent=[q0_g[0], q0_g[-1], rg_g[0], rg_g[-1]],
            aspect="auto",
            cmap="inferno",
            vmin=vmin,
            vmax=vmax,
        )
        # Existing simulated points
        ax1.scatter(cur_x[:n_init, 0], cur_x[:n_init, 2], s=24, c="#CBD5E1", alpha=0.65,
                    edgecolor=BG, lw=0.5, label="Initial 20 LHS", zorder=4)
        if cur_n > n_init:
            ax1.scatter(cur_x[n_init:, 0], cur_x[n_init:, 2], s=32, c=CYAN, alpha=0.85,
                        edgecolor=BG, lw=0.5, label="Previously requested", zorder=5)
        if rd < len(picked):
            nxt = picked[rd]
            ax1.scatter(nxt[:, 0], nxt[:, 2], s=110, c=MINT, marker="*", edgecolor=TEXT, lw=0.7,
                        label="Next 5 GPU requests", zorder=7)
        cbar = fig.colorbar(im, ax=ax1, pad=0.02, fraction=0.046)
        cbar.ax.tick_params(colors=MUTED, labelsize=8)
        cbar.set_label("Epistemic uncertainty (norm. σ)", color=MUTED, fontsize=8.5)
        ax1.set_xlabel("Initial Virial Ratio Q₀  (Cold Collapse ←  → Warm)")
        ax1.set_ylabel("Galactic Orbit Radius R_gal (kpc)")
        ax1.set_title(f"Round {rd:02d}  |  {cur_n} GPU Clusters Run", color=AMBER, fontsize=11)
        ax1.legend(loc="upper right", fontsize=7.8, facecolor=BG, edgecolor=GRID, labelcolor=TEXT, framealpha=0.88)

        # Right: Live Learning Curve (Active Learning vs Random LHS)
        _style(ax2)
        ax2.plot(lhs_ns, lhs_errs, "o--", color=CORAL, lw=1.8, ms=5.5, alpha=0.85, label="Random LHS baseline")
        al_ns_so_far = [al_curve[k]["n_sims"] for k in range(rd + 1)]
        al_errs_so_far = [al_curve[k]["norm_rmse"] for k in range(rd + 1)]
        ax2.plot(al_ns_so_far, al_errs_so_far, "o-", color=CYAN, lw=2.3, ms=5.5, label="Active Learning (epistemic)")
        ax2.scatter([al_ns_so_far[-1]], [al_errs_so_far[-1]], s=90, c=AMBER, edgecolor=TEXT, lw=0.8, zorder=6)
        ax2.set_xlim(15, 105)
        all_e = lhs_errs + [m["norm_rmse"] for m in al_curve]
        ax2.set_ylim(min(all_e) * 0.85, max(all_e) * 1.12)
        ax2.set_xlabel("Total GPU Simulations Used")
        ax2.set_ylabel("Blind Test Error (Standardized RMSE ↓)")
        ax2.set_title(f"Blind Test RMSE = {al_errs_so_far[-1]:.3f}  (R² = {al_curve[rd]['r2_mean']:.3f})", fontsize=11)
        ax2.grid(color=GRID, alpha=0.38, lw=0.6)
        ax2.legend(loc="upper right", fontsize=8.5, facecolor=BG, edgecolor=GRID, labelcolor=TEXT)

        fig.suptitle("Active Learning Curiosity Map: Where the Surrogate Asks for More Physics",
                     color=TEXT, fontsize=13.5, fontweight="bold", y=0.95)
        fig.text(0.5, 0.885,
                 "Bright orange = high model confusion (slice at r₀ = 1.8 pc)  •  Green stars = next 5 GPU runs",
                 color=MUTED, ha="center", fontsize=9.2)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=120, facecolor=BG)
        plt.close(fig)
        buf.seek(0)
        frames.append(imageio.imread(buf))

    durations = [0.35] * len(frames)
    durations[0] = 1.1
    durations[-1] = 2.6
    out_gif = Path(out_gif)
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out_gif, frames, duration=durations, loop=0)
    return out_gif


def make_efficiency_and_speed_figure(summary_json: Path, speed_json: Path, out_png: Path) -> Path:
    """Dual hero figure: Sample Efficiency (AL vs LHS vs GNN) + Hardware Speed Scaling."""
    summ = json.loads(summary_json.read_text(encoding="utf-8"))
    bench = json.loads(speed_json.read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6), facecolor=BG)
    fig.subplots_adjust(wspace=0.25, top=0.82, bottom=0.14, left=0.07, right=0.97)

    # Panel 1: Sample Efficiency on locked 48-cluster blind test set
    _style(ax1)
    al_n = [m["n_sims"] for m in summ["al_curve"]]
    al_e = [m["norm_rmse"] for m in summ["al_curve"]]
    lhs_n = [m["n_sims"] for m in summ["lhs_curve"]]
    lhs_e = [m["norm_rmse"] for m in summ["lhs_curve"]]

    ax1.plot(lhs_n, lhs_e, "o--", color=CORAL, lw=2.0, ms=6, label="Random LHS (5-MLP ensemble)")
    ax1.plot(al_n, al_e, "o-", color=CYAN, lw=2.4, ms=5.5, label="Active Learning (epistemic acquisition)")
    ax1.scatter([100], [summ["particle_gnn_n100"]["norm_rmse"]], s=120, marker="D", c=VIOLET,
                edgecolor=TEXT, lw=0.8, zorder=7, label=f"Particle GNN (N=100, R²={summ['particle_gnn_n100']['r2_mean']:.2f})")
    ax1.axhline(summ["linear_n100"]["norm_rmse"], color=MUTED, ls=":", lw=1.3,
                label=f"Linear OLS baseline (RMSE={summ['linear_n100']['norm_rmse']:.2f})")

    match_n = summ["al_budget_matching_lhs100"]
    ratio = summ["sample_efficiency_ratio"]
    ax1.axhline(lhs_e[-1], color=CORAL, ls=":", lw=0.9, alpha=0.55)
    if match_n < 100:
        ax1.annotate(
            f"Matches LHS-100 at N={match_n}\n({ratio:.1f}x fewer GPU runs)",
            xy=(match_n, lhs_e[-1]), xytext=(max(25, match_n - 18), lhs_e[-1] + 0.09),
            color=AMBER, fontsize=8.8, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.2),
            bbox=dict(boxstyle="round,pad=0.35", fc=BG, ec=AMBER, lw=0.7),
        )
    ax1.set_xlabel("Number of 1,000-Star GPU Simulations")
    ax1.set_ylabel("Blind Test Error (Standardized RMSE ↓)")
    ax1.set_ylim(0.29, 0.69)
    ax1.set_title("Sample Efficiency on 48 Blind Test Clusters", fontsize=11.5)
    ax1.grid(color=GRID, alpha=0.38, lw=0.6)
    ax1.legend(loc="upper right", fontsize=8.0, facecolor=BG, edgecolor=GRID, labelcolor=TEXT, framealpha=0.92)

    # Panel 2: Hardware Scaling (JAX CPU vs RTX 4070 CUDA vs Surrogate)
    _style(ax2)
    ns_gpu = sorted(int(k) for k in bench["gpu_ms_full"].keys())
    ts_gpu = [bench["gpu_ms_full"][str(n)] for n in ns_gpu]
    ns_jax = sorted(int(k) for k in bench["jax_cpu_ms_full"].keys())
    ts_jax = [bench["jax_cpu_ms_full"][str(n)] for n in ns_jax]
    t_surr = bench["surrogate_ms"]

    ax2.loglog(ns_jax, ts_jax, "s--", color=CORAL, lw=2.0, ms=6.5, label="JAX JIT (CPU)")
    ax2.loglog(ns_gpu, ts_gpu, "o-", color=CYAN, lw=2.4, ms=6.5, label=f"PyTorch CUDA ({bench['gpu_device'].replace('NVIDIA GeForce ', '')})")
    ax2.axhline(t_surr, color=MINT, ls="-.", lw=2.0, label=f"Trained 5-MLP Surrogate ({t_surr:.2f} ms)")

    # O(N^2) slope reference guide
    n_ref = np.array([500.0, 5000.0])
    t_ref = ts_gpu[ns_gpu.index(500)] * (n_ref / 500.0) ** 2
    ax2.loglog(n_ref, t_ref, ":", color=MUTED, lw=1.1, alpha=0.7, label="O(N²) scaling guide")

    sp5k = bench["speedup_surrogate_vs_gpu_N5000"]
    ax2.annotate(
        f"{sp5k:,.0f}x faster\nthan RTX 4070\nat N=5,000",
        xy=(5000, ts_gpu[-1]), xytext=(950, ts_gpu[-1] * 0.28),
        color=MINT, fontsize=8.8, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=MINT, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.35", fc=BG, ec=MINT, lw=0.7),
    )
    ax2.set_xlabel("Cluster Size N (Number of Stars)")
    ax2.set_ylabel("Wall-Clock Time for 80-Myr Evolution (ms)")
    ax2.set_title("Forward Speed: CPU JAX vs RTX 4070 vs Surrogate", fontsize=11.5)
    ax2.grid(which="both", color=GRID, alpha=0.32, lw=0.5)
    ax2.legend(loc="lower right", fontsize=8.2, facecolor=BG, edgecolor=GRID, labelcolor=TEXT)

    fig.suptitle("Smarter Sampling and Faster Forward Physics on a Laptop GPU",
                 color=TEXT, fontsize=14.2, fontweight="bold", y=0.95)
    fig.text(0.5, 0.885,
             "Left: Epistemic active learning vs random LHS & Particle GNN  •  Right: 2,000-step Leapfrog runtime scaling",
             color=MUTED, ha="center", fontsize=9.6)

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, facecolor=BG)
    plt.close(fig)
    return out_png


def make_profiles_and_uncertainty_figure(artifacts_npz: Path, out_png: Path) -> Path:
    """Compare true GPU radial profiles vs Heteroscedastic Ensemble (± epi/ale) vs Particle GNN."""
    art = np.load(artifacts_npz)
    theta_te = art["theta_test"]
    Y_te = art["Y_test"]
    al_pred = art["al_pred_te"]
    al_epi = art["al_epi_te"]
    al_ale = art["al_ale_te"]
    gnn_pred = art["gnn_pred_te"]

    # Pick 3 physically contrasting blind test clusters:
    # 1) Strong inner-Galaxy tides (smallest R_gal), 2) Mid-Galaxy typical, 3) Quiet outer disk (largest R_gal)
    order_r = np.argsort(theta_te[:, 2])
    picks = [int(order_r[1]), int(order_r[len(order_r) // 2]), int(order_r[-2])]
    titles = ["Strong Inner-Galaxy Tides", "Mid-Disk Cluster", "Quiet Outer-Disk Cluster"]

    fig, axes = plt.subplots(2, 3, figsize=(14.0, 7.8), facecolor=BG)
    fig.subplots_adjust(hspace=0.30, wspace=0.24, top=0.83, bottom=0.10, left=0.07, right=0.97)

    for col, (idx, tag) in enumerate(zip(picks, titles)):
        Q0, r0, Rg = theta_te[idx]
        tot = np.sqrt(al_epi[idx] ** 2 + al_ale[idx] ** 2)

        # Top row: Enclosed mass profile
        ax_m = axes[0, col]
        _style(ax_m)
        ax_m.fill_between(R_BINS_PC, al_pred[idx, :N_PROFILE_BINS] - tot[:N_PROFILE_BINS],
                          al_pred[idx, :N_PROFILE_BINS] + tot[:N_PROFILE_BINS],
                          color=CYAN, alpha=0.18, label="±1σ total (epi + ale)")
        ax_m.fill_between(R_BINS_PC, al_pred[idx, :N_PROFILE_BINS] - al_epi[idx, :N_PROFILE_BINS],
                          al_pred[idx, :N_PROFILE_BINS] + al_epi[idx, :N_PROFILE_BINS],
                          color=AMBER, alpha=0.35, label="±1σ epistemic only")
        ax_m.plot(R_BINS_PC, al_pred[idx, :N_PROFILE_BINS], "-", color=CYAN, lw=2.0, label="Active Ensemble")
        ax_m.plot(R_BINS_PC, gnn_pred[idx, :N_PROFILE_BINS], "--", color=VIOLET, lw=1.7, label="Particle GNN")
        ax_m.scatter(R_BINS_PC, Y_te[idx, :N_PROFILE_BINS], s=32, c=TEXT, zorder=6, label="True GPU N-body")
        ax_m.set_xscale("log")
        ax_m.set_title(f"{tag}\nQ₀={Q0:.2f}, r₀={r0:.1f} pc, R_gal={Rg:.1f} kpc", fontsize=10, pad=8)
        if col == 0:
            ax_m.set_ylabel("Enclosed Mass log₁₀(M(<r) + 1)")
            ax_m.legend(loc="lower right", fontsize=7.5, facecolor=BG, edgecolor=GRID, labelcolor=TEXT)
        ax_m.grid(color=GRID, alpha=0.35, lw=0.5)

        # Bottom row: 1D velocity dispersion profile
        ax_v = axes[1, col]
        _style(ax_v)
        ax_v.fill_between(R_BINS_PC, al_pred[idx, N_PROFILE_BINS:] - tot[N_PROFILE_BINS:],
                          al_pred[idx, N_PROFILE_BINS:] + tot[N_PROFILE_BINS:],
                          color=CYAN, alpha=0.18)
        ax_v.fill_between(R_BINS_PC, al_pred[idx, N_PROFILE_BINS:] - al_epi[idx, N_PROFILE_BINS:],
                          al_pred[idx, N_PROFILE_BINS:] + al_epi[idx, N_PROFILE_BINS:],
                          color=AMBER, alpha=0.35)
        ax_v.plot(R_BINS_PC, al_pred[idx, N_PROFILE_BINS:], "-", color=CYAN, lw=2.0)
        ax_v.plot(R_BINS_PC, gnn_pred[idx, N_PROFILE_BINS:], "--", color=VIOLET, lw=1.7)
        ax_v.scatter(R_BINS_PC, Y_te[idx, N_PROFILE_BINS:], s=32, c=TEXT, zorder=6)
        ax_v.set_xscale("log")
        ax_v.set_xlabel("Radius from Core r (pc)")
        if col == 0:
            ax_v.set_ylabel("1D Velocity Dispersion σ_v (km/s)")
        ax_v.grid(color=GRID, alpha=0.35, lw=0.5)

    fig.suptitle("Full Evolved Cluster Profiles: True GPU Physics vs Surrogates (Blind Test)",
                 color=TEXT, fontsize=14, fontweight="bold", y=0.95)
    fig.text(0.5, 0.885,
             "Amber ribbon = model ignorance (epistemic)  •  Blue outer ribbon = total uncertainty including random star scatter",
             color=MUTED, ha="center", fontsize=9.5)

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, facecolor=BG)
    plt.close(fig)
    return out_png
