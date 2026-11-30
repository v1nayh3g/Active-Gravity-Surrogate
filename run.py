"""CLI entrypoint for Active Gravity Surrogate (Project 2).

Subcommands:
  python run.py validate    # 4 GPU physics validation gates
  python run.py benchmark   # CPU JAX vs RTX 4070 CUDA vs Surrogate speed scaling
  python run.py experiment  # Active Learning vs Random LHS + Particle GNN benchmark
  python run.py viz         # Generate Curiosity Map GIF, hero plots & interactive HTML
  python run.py test        # Run pytest + anti-AI-slop prose linter
  python run.py all         # Execute full pipeline end-to-end
"""

from __future__ import annotations
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

RESULTS_DIR = ROOT / "outputs" / "results"
FIG_DIR = ROOT / "outputs" / "figures"
DOCS_DIR = ROOT / "docs"
LEDGER_TSV = ROOT / "results.tsv"


def cmd_validate(_args):
    from sim.validate import run_validation_gates
    ok, _ = run_validation_gates(RESULTS_DIR)
    return 0 if ok else 1


def cmd_benchmark(_args):
    from sim.validate import run_speed_benchmark
    run_speed_benchmark(RESULTS_DIR / "speed_benchmark.json")
    return 0


def cmd_experiment(args):
    from active_loop import run_experiment
    run_experiment(
        RESULTS_DIR,
        LEDGER_TSV,
        n_test=args.n_test,
        n_init=args.n_init,
        n_rounds=args.n_rounds,
        batch_acquire=args.batch_acquire,
        seed=args.seed,
    )
    return 0


def cmd_viz(_args):
    import viz

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    art = RESULTS_DIR / "experiment_artifacts.npz"
    summ = RESULTS_DIR / "experiment_summary.json"
    speed = RESULTS_DIR / "speed_benchmark.json"

    print("[viz] 1/3 Rendering Active Learning Curiosity Map animation GIF...")
    viz.make_curiosity_map_gif(art, summ, FIG_DIR / "curiosity_map.gif")

    print("[viz] 2/3 Rendering Sample Efficiency & Hardware Speed hero plot...")
    viz.make_efficiency_and_speed_figure(summ, speed, FIG_DIR / "sample_efficiency_and_speed.png")

    print("[viz] 3/3 Rendering Blind Test Radial Profiles + Epistemic/Aleatoric bands...")
    viz.make_profiles_and_uncertainty_figure(art, FIG_DIR / "profiles_and_uncertainty.png")

    # Sync assets to docs/assets/ for the live web explorer
    assets_dir = DOCS_DIR / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    for f in FIG_DIR.iterdir():
        if f.is_file():
            shutil.copy2(f, assets_dir / f.name)
    br_json = RESULTS_DIR / "browser_surrogate.json"
    if br_json.exists():
        shutil.copy2(br_json, assets_dir / "browser_surrogate.json")
        # Also emit JS wrapper so docs/index.html runs offline via file:// double-click
        (assets_dir / "browser_surrogate.js").write_text(
            "window.BROWSER_SURROGATE = " + br_json.read_text(encoding="utf-8") + ";\n",
            encoding="utf-8",
        )

    print(f"[viz] All figures & web assets updated in {FIG_DIR} and {assets_dir}")
    return 0


def cmd_test(_args):
    rc1 = subprocess.call([sys.executable, "-m", "pytest", str(ROOT / "tests"), "-v"])
    rc2 = subprocess.call([sys.executable, str(ROOT / "scripts" / "check_prose.py")])
    return 0 if (rc1 == 0 and rc2 == 0) else 1


def cmd_all(args):
    for fn in (cmd_validate, cmd_benchmark, cmd_experiment, cmd_viz, cmd_test):
        rc = fn(args)
        if rc != 0:
            return rc
    return 0


def main():
    p = argparse.ArgumentParser(description="Active Gravity Surrogate — Project 2 Driver")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate")
    sub.add_parser("benchmark")

    for name in ("experiment", "all"):
        sp = sub.add_parser(name)
        sp.add_argument("--n-test", type=int, default=48)
        sp.add_argument("--n-init", type=int, default=20)
        sp.add_argument("--n-rounds", type=int, default=16)
        sp.add_argument("--batch-acquire", type=int, default=5)
        sp.add_argument("--seed", type=int, default=0)

    sub.add_parser("viz")
    sub.add_parser("test")

    args = p.parse_args()
    return {
        "validate": cmd_validate,
        "benchmark": cmd_benchmark,
        "experiment": cmd_experiment,
        "viz": cmd_viz,
        "test": cmd_test,
        "all": cmd_all,
    }[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
