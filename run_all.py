"""Run every stage in order and collect the headline tables in one text file.

    python run_all.py              run all seven stages (about 17 minutes on two cores)
    python run_all.py --from 4     start at stage 4 (earlier outputs must exist)
    python run_all.py --only 2     run stage 2 alone and rebuild the summary file
    python run_all.py --notebooks  also execute the five lab notebooks (about 11 more minutes)

The data file must be in data/raw. See data/README.md.
"""
import argparse
import importlib
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = [
    "01_load_and_check.py",
    "02_eda.py",
    "03_validation_design.py",
    "04_model_comparison.py",
    "05_tuning_nested_cv.py",
    "06_keras_mlp.py",
    "07_final_model_and_test.py",
]
PACKAGES = ["pandas", "numpy", "scipy", "sklearn", "matplotlib", "seaborn", "pyarrow", "joblib", "tensorflow", "keras", "tensorboard",
            "nbformat", "nbclient"]


def environment():
    """Versions of Python and of every package the project imports."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    lines = [f"python      {platform.python_version()}", f"platform    {platform.platform()}"]
    for name in PACKAGES:
        try:
            module = importlib.import_module(name)
        except ImportError:
            raise SystemExit(f"Package '{name}' is missing. Install the pinned versions with: pip install -r requirements.txt")
        lines.append(f"{name:<11} {getattr(module, '__version__', 'unknown')}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="first", type=int, default=1, help="first stage to run (1 to 7)")
    parser.add_argument("--only", type=int, default=None, help="run this stage alone (1 to 7)")
    parser.add_argument("--notebooks", action="store_true", help="execute the lab notebooks after the stages")
    args = parser.parse_args()
    stages = [STAGES[args.only - 1]] if args.only else STAGES[args.first - 1:]

    env = environment()
    print(env)
    summary_dir = ROOT / "results" / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    (summary_dir / "00_environment.txt").write_text("=" * 78 + "\nENVIRONMENT\n" + "=" * 78 + "\n\n" + env + "\n")

    durations = []
    for script in stages:
        print(f"\n{'#' * 78}\n# {script}\n{'#' * 78}", flush=True)
        start = time.time()
        if subprocess.run([sys.executable, str(ROOT / "experiments" / script)], cwd=ROOT).returncode != 0:
            raise SystemExit(f"{script} failed. Later stages were not run.")
        durations.append((script, time.time() - start))

    if args.notebooks:
        start = time.time()
        if subprocess.run([sys.executable, str(ROOT / "notebooks" / "execute_notebooks.py")], cwd=ROOT).returncode != 0:
            raise SystemExit("Notebook execution failed.")
        durations.append(("notebooks", time.time() - start))

    parts = [path.read_text() for path in sorted(summary_dir.glob("*.txt"))]
    (ROOT / "results" / "summary_tables.txt").write_text("\n\n".join(parts))
    print("\nRun time")
    for name, seconds in durations:
        print(f"  {name:<34} {seconds:7.1f} s")
    print(f"\nHeadline tables written to {ROOT / 'results' / 'summary_tables.txt'}")


if __name__ == "__main__":
    main()
