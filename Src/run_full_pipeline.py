
"""EpiShield AI - Main AI Pipeline Orchestrator.

Runs the prepared-data AI workflow:
1. Feature Engineering
2. Forecasting
3. Risk Assessment
4. Resource Allocation

Data Engineering / SQL Server loading is intentionally excluded.
Run from the repository root:
    python Src/run_full_pipeline.py
"""

from pathlib import Path
import subprocess
import sys
from datetime import datetime


BASE_DIR = Path(__file__).resolve().parents[1]
PYTHON = sys.executable

STAGES = [
    (
        "Feature Engineering",
        BASE_DIR / "Src" / "Feature Engineering" / "feature_engineering.py",
    ),
    (
        "Forecasting",
        BASE_DIR / "Src" / "Forecasting" / "forecasting.py",
    ),
    (
        "Risk Assessment",
        BASE_DIR / "Src" / "Risk_Audit" / "risk_analysis.py",
    ),
    (
        "Resource Allocation",
        BASE_DIR / "Src" / "Resource_Allocation" / "resource_allocation.py",
    ),
]


def main():
    print("=" * 65)
    print("EPISHIELD AI - FULL AI PIPELINE")
    print(f"Started: {datetime.now().isoformat(timespec='seconds')}")
    print("=" * 65)

    for index, (stage_name, script_path) in enumerate(STAGES, start=1):
        print(f"\n[{index}/{len(STAGES)}] Starting: {stage_name}")
        print(f"Script: {script_path.relative_to(BASE_DIR)}")

        if not script_path.is_file():
            raise FileNotFoundError(
                f"{stage_name} script not found: {script_path}"
            )

        subprocess.run(
            [PYTHON, str(script_path)],
            cwd=BASE_DIR,
            check=True,
        )

        print(f"SUCCESS: {stage_name}")

    print("\n" + "=" * 65)
    print("FULL AI PIPELINE COMPLETED SUCCESSFULLY")
    print(f"Finished: {datetime.now().isoformat(timespec='seconds')}")
    print("=" * 65)


if __name__ == "__main__":
    main()
