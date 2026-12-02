"""Re-run the final analysis notebook from a clean state and check the headline numbers.

    python scripts/reproduce.py

This executes notebooks/F26-14.ipynb with Jupyter, then compares the saved result table with the
values reported in the final report. It needs the packages in requirements.txt.
"""
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "F26-14.ipynb"
TABLE = ROOT / "results" / "tables" / "k562_results_replicate_averaged.csv"

EXPECTED_RMSE = {
    "Ridge": 2.3565, "Morgan MLP": 2.3893, "Drug-Dose Ridge": 2.4930, "Global Mean": 2.5049,
    "Morgan Ridge": 2.5180, "Random Forest": 2.6333, "Extra Trees": 2.6564, "Source Drug-Dose Mean": 2.9350,
}


def main():
    command = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
               "--inplace", "--ExecutePreprocessor.timeout=1800", str(NOTEBOOK)]
    print("Running:", " ".join(command))
    if subprocess.run(command).returncode != 0:
        print("The notebook failed. Open it in Jupyter to see which cell stopped.")
        return 1

    table = pd.read_csv(TABLE).set_index("model")
    ok = True
    print(f"\n{'model':<24}{'RMSE now':>10}{'RMSE in report':>16}")
    for model, expected in EXPECTED_RMSE.items():
        value = table.loc[model, "RMSE"]
        good = abs(value - expected) < 0.001
        ok &= good
        print(f"{model:<24}{value:>10.4f}{expected:>16.4f}   {'ok' if good else 'DIFFERENT'}")
    print("\nAll numbers match the report." if ok else "\nSome numbers differ. Check package versions.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
