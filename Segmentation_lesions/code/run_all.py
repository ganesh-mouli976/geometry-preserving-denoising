"""Run the whole MS-lesion experiment end to end (about 6 minutes on a multi-core machine)."""
import os
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
for step in ["01_load_and_mask.py", "02_denoise_and_evaluate.py", "03_parameter_sweeps.py",
             "05_sanity_checks.py", "04_figures_and_tables.py"]:
    print(">>", step, flush=True)
    subprocess.run([sys.executable, step], cwd=here, env=env, check=True)
