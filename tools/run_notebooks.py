"""Executes notebooks in place (outputs saved). Usage: python tools/run_notebooks.py 03 04 05"""
import sys
import time
import traceback
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
prefixes = sys.argv[1:]
total = time.time()
for i, prefix in enumerate(prefixes, 1):
    path = next((ROOT / "notebooks").glob(f"{prefix}_*.ipynb"))
    print(f"[{i}/{len(prefixes)}] running {path.name} ...", flush=True)
    nb = nbformat.read(path, as_version=4)
    t = time.time()
    try:
        NotebookClient(nb, timeout=3600, kernel_name="python3",
                       resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    except Exception:
        # stderr is hidden by the .bat file, so print the error to stdout
        print(f"ERROR in {path.name}:", flush=True)
        traceback.print_exc(file=sys.stdout)
        sys.exit(1)
    nbformat.write(nb, path)
    print(f"      done in {time.time() - t:.0f}s", flush=True)
print(f"All {len(prefixes)} notebooks finished in {(time.time() - total) / 60:.1f} min", flush=True)
