# %%
from pathlib import Path

_THIS = Path(__file__).resolve()
SRC_DIR = _THIS.parents[0]           # .../contabil/src
PROJ_DIR = _THIS.parents[1]          # .../contabil
HOME = SRC_DIR

MODELS_DIR = SRC_DIR / "models"
INPUT_DIR = PROJ_DIR / "input"
PROCESSED_DIR = INPUT_DIR / "processed"
OUTPUT_DIR = PROJ_DIR / "output"

"""
print(f"Models dir: {MODELS_DIR}")
print(f"Input dir: {INPUT_DIR}")
print(f"Output dir: {OUTPUT_DIR}")
print(f"Project dir: {PROJ_DIR}")
print(f"Source dir: {SRC_DIR}")
print(f"Current file: {_THIS}")
"""
