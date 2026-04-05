"""CAISO data download configuration."""
from pathlib import Path
from datetime import date

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "output"
FIGURES_DIR = OUTPUT_DIR / "figures"

# Date ranges
END_DATE = date(2026, 4, 5)
LMP_START = date(2024, 4, 1)        # ~2 years DAM LMP
RTM_START = date(2025, 10, 1)       # ~6 months RTM (5-min data is large)
LOAD_START = date(2024, 4, 1)       # ~2 years load
FUEL_MIX_START = date(2024, 4, 1)   # ~2 years fuel mix
STORAGE_START = date(2025, 4, 1)    # ~1 year storage

# Key trading hubs
LMP_HUBS = [
    "TH_SP15_GEN-APND",   # South Path 15 (SoCal)
    "TH_NP15_GEN-APND",   # North Path 15 (NorCal)
    "TH_ZP26_GEN-APND",   # Zone Point 26 (Central)
]

for d in [DATA_RAW, DATA_PROCESSED, OUTPUT_DIR, FIGURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)
