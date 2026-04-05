"""Download CAISO fuel mix and storage data."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent.parent))

import gridstatus
import pandas as pd
from datetime import date
from src.config import DATA_RAW, FUEL_MIX_START, STORAGE_START, END_DATE

caiso = gridstatus.CAISO()

def download_monthly(start_date, end_date, fetch_fn, prefix):
    """Download data month by month."""
    out_dir = DATA_RAW / prefix
    out_dir.mkdir(parents=True, exist_ok=True)
    current = start_date
    while current < end_date:
        month_end = min(date(current.year, current.month + 1, 1) if current.month < 12 else date(current.year + 1, 1, 1), end_date)
        fname = out_dir / f"{current.strftime('%Y-%m')}.parquet"
        if fname.exists():
            print(f"  [SKIP] {fname.name} already exists")
            current = month_end
            continue
        try:
            print(f"  Fetching {prefix} {current} -> {month_end} ...")
            df = fetch_fn(start=current, end=month_end)
            if df is not None and len(df) > 0:
                df.to_parquet(fname, index=False)
                print(f"  [OK] {fname.name}: {len(df)} rows, {fname.stat().st_size/1024:.0f} KB")
            else:
                print(f"  [WARN] No data for {current}")
        except Exception as e:
            print(f"  [ERR] {current}: {e}")
        current = month_end

def main():
    print("=" * 60)
    print("Fuel Mix (Generation by Source)")
    print("=" * 60)
    download_monthly(FUEL_MIX_START, END_DATE, caiso.get_fuel_mix, "fuel_mix")

    print()
    print("=" * 60)
    print("Battery Storage")
    print("=" * 60)
    download_monthly(STORAGE_START, END_DATE, caiso.get_storage, "storage")

if __name__ == "__main__":
    main()
