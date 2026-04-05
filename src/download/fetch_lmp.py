"""Download CAISO LMP data (DAM + RTM) for key trading hubs."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent.parent))

import gridstatus
import pandas as pd
from datetime import date, timedelta
from src.config import DATA_RAW, LMP_START, RTM_START, END_DATE, LMP_HUBS

caiso = gridstatus.CAISO()

def download_monthly(start_date, end_date, market, locations, prefix):
    """Download data month by month, save as parquet."""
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
            df = caiso.get_lmp(
                start=current,
                end=month_end,
                market=market,
                locations=locations,
            )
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
    print("DAM LMP (hourly) — SP15/NP15/ZP26")
    print("=" * 60)
    download_monthly(LMP_START, END_DATE, "DAY_AHEAD_HOURLY", LMP_HUBS, "dam_lmp")

    print()
    print("=" * 60)
    print("RTM LMP (5-min) — SP15/NP15/ZP26")
    print("=" * 60)
    download_monthly(RTM_START, END_DATE, "REAL_TIME_5_MIN", LMP_HUBS, "rtm_lmp")

if __name__ == "__main__":
    main()
