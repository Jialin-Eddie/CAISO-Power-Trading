# DAM Feature Availability Rule

All features used in a DAM (Day-Ahead Market) prediction model must be verified as available at the DAM bid submission time.

## CAISO DAM timeline

- **10:00 PT Day D-1**: Bid submission deadline for Day D
- A trader needs forecasts for all 24 hours of Day D BEFORE 10:00 PT on Day D-1
- CAISO publishes DAM results by ~13:00 PT Day D-1

## What IS available at 09:00 PT Day D-1

- LMP prices up to ~HE08 PT Day D-1 (latest published)
- LMP for Day D-2 and earlier: fully available
- CAISO day-ahead load forecast for Day D: published before 10:00 PT Day D-1
- CAISO renewable generation forecast: available
- Historical seasonal profiles, calendar features: always available

## What is NOT available

- `Load_lag1` for hours of Day D: actual load at HE18 of Day D is 32 hours after bid time
- `Solar_lag1` for hours of Day D: same problem
- `LMP_lag1` for early hours of Day D: LMP at HE00 of Day D is 10 hours after bid time
- Any real-time data from Day D itself

## How to apply

1. When building features for DAM prediction, anchor prediction to 09:00 PT Day D-1
2. Replace `Load_lag1` with day-ahead load forecast (or `Load_lag24` as approximation)
3. Replace `Solar_lag1` with day-ahead solar forecast (or `Solar_lag24`)
4. For LMP lags: use `LMP_lag24` (same hour yesterday) as the nearest valid lag
5. Document any feature that uses same-day actuals as a known limitation

## Origin

Discovered during experiment design review (2026-04-07). The original walk-forward used `Load_lag1` and `LMP_lag1` which are not available at DAM bid time for most delivery hours.
