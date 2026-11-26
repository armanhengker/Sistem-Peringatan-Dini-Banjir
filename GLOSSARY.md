# GLOSSARY

Canonical domain language for SIRA (Sistem Informasi Rawan Banjir). Display
strings and API field names may differ; these definitions win in any dispute.

## weather_code

BMKG numeric weather enum. Canonical for all comparisons. Display text must
never be compared.

- `0` Cerah, `1`–`2` Cerah Berawan, `3` Berawan, `4` Berawan Tebal,
  `10` Udara Kabur, `60+` Hujan (61 Ringan, 63 Sedang, …)

## weather_desc

BMKG Indonesian label snapshot attached to a `weather_code`. Display-only.
Note: BMKG itself returns code `0` and code `1` both labelled "Cerah".

## forecast_slot

One BMKG `local_datetime` row from the `cuaca` groups. Native BMKG steps
(hourly, then 3-hourly). Never interpolated, never fabricated.

## nearest forecast slot

The slot containing the current hour, else the nearest future slot. This is
what the retired `SAAT INI` hero and the bmkg.go.id `SAAT INI` card showed.
It is a forecast, not an observation.

## analysis_date

BMKG model-run vintage (UTC) that produced a forecast. Two values are only
comparable when their `analysis_date` is equal. BMKG publishes ~2 runs/day
(~08:00/20:00 WIB).

## measured radar rain

RETIRED — radar nowcast was stripped from the system (EWS is forecast-only).
Kept here so future readers know the term is retired, not missing.

## active rain trigger

RETIRED — see `measured radar rain`.

## nowcast +1h (primary, only)

RETIRED — replaced by the sliding 5-hour window below.

## sliding 5-hour window

The only displayed horizon: the next 5 clock hours (`now+1 … now+5`).
Labels are absolute wall-clock hours, values are relative offsets (never
stale). The window rolls forward as hours elapse; selection binds absolute
timestamps and falls to the earliest live hour.

## version-gated refresh

Poll the version, not the data: a cheap 1-adm4 check every 10 min triggers
the full 177-adm4 bulk refresh only when BMKG's `analysis_date` changes,
plus a scheduled catch-up after release times (~08:30/20:30 WIB).

## siren-primary hour

The horizon (1..5) chosen from backtest MAE/RMSE per horizon
(`backend/data/backtest_horizons.json`) as the siren trigger.

## observed tide / harmonic tide

`observed`: live SRGI BIG water-level feed. `harmonic`: astronomical
fallback when the feed is empty or stale. The UI always shows which one.
