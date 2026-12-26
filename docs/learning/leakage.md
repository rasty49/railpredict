# Leakage and time

**Leakage** means the model sees information it would not have in reality. Results look excellent and collapse in use. With time series it happens easily.

## Three ways it could have happened here

| Trap | Why it is tempting | What we do |
|---|---|---|
| Random split | It is the default in most tutorials | Split by date. Trains on one day share disruptions |
| Ride id as the trip key | It looks unique | The same id runs every day. We add the start date |
| Delay at the moment of departure | It is in the table | The final value appears up to two minutes later, so the forecast starts then |

## How features are kept honest

Every recorded value has a time at which it became known. A feature may use it only if that time is not after the forecast time.

DuckDB's **ASOF join** does this directly: it finds the latest row at or before a given time. The averages "over the last 60 minutes" subtract two running totals, one from now and one from an hour ago.

Historical averages use service dates at least two days earlier. A trip that starts late in the evening may still be running after midnight, so "yesterday" is not safely over.

## Proving it

A test moves every time that became known *after* a forecast by 37 minutes and rebuilds everything. No feature may change. Reading the code cannot give the same certainty, because mistakes hide in joins.

We also planted three leaks on purpose. The test caught all three.

## What remains

Flags such as "additional stop" are final values. We use them to remove unusual stops, although a live system would not always know them yet.
