# Dataset audit: can we forecast train delays 15, 30 and 60 minutes ahead?

**Data:** Deutsche Bahn Timetables API, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), collected and
published by Piet Brömmel as [piebro/deutsche-bahn-data](https://huggingface.co/datasets/piebro/deutsche-bahn-data).
**Audited:** 2026-12-26. Every number comes from `scripts/audit_dataset.py` and is stored in
`reports/dataset_audit.json`.

## Conclusion

**Supported with reformulation.** The final recorded times behave like observations, not forecasts, and trips can be
rebuilt stop by stop. Three things have to change compared with the obvious approach:

1. **The forecast starts when the train leaves an upstream stop, not when the API was polled.** Polling happens only
   about four times a day, so poll times are a poor set of starting points.
2. **Use December 2025 to June 2026.** From July 2026 polling became irregular. In October 2026, 8.9 % of
   the non-cancelled rail arrivals we checked have no observed time (March: 0.4 %). The processed file does not mark them.
3. **Exclude replacement buses.** Most of their stops have no realtime data at all.

### Research question

> When a train leaves an upstream stop, how accurately can its arrival delay (in minutes) be predicted at a major NRW
> station that it is scheduled to reach about 15, 30 or 60 minutes later, using only information available at that
> moment? How much better is this than assuming (a) no delay and (b) that the current delay stays the same?

The horizon is **scheduled running time**, not remaining clock time. A late train may already be past its scheduled
arrival when the forecast is made (section 5).

## What was measured

| | March 2026 | October 2026 |
|---|---|---|
| Why this month | regular polling, spring clock change | irregular polling, autumn clock change |
| Stops of all trips calling at the NRW stations | 2,396,846 | 2,412,929 |
| Stops at the NRW stations | 624,283 | 659,397 |
| API snapshot rows for these trips | 4,049,528 | 4,595,229 |

"NRW stations" are 55 major stations listed in the script (54 appear in October). Sections 2, 6 and 7 describe events
at these stations, without additional stops and without stops that lack a plan record. Section 3 covers all stops of
the trips. All other months were checked with a small sample only (section 6).

## 1. What the timestamps mean

| Column | Meaning | Clock |
|---|---|---|
| `*_planned_time` | timetable | German local time, no offset stored |
| `*_change_time` (change files) | latest known time: a forecast before the event, the recorded time after it | German local time |
| `*_change_time` (processed file) | the same, **but filled with the planned time if nothing is known** | German local time |
| `snapshot_timestamp` | when the API was called | **UTC** |

**The dataset's README says all timestamps are German local time. For `snapshot_timestamp` that is wrong.** A
cancellation cannot be reported before it happens, yet cancellation times lie up to 59.8 minutes after the snapshot in
winter and up to 119.8 minutes in summer. The jump happens exactly on the two clock-change days. The collector's code
agrees: it uses `datetime.now()` on a GitHub server. Without this correction, every "recorded after the event" check is
off by one or two hours.

**Clock changes.** On 2026-03-29 no stop is planned between 02:00 and 02:59, as expected. On 2026-10-25 that hour
exists twice, but only 94 stops are recorded, against 671 a week earlier. Delays of 50 to 70 minutes are also more
common in the hour after it (39 of 876 stops, against 6 of 442). Planned times stay in order on both days. Exclude
both service dates.

## 2. Observations or forecasts?

**Observations, as long as the station was polled in time.**

| Non-cancelled arrivals at NRW stations | March | October |
|---|---|---|
| Events | 479,902 | 476,548 |
| Any realtime value | 97.3 % | 91.6 % |
| Of those: last value recorded **after** the event | 99.8 % | 94.1 % |
| Of those: last value recorded **before** the event (still a forecast) | 0.2 % | 5.9 % |
| Median time from event to last record | 4.8 h | 4.6 h |

Departures look the same (99.8 % and 95.1 % recorded after the event).

**Values stop changing once the event has happened.** Share of arrival values that differ in the next snapshot:

| Position of the two snapshots | March | October |
|---|---|---|
| Both before the event | 18.7 % | 15.3 % |
| One before, one after | 73.5 % | 78.1 % |
| Both after (first one at least 5 minutes after) | 0.1 % | 0.1 % |

**The final value is available almost immediately.** This is the key test for section 5. We took snapshots that
happened to fall close to a departure and compared them with the final value:

| Snapshot relative to the final departure time | March: equals final | October: equals final |
|---|---|---|
| 10 to 2 minutes before | 41.4 % | 36.8 % |
| 2 to 0 minutes before | 50.2 % | 49.5 % |
| 0 to 1 minute after | 72.4 % | 70.1 % |
| 1 to 2 minutes after | 96.5 % | 96.7 % |
| 2 to 5 minutes after | 99.3 % (n = 3,899) | 99.4 % (n = 2,119) |

At smaller stations, 2 to 10 minutes after departure, 97.7 % (March, n = 34,593) and 97.6 % (October, n = 19,346)
equal the final value, and 99.3 % are within one minute in both months. That check only sees stops that had a row in
the snapshot.

The large correction right at the event suggests real reports, not a frozen forecast. The data cannot show how DB
measures the time or how precise it is.

## 3. Can trips be rebuilt?

**Yes.** All stop ids follow `<ride id>-<YYMMDDHHMM>-<stop number>`.

| Trips calling at NRW stations | March | October |
|---|---|---|
| Trips | 168,338 | 191,216 |
| Different ride ids (each is reused on many days) | 14,721 | 15,645 |
| Median recorded stops per trip | 11 | 10 |
| Date in the id equals the planned departure at stop 1 | 99.9 % | 99.8 % |
| First recorded stop is stop 1 | 93.4 % | 90.3 % |
| No gap between first and last recorded stop | 94.9 % | 96.5 % |
| Planned times out of order | 0 % | under 0.01 % |
| Final times out of order by more than 1 minute | 1.0 % | 1.3 % |
| Trips crossing midnight | 2.9 % | 2.5 % |

- **Trip key:** the id without the final stop number, i.e. ride id plus start date and time. Ride id plus date alone is
  almost unique, but merges a few trips (7 in March, 154 in October).
- **Service date:** the date inside the id. It stays correct for trips that cross midnight.
- **Gaps:** they are concentrated in a few train types (`NWB`: 22 % of trips in both months; `RB`: 10 % and 15 %). The collector only covers
  stations run by DB InfraGO, which is a likely cause.
- **Errors:** March has 49 stops with a delay beyond ±720 minutes, October none.

## 4. What is known at prediction time?

The forecast is made at `T` = final departure time at the upstream stop + 2 minutes. This table is a judgement based on
sections 1 to 3 and the collector's code.

| Information | Usable? | Reason |
|---|---|---|
| Planned times, line, train type, train number, planned destination, stop number | yes | from the timetable |
| Hour, weekday, holiday, scheduled running time, number of stops in between | yes | from the timetable |
| Delay at the upstream stop and at earlier stops of the trip | yes | recorded by `T` (section 2) |
| Delays of **other** trains | only if their final time + 2 minutes is before `T` | otherwise it is the future |
| Historical averages per line or station | only from earlier service dates | otherwise it is the future |
| Any `*_change_time`, `time` or `delay_in_min` after the upstream stop | **no** | contains the target |
| `*_is_canceled`, `is_additional_stop`, `is_replacement_train` | **no** | final state; when it became known is not kept in the processed file |
| Changed platform or route (change files) | **no**, unless taken from a snapshot before `T` | same reason |
| `has_plan_record`, snapshot times, time to next poll | **no** | describe the data collection, not the train |

`delay_in_min` should not be used even as a target: it is the **departure** delay wherever a departure exists. Compute
the arrival delay from the two arrival columns.

## 5. Are 15, 30 and 60 minutes feasible?

### A. Forecast starts at a poll: too thin for training

| Horizon | Usable arrivals, March | Usable arrivals, October |
|---|---|---|
| 15 min | 12,494 | 7,026 |
| 30 min | 12,683 | 6,749 |
| 60 min | 18,756 | 10,619 |

In March these cover only 8 or 9 different hours of the day. They are still useful as an **external benchmark**,
because each snapshot contains DB's own forecast. In March its mean absolute error was 2.93, 3.74 and 5.05 minutes. Do
not compare this with the table below: the trains and starting points differ.

### B. Forecast starts at an upstream departure: feasible

One example per arrival and horizon, using the upstream stop whose scheduled running time is closest to the horizon.
"Usable" means rail only, both ends observed, neither cancelled, and polled within 6 hours (section 6).

| Horizon (allowed running time) | Usable, March | Usable, October | Error of "delay stays the same", March | Delay changes by 3+ min, March |
|---|---|---|---|---|
| 15 min (10–20) | 384,100 | 299,722 | 1.72 min | 18.7 % |
| 30 min (25–35) | 299,520 | 220,041 | 2.75 min | 33.4 % |
| 60 min (50–70) | 199,274 | 136,775 | 4.45 min | 48.2 % |

The last two columns include the few usable buses and arrivals polled late. They show that there is something to learn,
and that the simple baseline is hard to beat at 15 minutes.

**What B assumes:** that the final departure time at the upstream stop was already known when the forecast is made.
Section 2 supports this from 2 minutes after departure (99 % at major, 98 % at smaller stations), but **not at the
moment of departure** (about 70 %). Hence `T` = departure + 2 minutes.

**Two side effects to report with any result:**

- **Scheduled arrival already past:** in March this holds for 9.3 % of the 15-minute examples, 2.5 % at 30 and 0.4 % at
  60 minutes (ICE at 15 minutes: 26.1 %). These trains are very late, so report them separately.
- **Cancelled after the start:** 0.8 %, 1.7 % and 3.0 % of March targets. They have no arrival delay, so the model
  predicts the delay *given that the train arrives*.

## 6. Does polling create bias?

**Yes, strongly, once a station is not polled for more than about 6 hours.** The API forgets past stops. Share of
already observed arrivals still in the feed, March:

| Hours since planned arrival | Stop where the train continues | Final stop |
|---|---|---|
| 5 to 6 | 100 % | 100 % |
| 6 to 7 | 99.6 % | 94.7 % |
| 7 to 8 | 79.4 % | 24.7 % |
| 8 to 9 | 32.8 % | 0.5 % |

October shows the same curve. If the next poll comes later, the processed file keeps an old forecast or falls back to
the planned time. October, same time of day (10:00 to 16:59), arrivals where the train continues:

| Next poll after planned arrival | Events | Observed | Mean delay in processed file | Mean delay if observed |
|---|---|---|---|---|
| under 7 h | 103,220 | 95.3 % | 7.46 min | 7.58 min |
| 7 h or more | 35,417 | 35.6 % | 4.66 min | 10.06 min |

- **The processed file understates delays** in these gaps.
- **Keeping only observed rows overstates them.** Late trains stay in the feed longer: 7 to 10 hours after the planned
  time, 72 % of March arrivals with 30+ minutes delay are still there, against 48 % of those under 6 minutes.
- **Cancellations also disappear:** 4.5 % after long gaps against 8.0 % otherwise (October, same hours).

The gaps are not random. In October they mainly hit events around 11:00 to 15:00 and 01:00 to 04:00.

**The fix is a rule that ignores the outcome:** keep an event only if its station was polled within 6 hours after the
*planned* time. For non-cancelled rail arrivals:

| | March | October |
|---|---|---|
| Observed without the rule | 99.6 % | 91.1 % |
| Kept by the rule | 97.3 % | 81.8 % |
| Observed, among those kept | 99.9 % | 99.3 % |

**Which months are good?** Polling intervals for the whole month, and observed share for rail arrivals at the NRW
stations on **days 10 to 12 only**:

| Month | Polls per day | Time in gaps over 7 h | Observed (3-day sample) |
|---|---|---|---|
| 2025-11 | 3.8 | 9 % | 99.99 % |
| 2025-12 | 4.0 | 1 % | 99.95 % |
| 2026-01 | 4.0 | 3 % | 99.89 % |
| 2026-02 | 4.0 | 3 % | 99.98 % |
| 2026-03 | 4.0 | 2 % | 99.97 % |
| 2026-04 | 3.9 | 5 % | 100.00 % |
| 2026-05 | 4.0 | 10 % | 99.51 % |
| 2026-06 | 4.0 | 13 % | 99.96 % |
| 2026-07 | 3.7 | 48 % | 94.39 % |
| 2026-08 | 4.7 | 19 % | 99.98 % |
| 2026-09 | 4.7 | 44 % | 98.75 % |
| 2026-10 | 4.0 | 65 % | 85.45 % |
| 2026-11 | 3.2 | 91 % | 83.02 % |

## 7. How often does "no data" look like "on time"?

**Almost never for trains in a well-polled month; usually for buses.** Share of "arrival delay = 0" rows in the
processed file with no realtime value behind them:

| | March | October |
|---|---|---|
| Rail, polled within 6 h | 0.3 % | 1.2 % |
| All types, whole month | 9.9 % | 29.2 % |
| `Bus` | 79.2 % | 87.1 % |
| `S` | 0.2 % | 18.5 % |
| `RE` | 0.3 % | 19.2 % |
| `RB` | 0.2 % | 16.3 % |
| `ERB` | 0.6 % | 9.2 % |
| `NX` | 0.2 % | 7.7 % |
| `ICE` | 0.0 % | 0.6 % |

In March, 23.4 % of all arrivals are *confirmed* on time, meaning DB reported a time equal to the plan. So the roughly
25 % of rows without a delay are mostly real. `RTB` is an exception among rail operators (24.8 % unconfirmed in March).

`has_plan_record` does not help here. It says whether the timetable entry was fetched (97.8 % and 97.6 % of stops), not
whether realtime data exists. The worst day was 2026-03-16, with 14.9 % of stops lacking a plan record.

## Rules for building the training data

**Trip key:** id without the final stop number. **Order:** `train_line_station_num`. **Service date:** date in the id.

1. Convert event times from `Europe/Berlin` and snapshots from `UTC` before comparing them.
2. Drop `Bus`, additional stops, and stops without a plan record.
3. Keep a target only if its station was polled within 6 hours after the planned arrival.
4. Use the change files to require that the last value was recorded after the event, at both ends. The processed file
   alone cannot show this.
5. Drop delays beyond ±720 minutes and the service dates 2026-03-29 and 2026-10-25.
6. Remove duplicate ids across months: each monthly file is cut by *actual* time, so trips over a month boundary are
   split between two files.
7. Split by service date, never at random. One trip gives several examples, and trains on the same day affect each
   other.

**Suggested split:** train December to April, validate on May, test on June. Germany's yearly timetable changes in
mid-December, so starting on 2025-12-14 keeps all data within one timetable (general knowledge, not measured here). Use October only as a stress test, after
applying rule 3.

## What remains uncertain

- **No independent ground truth.** The final value is DB's own record. Accuracy against actual train movements was not
  tested.
- **The 2-minute delay was tested only at poll times,** which cover a limited set of hours. It is assumed to hold at
  other times.
- **Only March and October were examined in depth.** The other months rest on polling intervals and a 3-day sample.
- **Results apply to trains that arrive,** at major NRW stations. Cancellation would need its own model.
- **Seven months do not cover a full year.** Summer and autumn are missing, so seasonal effects cannot be learned reliably.
- **Data before November 2025** was not re-examined. Its far smaller station coverage makes it unsuitable for B.
