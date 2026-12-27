# Changelog

This project follows [semantic versioning](https://semver.org/). For a study, a new test period or a changed method is a new major version.

## 0.1.1 – 2026-12-27

- **Leak found by an independent AI audit:** later station reports could change five inputs about other trains. The effect on May data is at most 0.003 minutes. The June result is unchanged and contains it
- Corrected rules for these inputs, `availability` command, tests with four station reports a day
- Clearer wording: a retrospective study, timetable minutes, and cancellations that were partly known before the forecast
- Protocol for the second study: corrected inputs, and the audit's other recommendations

## 0.1.0 – 2026-12-27

First version.

- Data pipeline, seven methods, one evaluation on June 2026
- Audit after the test
- Added after the test, without touching its result: comparison with a lookup table on May 2026, results where the model loses, interactive page, `reproduce` command
- A protocol for a second study, waiting for approval. No new data was evaluated
