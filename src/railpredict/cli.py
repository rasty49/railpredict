"""``railpredict <step>``: runs the study from download to final test."""

from __future__ import annotations

import argparse
from collections.abc import Callable

from railpredict import audit, availability, experiments, figures, lookup
from railpredict.config import INTERIM, MONTHS, PROCESSED, RAW
from railpredict.dashboard import write_dashboard
from railpredict.download import download_all
from railpredict.examples import build_examples
from railpredict.findings import write_findings
from railpredict.stops import build_stops, connect


def build() -> None:
    """Turn the source files into training examples. Finished months are kept."""
    INTERIM.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for month in MONTHS:
        stops, polls = (INTERIM / f"{kind}-{month}.parquet" for kind in ("stops", "polls"))
        if not (stops.exists() and polls.exists()):
            processed, change = (
                RAW / f"{kind}-{month}.parquet" for kind in ("processed", "change")
            )
            build_stops(connect(), processed, change, stops, polls)
            print(f"{month}: stops built", flush=True)
    pattern = INTERIM.as_posix()
    build_examples(
        connect("8GB", 6),
        f"{pattern}/stops-*.parquet",
        f"{pattern}/polls-*.parquet",
        experiments.EXAMPLES,
    )
    print("examples built", flush=True)


STEPS: dict[str, Callable[[], object]] = {
    "download": download_all,
    "build": build,
    "tune": experiments.tune,
    "validate": experiments.validate,
    "loss": experiments.loss_study,
    "importance": experiments.importance,
    "clusters": experiments.cluster_study,
    "test": experiments.final_test,
    "reproduce": experiments.reproduce,
    "audit": audit.run_audit,
    "trace": audit.show_trace,
    "lookup": lookup.lookup_study,
    "availability": availability.availability_study,
    "findings": write_findings,
    "figures": figures.draw_all,
    "dashboard": write_dashboard,
}


def main() -> None:
    parser = argparse.ArgumentParser(prog="railpredict", description=__doc__)
    parser.add_argument("step", choices=STEPS)
    STEPS[parser.parse_args().step]()


if __name__ == "__main__":
    main()
