from __future__ import annotations

from pathlib import Path

import pytest

from railpredict import experiments


def test_final_test_refuses_a_second_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(experiments, "REPORTS", tmp_path)
    (tmp_path / "test.json").write_text("{}")
    with pytest.raises(SystemExit, match="once, by design"):
        experiments.final_test()


def test_tuning_and_validation_never_load_the_test_period(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Records which periods each development step asks for."""
    requested: list[str] = []

    class Stop(Exception):
        pass

    def spy(horizon: int, splits: list[str]) -> None:
        requested.extend(splits)
        raise Stop

    monkeypatch.setattr(experiments, "load", spy)
    monkeypatch.setattr(experiments, "MODEL_DIR", tmp_path)  # never touch real results
    monkeypatch.setattr(experiments, "REPORTS", tmp_path)
    for step in (
        experiments.tune,
        experiments.validate,
        experiments.loss_study,
        experiments.importance,
        experiments.cluster_study,
    ):
        with pytest.raises(Stop):
            step()
    assert set(requested) == {"train", "validation"}
