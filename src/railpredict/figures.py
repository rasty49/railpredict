"""Figures for the report, drawn from the JSON results so they can never disagree."""

from __future__ import annotations

import json
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from railpredict.config import HORIZONS, REPORTS
from railpredict.experiments import MODEL_DIR

FIGURES = REPORTS / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
CLUSTER_SHADES = ["#b9d6f7", "#6aa9ee", "#257de0", "#0d3f7a"]  # calm to disrupted
SOURCE = "Data: Deutsche Bahn (CC BY 4.0) via piebro/deutsche-bahn-data"
NAMES = {
    "on_time": "Assume on time",
    "historical_median": "Historical median",
    "persistence": "Delay stays the same",
    "persistence_history": "Delay + usual change",
    "linear": "Linear regression",
    "random_forest": "Random Forest",
    "boosting": "Gradient boosting",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 1,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "savefig.dpi": 200,
    }
)


def draw_all(source: str = "test") -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    results = _read(source)
    period = {"test": "Test period, June 2026", "validation": "Validation period, May 2026"}[source]
    if source == "test":
        headline(results, _read("findings"))
        lookup_table(_read("lookup"))
    error_by_horizon(results, period)
    change_against_persistence(results, period)
    feature_importance(_read("importance"))
    disruption_patterns(_read("clusters"))


def headline(results: dict[str, Any], findings: dict[str, Any]) -> None:
    """The answer and its catch, side by side."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.6), width_ratios=[1, 1.15])
    gains = [
        (
            f"{horizon} min ahead",
            _row(results, horizon, "persistence")["mae"],
            _row(results, horizon, "boosting")["mae"],
        )
        for horizon in HORIZONS
    ]
    groups = [
        (
            f"{group['change']}\n{group['share']:.0%} of trains",
            group["persistence"],
            group["boosting"],
        )
        for group in findings["60"]["by_change"]
    ]
    for axes, rows, title in (
        (left, gains, "Machine learning beats the simple rule..."),
        (right, groups, "...but only when the delay really changes"),
    ):
        for index, (_, simple, model) in enumerate(rows):
            for shift, value, color in ((-0.19, simple, ORANGE), (0.19, model, BLUE)):
                axes.barh(index + shift, value, height=0.34, color=color)
                axes.annotate(
                    f"{value:.2f}",
                    (value, index + shift),
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                )
        axes.set_yticks(range(len(rows)), [label for label, *_ in rows], color=INK)
        axes.invert_yaxis()
        axes.set_xlim(0, 1.15 * max(max(simple, model) for _, simple, model in rows))
        axes.grid(visible=False, axis="y")
        axes.tick_params(left=False)
        axes.set_xlabel("Average error, minutes")
        axes.set_title(title + "\n", loc="left", fontsize=12.5, weight="bold", color=INK)
    right.text(
        0, 1.03, "60 minutes ahead, by size of the change", transform=right.transAxes, color=MUTED
    )
    left.text(0, 1.03, "Test period, June 2026", transform=left.transAxes, color=MUTED)
    handles = [Rectangle((0, 0), 1, 1, color=color) for color in (ORANGE, BLUE)]
    figure.legend(
        handles,
        [NAMES["persistence"], NAMES["boosting"]],
        loc="lower right",
        ncols=2,
        frameon=False,
    )
    figure.text(0.01, 0.015, SOURCE, color=MUTED, fontsize=8)
    figure.tight_layout(rect=(0, 0.05, 1, 1), w_pad=3)
    _save(figure, "headline")


def lookup_table(lookup: dict[str, Any]) -> None:
    """How far a table of medians gets without any learning."""
    figure, axes = plt.subplots(figsize=(8.2, 4.4))
    methods = (
        ("persistence", NAMES["persistence"], ORANGE),
        ("section_median", "Lookup table: usual change here", AQUA),
        ("boosting", NAMES["boosting"], BLUE),
    )
    for index, horizon in enumerate(HORIZONS):
        for place, (name, label, color) in enumerate(methods):
            value = lookup[str(horizon)]["methods"][name]["mae"]
            y = index + (place - 1) * 0.27
            axes.barh(y, value, height=0.24, color=color, label=label if index == 0 else None)
            axes.annotate(
                f"{value:.2f}", (value, y), xytext=(5, 0), textcoords="offset points", va="center"
            )
    axes.set_yticks(range(len(HORIZONS)), [f"{h} min ahead" for h in HORIZONS], color=INK)
    axes.tick_params(left=False)
    axes.invert_yaxis()
    axes.grid(visible=False, axis="y")
    axes.set_xlabel("Average error, minutes")
    axes.legend(loc="upper right", frameon=False)
    title = "Most of the gain needs no machine learning"
    _finish(figure, axes, title, "Validation period, May 2026. Not measured on the test period.")
    _save(figure, "lookup")


def error_by_horizon(results: dict[str, Any], period: str) -> None:
    figure, axes = plt.subplots(figsize=(7, 4.2))
    horizons = list(HORIZONS)
    for name, colour in (("on_time", AQUA), ("persistence", ORANGE), ("boosting", BLUE)):
        rows = [_row(results, horizon, name) for horizon in horizons]
        values = [row["mae"] for row in rows]
        axes.plot(horizons, values, color=colour, linewidth=2, marker="o", markersize=7)
        axes.fill_between(
            horizons,
            [row["mae_ci"][0] for row in rows],
            [row["mae_ci"][1] for row in rows],
            color=colour,
            alpha=0.12,
            linewidth=0,
        )
        axes.annotate(
            f"{NAMES[name]}  {values[-1]:.1f}",
            (horizons[-1], values[-1]),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
        )
    axes.set_xticks(horizons)
    axes.set_xlim(12, 62)
    axes.set_ylim(bottom=0)
    axes.set_xlabel("Scheduled running time to the target station (minutes)")
    axes.set_ylabel("Mean absolute error (minutes)")
    axes.grid(axis="x", visible=False)
    _finish(figure, axes, "Forecast error by horizon", f"{period}. Bands: 95 % interval over days.")
    _save(figure, "error_by_horizon")


def change_against_persistence(results: dict[str, Any], period: str) -> None:
    names = ["persistence_history", "linear", "random_forest", "boosting"]
    figure, panels = plt.subplots(1, len(HORIZONS), figsize=(9.5, 3.2), sharey=True, sharex=True)
    for axes, horizon in zip(panels, HORIZONS, strict=True):
        for position, name in enumerate(reversed(names)):
            row = _row(results, horizon, name)
            low, high = row["mae_change_ci"]
            axes.plot([low, high], [position] * 2, color=BLUE, linewidth=2)
            axes.plot(row["mae_change"], position, "o", color=BLUE, markersize=8)
        axes.axvline(0, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
        axes.set_title(f"{horizon} minutes", loc="left", fontsize=10, color=INK)
        axes.set_yticks(range(len(names)), [NAMES[name] for name in reversed(names)])
        axes.tick_params(axis="y", labelcolor=INK, length=0)
        axes.grid(axis="y", visible=False)
    panels[1].set_xlabel("Change in mean absolute error against “delay stays the same” (minutes)")
    figure.suptitle(
        "Improvement over the persistence baseline", x=0.01, ha="left", fontsize=13, weight="bold"
    )
    figure.text(0.01, 0.885, f"{period}. Left of the dashed line is better.", color=MUTED)
    figure.text(0.01, 0.01, SOURCE, color=MUTED, fontsize=8)
    figure.tight_layout(rect=(0, 0.04, 1, 0.9))
    _save(figure, "improvement")


def feature_importance(importance: dict[str, dict[str, float]], horizon: int = 30) -> None:
    top = list(importance[str(horizon)].items())[:10][::-1]
    figure, axes = plt.subplots(figsize=(7, 4))
    bars = axes.barh([_label(name) for name, _ in top], [v for _, v in top], 0.55, color=BLUE)
    axes.bar_label(bars, fmt="%.2f", padding=4, color=INK)
    axes.grid(axis="y", visible=False)
    axes.tick_params(axis="y", labelcolor=INK, length=0)
    axes.set_xlabel("Increase in mean absolute error when the feature is shuffled (minutes)")
    _finish(
        figure,
        axes,
        f"What the {horizon}-minute model relies on",
        "Gradient boosting, validation period. Correlated features share their importance.",
    )
    _save(figure, "importance")


def disruption_patterns(report: dict[str, Any]) -> None:
    saved = joblib.load(MODEL_DIR / "network_state.joblib")
    state, panel = saved["state"], saved["panel"]
    points, labels = state.project(panel), state.label(panel)
    figure, axes = plt.subplots(figsize=(7, 4.6))
    for item in report["clusters"]:
        chosen = labels == item["cluster"]
        axes.scatter(
            points[chosen, 0],
            points[chosen, 1],
            s=22,
            color=CLUSTER_SHADES[item["cluster"]],
            edgecolor="white",
            linewidth=0.5,
            label=f"mean delay {item['mean_delay']:.1f} min, {item['share_of_hours']:.0%} of hours",
        )
    first, second = report["explained_variance"][:2]
    axes.set_xlabel(f"First principal component ({first:.0%} of variance)")
    axes.set_ylabel(f"Second principal component ({second:.0%})")
    axes.legend(
        frameon=False,
        title="k-means group",
        alignment="left",
        labelcolor=INK,
        loc="upper left",
        bbox_to_anchor=(1.0, 1.0),
    )
    _finish(
        figure,
        axes,
        "Hourly delay patterns across 55 stations",
        "Training period. One dot is one hour.",
    )
    _save(figure, "disruption_patterns")


def _row(results: dict[str, Any], horizon: int, name: str) -> dict[str, Any]:
    row: dict[str, Any] = next(
        row for row in results[str(horizon)]["models"] if row["model"] == name
    )
    return row


def _label(name: str) -> str:
    return name.replace("hist_", "usual ").replace("_n", " (count)").replace("_", " ")


def _finish(figure: Figure, axes: Axes, title: str, subtitle: str) -> None:
    axes.set_title(f"{title}\n", loc="left", fontsize=13, weight="bold", color=INK)
    axes.text(0, 1.03, subtitle, transform=axes.transAxes, color=MUTED)
    figure.text(0.01, 0.01, SOURCE, color=MUTED, fontsize=8)
    figure.tight_layout(rect=(0, 0.03, 1, 1))


def _save(figure: Figure, name: str) -> None:
    figure.savefig(FIGURES / f"{name}.png", bbox_inches="tight")
    plt.close(figure)


def _read(name: str) -> dict[str, Any]:
    report: dict[str, Any] = json.loads((REPORTS / f"{name}.json").read_text(encoding="utf-8"))
    return report
