from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Mapping

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(os.environ.get("TMPDIR", "/tmp")) / "trading_news_bot_matplotlib"),
)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


EVENT_BAR_COLORS = {
    "1h": "#2a9d8f",
    "1d": "#f4b400",
    "1w": "#d62828",
}
EVENT_BAR_WIDTH = 0.24
EVENT_VALUE_LINES = {
    "previous": ("previous_value", "#2a9d8f"),
    "forecast": ("forecast_value", "#f4b400"),
    "actual": ("actual_value", "#d62828"),
}

OBSOLETE_OUTPUTS = {
    "event_reactions.csv",
    "event_type_summary.csv",
    "cumulative_return.png",
    "event_heatmap.png",
    "return_boxplot.png",
    "mfe_mae_scatter.png",
    "event_type_summary.png",
}

OBSOLETE_EVENT_TYPE_CHARTS = {
    "post_event_actual_vs_previous.png",
    "post_event_actual_vs_forecast.png",
    "post_event_previous_vs_forecast.png",
    "pre_event_previous_vs_forecast.png",
    "post_event_reaction_with_values.png",
    "pre_event_1w_with_values.png",
}


def write_event_reaction_report(
    features: pd.DataFrame,
    summary: pd.DataFrame,
    output_dir: Path,
    post_event_horizons: Mapping[str, pd.Timedelta],
    pre_event_horizons: Mapping[str, pd.Timedelta],
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    _remove_obsolete_outputs(output_dir)

    outputs = {
        "features_csv": output_dir / "event_reaction_features.csv",
        "summary_csv": output_dir / "summary_by_event_type.csv",
    }
    features.to_csv(outputs["features_csv"], index=False)
    summary.to_csv(outputs["summary_csv"], index=False)

    if features.empty:
        return outputs

    prepared = features.copy()
    prepared["event_time"] = pd.to_datetime(prepared["event_time"])
    for (event_type, event_des), group in prepared.groupby(["event_type", "event_des"], dropna=False):
        event_type_name = str(event_type) if pd.notna(event_type) else "unknown"
        event_des_name = str(event_des) if pd.notna(event_des) else "unknown"
        event_type_dir = output_dir / _safe_path_name(event_type_name)
        event_type_dir.mkdir(parents=True, exist_ok=True)
        _remove_obsolete_event_type_outputs(event_type_dir)
        _remove_current_event_type_outputs(event_type_dir)

        event_dir = event_type_dir / _safe_path_name(event_des_name)
        event_dir.mkdir(parents=True, exist_ok=True)
        _remove_obsolete_event_type_outputs(event_dir)
        _remove_current_event_type_outputs(event_dir)

        group = group.sort_values("event_time").reset_index(drop=True)
        chart_title = f"{event_type_name} - {event_des_name}"
        output_key_prefix = f"{_safe_key(event_type_name)}_{_safe_key(event_des_name)}"

        post_chart_path = event_dir / "post_event_with_values.png"
        _plot_event_timeline(
            group=group,
            title=f"{chart_title}: post-event reaction with event values",
            horizons=post_event_horizons,
            prefix="post",
            y_label="Post-event price change from pre-event close (%)",
            output_path=post_chart_path,
        )
        outputs[f"{output_key_prefix}_post_event_with_values"] = post_chart_path

        pre_chart_path = event_dir / "pre_event_with_values.png"
        _plot_event_timeline(
            group=group,
            title=f"{chart_title}: pre-event drift with event values",
            horizons=pre_event_horizons,
            prefix="pre",
            y_label="Pre-event price change to event (%)",
            output_path=pre_chart_path,
        )
        outputs[f"{output_key_prefix}_pre_event_with_values"] = pre_chart_path

    return outputs


def _plot_event_timeline(
    group: pd.DataFrame,
    title: str,
    horizons: Mapping[str, pd.Timedelta],
    prefix: str,
    y_label: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=_figure_size(group))
    x_values = _event_x_values(group)
    offsets = _bar_offsets(len(horizons))

    for offset, label in zip(offsets, horizons):
        values = pd.to_numeric(group[f"{prefix}_{label}_change"], errors="coerce") * 100
        bar_x = x_values + offset
        ax.bar(
            bar_x,
            values,
            width=EVENT_BAR_WIDTH,
            color=EVENT_BAR_COLORS.get(label, "#457b9d"),
            alpha=0.95,
            label=label,
        )
        _plot_high_low_ranges(ax, bar_x, group, prefix, label)

    _style_timeline_axis(
        ax=ax,
        group=group,
        x_values=x_values,
        y_limit=30,
        title=title,
        y_label=y_label,
    )
    value_axis = _add_event_value_axis(ax, group, x_values)
    ax.legend(loc="upper left", ncols=6, fontsize=8)
    value_axis.legend(loc="upper right", ncols=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _plot_high_low_ranges(
    ax: plt.Axes,
    x_values: np.ndarray,
    group: pd.DataFrame,
    prefix: str,
    label: str,
) -> None:
    highs = pd.to_numeric(group[f"{prefix}_{label}_high_change"], errors="coerce") * 100
    lows = pd.to_numeric(group[f"{prefix}_{label}_low_change"], errors="coerce") * 100
    ranges = ax.vlines(
        x_values,
        lows,
        highs,
        colors="#6c757d",
        linewidth=1.0,
        alpha=0.7,
        label=f"{label} high-low",
    )
    ranges.set_capstyle("round")


def _style_timeline_axis(
    ax: plt.Axes,
    group: pd.DataFrame,
    x_values: np.ndarray,
    y_limit: int,
    title: str,
    y_label: str,
) -> None:
    ax.axhline(0, color="#1f2937", linewidth=1.1)
    ax.set_ylim(-y_limit, y_limit)
    ax.set_title(title)
    ax.set_ylabel(y_label)
    ax.grid(True, axis="y", alpha=0.25)

    ax.set_xticks(x_values)
    ax.set_xticklabels([time.strftime("%d/%m/%y") for time in group["event_time"]], rotation=60, ha="right")

    if len(x_values) == 1:
        ax.set_xlim(x_values[0] - 1, x_values[0] + 1)
    else:
        padding = max((x_values[-1] - x_values[0]) * 0.03, 1)
        ax.set_xlim(x_values[0] - padding, x_values[-1] + padding)
    ax.yaxis.set_major_formatter(lambda value, _position: f"{value:.0f}%")


def _add_event_value_axis(ax: plt.Axes, group: pd.DataFrame, x_values: np.ndarray) -> plt.Axes:
    value_axis = ax.twinx()
    all_values = []
    for label, (column, color) in EVENT_VALUE_LINES.items():
        values = pd.to_numeric(group[column], errors="coerce")
        all_values.extend(values.dropna().tolist())
        value_axis.plot(
            x_values,
            values,
            color=color,
            marker="o",
            markersize=2.6,
            linewidth=1.4,
            alpha=0.9,
            label=label,
        )

    _style_event_value_axis(value_axis, all_values)
    return value_axis


def _style_event_value_axis(value_axis: plt.Axes, values: list[float]) -> None:
    value_axis.set_ylabel("Event value: previous / forecast / actual")
    value_axis.grid(False)
    if not values:
        return

    minimum = min(values)
    maximum = max(values)
    if minimum == maximum:
        padding = abs(minimum) * 0.05 or 1
    else:
        padding = (maximum - minimum) * 0.08
    value_axis.set_ylim(minimum - padding, maximum + padding)


def _bar_offsets(count: int) -> list[float]:
    if count <= 1:
        return [0]
    start = -EVENT_BAR_WIDTH * (count - 1) / 2
    return [start + index * EVENT_BAR_WIDTH for index in range(count)]


def _figure_size(group: pd.DataFrame) -> tuple[float, float]:
    width = min(72, max(16, len(group) * 0.70))
    return width, 6


def _event_x_values(group: pd.DataFrame) -> np.ndarray:
    return np.arange(len(group), dtype=float)


def _safe_path_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return cleaned.strip("_") or "unknown"


def _safe_key(value: str) -> str:
    return _safe_path_name(value).lower()


def _remove_obsolete_outputs(output_dir: Path) -> None:
    for filename in OBSOLETE_OUTPUTS:
        path = output_dir / filename
        if path.exists():
            path.unlink()


def _remove_obsolete_event_type_outputs(event_dir: Path) -> None:
    for filename in OBSOLETE_EVENT_TYPE_CHARTS:
        path = event_dir / filename
        if path.exists():
            path.unlink()


def _remove_current_event_type_outputs(event_dir: Path) -> None:
    for filename in ("post_event_with_values.png", "pre_event_with_values.png"):
        path = event_dir / filename
        if path.exists():
            path.unlink()
