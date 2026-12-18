"""Render swimmer-plot projections with the optional matplotlib dependency."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from charcot_gym.viz.timeline import TaskTimeline
from charcot_gym.viz.trace import ACTION_CATEGORIES, Lane

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

INSTALL_HINT = "plots require the viz extra: pip install 'charcot-gym[viz]'"
FORMATS = (".png", ".svg")
_ACTION_STYLE = {
    "read": ("o", "#4c78a8"),
    "write": ("s", "#f58518"),
    "message": ("^", "#54a24b"),
    "clinical": ("P", "#b279a2"),
    "clock": ("x", "#9d755d"),
    "submit": ("*", "#222222"),
    "invalid": ("X", "#e45756"),
    "other": (".", "#888888"),
}
_OUTCOME_COLOR = {
    "pass": "#2e7d32",
    "fail": "#c62828",
    "errored": "#757575",
    "not_supported": "#757575",
}
_AXIS_LABEL = {"minute": "Simulated minute", "step": "Step (no simulated clock)"}
_RESOURCE_STYLE = {
    "encounter": ("|", "#4c78a8"),
    "observation": ("o", "#54a24b"),
    "service_request": ("v", "#b279a2"),
    "procedure": ("D", "#f58518"),
    "medication_order": ("s", "#e45756"),
}
# Same-position actions fan out within the lane up to this many rows.
_MAX_SLOTS = 4
_SLOT_OFFSET = 0.12
# A full trace page fits under 4,000 pixels tall at the target DPI.
_TRACE_LANES_PER_PAGE = 50
_DPI = 150
_MAX_SIDE_PIXELS = 30_000
_MAX_PIXELS = 80_000_000


def _figure(rows: int, panels: int) -> Figure:
    try:
        from matplotlib.figure import Figure  # noqa: PLC0415
    except ImportError as error:
        raise RuntimeError(INSTALL_HINT) from error
    return Figure(figsize=(12, 1.5 + 0.45 * rows + 0.6 * panels), layout="constrained")


def _save(figure: Figure, out: Path) -> None:
    if out.suffix not in FORMATS:
        raise ValueError(f"output must end with {' or '.join(FORMATS)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    width, height = figure.get_size_inches()
    dpi = min(_DPI, _MAX_SIDE_PIXELS / max(width, height), (_MAX_PIXELS / (width * height)) ** 0.5)
    figure.savefig(out, dpi=dpi)


def _trace_pages(lanes: Sequence[Lane], out: Path) -> Iterator[tuple[Path, Sequence[Lane]]]:
    if not lanes:
        raise ValueError("the run has no episodes to plot")
    if len(lanes) <= _TRACE_LANES_PER_PAGE:
        yield out, lanes
        return
    for page, start in enumerate(range(0, len(lanes), _TRACE_LANES_PER_PAGE), start=1):
        path = out.with_name(f"{out.stem}-{page}{out.suffix}")
        yield path, lanes[start : start + _TRACE_LANES_PER_PAGE]


def render_trace(lanes: Sequence[Lane], out: Path) -> list[Path]:
    """Draw one row per attempt and return the paths of the pages written."""
    written = []
    for path, page_lanes in _trace_pages(lanes, out):
        _render_trace_page(page_lanes, path)
        written.append(path)
    return written


def _render_trace_page(lanes: Sequence[Lane], out: Path) -> None:
    groups = {axis: [lane for lane in lanes if lane.axis == axis] for axis in _AXIS_LABEL}
    groups = {axis: group for axis, group in groups.items() if group}
    figure = _figure(len(lanes), len(groups))
    axes = figure.subplots(
        len(groups), 1, squeeze=False, height_ratios=[len(g) for g in groups.values()]
    )[:, 0]
    for ax, (axis, group) in zip(axes, groups.items(), strict=True):
        _trace_panel(ax, group)
        ax.set_xlabel(_AXIS_LABEL[axis])
    handles = [
        axes[0].scatter([], [], marker=marker, color=color, label=category)
        for category, (marker, color) in _ACTION_STYLE.items()
        if category in {*ACTION_CATEGORIES, "submit", "invalid"}
    ]
    handles += [
        axes[0].scatter([], [], marker="v", color="#333333", label="event"),
        axes[0].scatter([], [], marker="v", facecolors="none", color="#333333", label="pending"),
        axes[0].scatter([], [], marker="D", facecolors="none", color="#9d755d", label="reminder"),
        axes[0].scatter([], [], marker="|", color="#c62828", s=120, label="deadline"),
        axes[0].scatter([], [], marker="|", color="#aaaaaa", s=120, label="session end"),
    ]
    figure.legend(handles=handles, loc="outside upper center", ncols=7, frameon=False)
    _save(figure, out)


def _trace_panel(ax: Axes, lanes: Sequence[Lane]) -> None:
    for row, lane in enumerate(lanes):
        positions = [mark.x for mark in lane.actions] + [mark.x for mark in lane.events]
        if positions:
            ax.hlines(row, min(positions), max(positions), color="#dddddd", linewidth=6, zorder=0)
        for end in lane.session_ends:
            ax.scatter(end.x, row, marker="|", color="#aaaaaa", s=200, zorder=1)
        for category, (marker, color) in _ACTION_STYLE.items():
            marks = [mark for mark in lane.actions if mark.category == category]
            ax.scatter(
                [mark.x for mark in marks],
                [row + _SLOT_OFFSET * min(mark.slot, _MAX_SLOTS - 1) for mark in marks],
                marker=marker,
                color=color,
                s=18,
                zorder=3,
            )
        for event in lane.events:
            if event.kind == "reminder":
                ax.scatter(event.x, row - 0.3, marker="D", facecolors="none", color="#9d755d")
                continue
            face = "#333333" if event.delivered else "none"
            ax.scatter(event.x, row - 0.3, marker="v", facecolors=face, color="#333333")
            for deadline in event.deadlines:
                ax.hlines(row - 0.3, event.x, deadline, color="#c62828", linewidth=1)
                ax.scatter(deadline, row - 0.3, marker="|", color="#c62828", s=120)
        ax.annotate(
            lane.outcome,
            (1.0, row),
            xycoords=("axes fraction", "data"),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=_OUTCOME_COLOR[lane.outcome],
        )
    ax.set_yticks(range(len(lanes)), [f"{lane.task_id} #{lane.attempt}" for lane in lanes])
    ax.set_ylim(len(lanes) - 0.4, -0.6)


def render_timeline(timelines: Sequence[TaskTimeline], out: Path) -> None:
    """Draw one panel per task and one row per patient."""
    rows = sum(max(len(timeline.lanes), 1) for timeline in timelines)
    figure = _figure(rows, len(timelines))
    axes = figure.subplots(
        len(timelines),
        1,
        squeeze=False,
        height_ratios=[max(len(timeline.lanes), 1) for timeline in timelines],
    )[:, 0]
    for ax, timeline in zip(axes, timelines, strict=True):
        for row, lane in enumerate(timeline.lanes):
            for interval in lane.intervals:
                marker, color = _RESOURCE_STYLE[interval.kind]
                ax.hlines(row, interval.start, interval.end, color=color, linewidth=6, alpha=0.6)
            for kind, (marker, color) in _RESOURCE_STYLE.items():
                for source, face in (("history", color), ("panel", "none")):
                    points = [p for p in lane.points if p.kind == kind and p.source == source]
                    ax.scatter(
                        [point.at for point in points],
                        [row] * len(points),
                        marker=marker,
                        facecolors=face,
                        color=color,
                        s=24,
                    )
        if timeline.panel_start is not None:
            ax.axvline(timeline.panel_start, color="#333333", linestyle="--", linewidth=1)
        ax.set_yticks(range(len(timeline.lanes)), [lane.patient for lane in timeline.lanes])
        ax.set_ylim(len(timeline.lanes) - 0.5, -0.5)
        ax.set_title(timeline.task_id, loc="left", fontsize=10)
    handles = [
        axes[0].plot([], [], color=color, linewidth=6, alpha=0.6, label="encounter period")[0]
        for marker, color in [_RESOURCE_STYLE["encounter"]]
    ]
    handles += [
        axes[0].scatter([], [], marker=marker, color=color, label=kind.replace("_", " "))
        for kind, (marker, color) in _RESOURCE_STYLE.items()
    ]
    handles += [
        axes[0].scatter(
            [], [], marker="o", facecolors="none", color="#333333", label="panel event"
        ),
        axes[0].plot([], [], color="#333333", linestyle="--", label="panel start")[0],
    ]
    figure.legend(handles=handles, loc="outside upper center", ncols=7, frameon=False)
    _save(figure, out)
