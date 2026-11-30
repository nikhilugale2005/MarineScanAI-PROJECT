"""
ui/charts.py
============
All chart-building functions for MarineScanAI.

Every chart:
- Uses BRAND_COLORS and CLASS_COLORS from ui.theme
- Supports dark_mode: bool parameter
- Returns a Plotly figure (preferred) or Matplotlib figure as fallback
- Includes a CSV download helper (chart_to_csv)

NOTE: Plotly is the preferred backend. If not installed, charts fall back to
Matplotlib automatically via the _HAS_PLOTLY flag.

TODO: Install plotly (e.g. `pip install plotly`) to enable interactive charts.
"""
from __future__ import annotations

import csv
import io
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from ui.theme import (
    BRAND_COLORS,
    CLASS_COLORS,
    DARK_THEME,
    ERROR_COLORS,
    LIGHT_THEME,
    PLOTLY_DARK_TEMPLATE,
    PLOTLY_TEMPLATE,
    class_color,
    matplotlib_style,
    plotly_template,
)

# ---------------------------------------------------------------------------
# Optional Plotly import
# ---------------------------------------------------------------------------
try:
    import plotly.graph_objects as go
    import plotly.io as pio

    _HAS_PLOTLY = True
except ModuleNotFoundError:  # pragma: no cover
    _HAS_PLOTLY = False  # TODO: run `pip install plotly` to enable interactive charts


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _apply_plotly_template(fig: "go.Figure", dark_mode: bool) -> "go.Figure":
    """Apply the brand Plotly template to *fig* in-place and return it."""
    tpl = PLOTLY_DARK_TEMPLATE if dark_mode else PLOTLY_TEMPLATE
    fig.update_layout(**tpl["layout"])
    return fig


def _mpl_fig(dark_mode: bool) -> tuple["plt.Figure", "plt.Axes"]:
    """Return a new themed Matplotlib (fig, ax) pair."""
    with plt.rc_context(matplotlib_style(dark_mode)):
        fig, ax = plt.subplots()
    return fig, ax


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def class_breakdown_chart(
    detections_by_class: dict[str, int],
    *,
    dark_mode: bool = False,
) -> Any:
    """Horizontal bar chart: detected objects by class, colored by class palette.

    Parameters
    ----------
    detections_by_class:
        Mapping of class name → detection count.
    dark_mode:
        Whether to apply the dark brand theme.

    Returns
    -------
    Plotly Figure (interactive) or Matplotlib Figure (fallback).
    """
    if not detections_by_class:
        detections_by_class = {}

    classes = list(detections_by_class.keys())
    counts = [detections_by_class[c] for c in classes]
    colors = [class_color(c) for c in classes]

    if _HAS_PLOTLY:
        fig = go.Figure(
            go.Bar(
                x=counts,
                y=classes,
                orientation="h",
                marker_color=colors,
                text=counts,
                textposition="auto",
            )
        )
        fig.update_layout(
            title="Detections by Class",
            xaxis_title="Count",
            yaxis_title="Class",
            showlegend=False,
        )
        return _apply_plotly_template(fig, dark_mode)

    # Matplotlib fallback
    with plt.rc_context(matplotlib_style(dark_mode)):
        fig, ax = plt.subplots(figsize=(7, max(2, len(classes) * 0.6 + 1)))
        ax.barh(classes, counts, color=colors)
        ax.set_xlabel("Count")
        ax.set_title("Detections by Class")
        for i, v in enumerate(counts):
            ax.text(v + 0.05, i, str(v), va="center")
        fig.tight_layout()
    return fig


def confidence_distribution_chart(
    confidence_values: list[float],
    *,
    dark_mode: bool = False,
) -> Any:
    """Histogram of detection confidence values with 0.5 and 0.25 vertical lines.

    Parameters
    ----------
    confidence_values:
        List of confidence scores in [0, 1].
    dark_mode:
        Whether to apply the dark brand theme.

    Returns
    -------
    Plotly Figure (interactive) or Matplotlib Figure (fallback).
    """
    vals = confidence_values or []
    primary = BRAND_COLORS["primary"]
    amber = BRAND_COLORS["golden_orange"]
    red = BRAND_COLORS["burnt_sienna"]

    if _HAS_PLOTLY:
        fig = go.Figure()
        fig.add_trace(
            go.Histogram(
                x=vals,
                nbinsx=20,
                marker_color=primary,
                name="Confidence",
                xbins={"start": 0, "end": 1, "size": 0.05},
            )
        )
        fig.add_vline(x=0.5, line_dash="dash", line_color=amber, annotation_text="0.5 threshold")
        fig.add_vline(x=0.25, line_dash="dot", line_color=red, annotation_text="0.25 low")
        fig.update_layout(
            title="Confidence Distribution",
            xaxis_title="Confidence",
            yaxis_title="Count",
            bargap=0.05,
        )
        return _apply_plotly_template(fig, dark_mode)

    # Matplotlib fallback
    with plt.rc_context(matplotlib_style(dark_mode)):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(vals, bins=20, range=(0, 1), color=primary, edgecolor="none")
        ax.axvline(0.5, color=amber, linestyle="--", label="0.5 threshold")
        ax.axvline(0.25, color=red, linestyle=":", label="0.25 low")
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Count")
        ax.set_title("Confidence Distribution")
        ax.legend()
        fig.tight_layout()
    return fig


def mse_distribution_chart(
    mse_values: list[float],
    threshold: float,
    *,
    dark_mode: bool = False,
) -> Any:
    """Histogram of anomaly scores with the threshold line.

    The x-axis is labelled 'Anomaly score' (not 'MSE').

    Parameters
    ----------
    mse_values:
        List of per-image anomaly (MSE) scores.
    threshold:
        The anomaly decision threshold to draw as a vertical line.
    dark_mode:
        Whether to apply the dark brand theme.

    Returns
    -------
    Plotly Figure (interactive) or Matplotlib Figure (fallback).
    """
    vals = mse_values or []
    primary = BRAND_COLORS["primary"]
    alert = BRAND_COLORS["golden_orange"]

    if _HAS_PLOTLY:
        fig = go.Figure()
        fig.add_trace(
            go.Histogram(
                x=vals,
                nbinsx=30,
                marker_color=primary,
                name="Anomaly score",
            )
        )
        fig.add_vline(
            x=threshold,
            line_dash="dash",
            line_color=alert,
            annotation_text=f"Threshold ({threshold:.3f})",
        )
        fig.update_layout(
            title="Anomaly Score Distribution",
            xaxis_title="Anomaly score",
            yaxis_title="Count",
            bargap=0.05,
        )
        return _apply_plotly_template(fig, dark_mode)

    # Matplotlib fallback
    with plt.rc_context(matplotlib_style(dark_mode)):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(vals, bins=30, color=primary, edgecolor="none")
        ax.axvline(threshold, color=alert, linestyle="--", label=f"Threshold ({threshold:.3f})")
        ax.set_xlabel("Anomaly score")
        ax.set_ylabel("Count")
        ax.set_title("Anomaly Score Distribution")
        ax.legend()
        fig.tight_layout()
    return fig


def review_status_chart(
    status_counts: dict[str, int],
    *,
    dark_mode: bool = False,
) -> Any:
    """Donut/pie chart: Unreviewed / Reviewed / Escalated breakdown.

    Parameters
    ----------
    status_counts:
        Mapping of status label → count, e.g. {"Unreviewed": 12, "Reviewed": 5}.
    dark_mode:
        Whether to apply the dark brand theme.

    Returns
    -------
    Plotly Figure (interactive) or Matplotlib Figure (fallback).
    """
    labels = list(status_counts.keys())
    values = [status_counts[k] for k in labels]
    # Assign consistent colors by status name
    _status_palette = {
        "Unreviewed": BRAND_COLORS["sand"],
        "Reviewed": BRAND_COLORS["primary"],
        "Escalated": BRAND_COLORS["burnt_sienna"],
    }
    colors = [_status_palette.get(lbl, BRAND_COLORS["golden_orange"]) for lbl in labels]

    if _HAS_PLOTLY:
        fig = go.Figure(
            go.Pie(
                labels=labels,
                values=values,
                hole=0.45,
                marker_colors=colors,
                textinfo="label+percent",
            )
        )
        fig.update_layout(title="Review Status")
        return _apply_plotly_template(fig, dark_mode)

    # Matplotlib fallback
    with plt.rc_context(matplotlib_style(dark_mode)):
        fig, ax = plt.subplots(figsize=(5, 5))
        wedge_props = {"width": 0.5, "edgecolor": "none"}
        ax.pie(values, labels=labels, colors=colors, autopct="%1.0f%%", wedgeprops=wedge_props)
        ax.set_title("Review Status")
        fig.tight_layout()
    return fig


def per_class_performance_chart(
    per_class_data: list[dict],
    *,
    dark_mode: bool = False,
) -> Any:
    """Grouped bar: mAP@50 (solid) vs mAP@50-95 (hatched) per class.

    Parameters
    ----------
    per_class_data:
        List of dicts with keys: class_name, map50, map50_95, precision,
        recall, instances. Entries where map50 is None are skipped.
    dark_mode:
        Whether to apply the dark brand theme.

    Returns
    -------
    Plotly Figure (interactive) or Matplotlib Figure (fallback).
    """
    filtered = [d for d in per_class_data if d.get("map50") is not None]
    classes = [d["class_name"] for d in filtered]
    map50_vals = [d["map50"] for d in filtered]
    map5095_vals = [d.get("map50_95", 0) or 0 for d in filtered]
    colors = [class_color(c) for c in classes]

    if _HAS_PLOTLY:
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                name="mAP@50",
                x=classes,
                y=map50_vals,
                marker_color=colors,
                opacity=1.0,
            )
        )
        fig.add_trace(
            go.Bar(
                name="mAP@50-95",
                x=classes,
                y=map5095_vals,
                marker_color=colors,
                opacity=0.55,
                marker_pattern_shape="/",
            )
        )
        fig.update_layout(
            title="Per-class Detection Performance",
            xaxis_title="Class",
            yaxis_title="Score",
            barmode="group",
            yaxis_range=[0, 1],
        )
        return _apply_plotly_template(fig, dark_mode)

    # Matplotlib fallback
    with plt.rc_context(matplotlib_style(dark_mode)):
        x = np.arange(len(classes))
        width = 0.35
        fig, ax = plt.subplots(figsize=(max(5, len(classes) * 1.5), 5))
        bars1 = ax.bar(x - width / 2, map50_vals, width, label="mAP@50", color=colors)
        bars2 = ax.bar(
            x + width / 2,
            map5095_vals,
            width,
            label="mAP@50-95",
            color=colors,
            alpha=0.55,
            hatch="///",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(classes, rotation=15, ha="right")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Score")
        ax.set_title("Per-class Detection Performance")
        ax.legend()
        fig.tight_layout()
    return fig


def confusion_matrix_chart(
    matrix: list[list[int]],
    labels: list[str],
    *,
    dark_mode: bool = False,
) -> Any:
    """Heatmap of the confusion matrix, annotated with cell counts.

    Parameters
    ----------
    matrix:
        2-D list of int, shape (N, N).
    labels:
        Class labels for the axes, length N.
    dark_mode:
        Whether to apply the dark brand theme.

    Returns
    -------
    Plotly Figure (interactive) or Matplotlib Figure (fallback).
    """
    mat = np.array(matrix, dtype=float)
    theme = DARK_THEME if dark_mode else LIGHT_THEME

    if _HAS_PLOTLY:
        # Build annotation text
        text = [[str(int(mat[r, c])) for c in range(mat.shape[1])] for r in range(mat.shape[0])]
        fig = go.Figure(
            go.Heatmap(
                z=mat,
                x=labels,
                y=labels,
                colorscale=[
                    [0, theme["surface"]],
                    [1, BRAND_COLORS["primary"]],
                ],
                text=text,
                texttemplate="%{text}",
                showscale=True,
            )
        )
        fig.update_layout(
            title="Confusion Matrix",
            xaxis_title="Predicted",
            yaxis_title="Actual",
            yaxis_autorange="reversed",
        )
        return _apply_plotly_template(fig, dark_mode)

    # Matplotlib fallback
    with plt.rc_context(matplotlib_style(dark_mode)):
        fig, ax = plt.subplots(figsize=(max(5, len(labels)), max(5, len(labels))))
        cmap = LinearSegmentedColormap.from_list(
            "marine_confusion_matrix",
            [theme["surface"], BRAND_COLORS["primary"]],
        )
        im = ax.imshow(mat, cmap=cmap)
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_yticklabels(labels)
        for r in range(len(labels)):
            for c in range(len(labels)):
                ax.text(c, r, str(int(mat[r, c])), ha="center", va="center", fontsize=9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix")
        plt.colorbar(im, ax=ax)
        fig.tight_layout()
    return fig


def error_heatmap_figure(
    error_map: np.ndarray,
    *,
    dark_mode: bool = False,
) -> "plt.Figure":
    """Return a Matplotlib figure for a 2-D pixelwise error map.

    Uses the ``marine_reconstruction_error`` colormap derived from
    :data:`ui.theme.ERROR_COLORS`.

    Parameters
    ----------
    error_map:
        2-D NumPy array of per-pixel anomaly/reconstruction-error values.
    dark_mode:
        Whether to apply the dark brand theme.

    Returns
    -------
    matplotlib.figure.Figure
        Always Matplotlib (Plotly imshow is heavier for large arrays and would
        require the full plotly.express dependency).
    """
    cmap = LinearSegmentedColormap.from_list(
        "marine_reconstruction_error",
        list(ERROR_COLORS),
    )
    with plt.rc_context(matplotlib_style(dark_mode)):
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(error_map, cmap=cmap, aspect="auto")
        plt.colorbar(im, ax=ax, label="Anomaly score")
        ax.set_title("Pixelwise Anomaly Map")
        ax.set_axis_off()
        fig.tight_layout()
    return fig


def chart_to_csv(data: dict[str, list], filename: str) -> bytes:
    """Convert a column→values mapping to UTF-8 CSV bytes.

    Parameters
    ----------
    data:
        Dict mapping column names to lists of values (all same length).
    filename:
        Unused in the bytes output; present for API symmetry so callers can
        also pass the filename to :func:`st.download_button`.

    Returns
    -------
    bytes
        UTF-8–encoded CSV content ready for :func:`st.download_button`.
    """
    buf = io.StringIO()
    columns = list(data.keys())
    rows = zip(*[data[c] for c in columns]) if columns else []
    writer = csv.writer(buf)
    writer.writerow(columns)
    for row in rows:
        writer.writerow(row)
    return buf.getvalue().encode("utf-8")
