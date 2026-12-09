"""Interactive 3-D bathymetric terrain & point-cloud visualizations for NOAA surveys."""
from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go

from src.bathymetry import BathymetryPointCloud, grid_bathymetry_surface
from ui.theme import DARK_THEME, LIGHT_THEME, SONAR_COLORS, plotly_template


def build_bathymetry_terrain_figure(
    cloud: BathymetryPointCloud,
    *,
    grid_size: int = 120,
    max_scatter_points: int = 8000,
    show_point_cloud: bool = False,
    dark_mode: bool = True,
) -> tuple[go.Figure, dict[str, Any]]:
    """Build an interactive 3-D Plotly terrain surface from real bathymetric XYZ points."""
    surface = grid_bathymetry_surface(cloud, grid_size=grid_size)
    z_grid = surface["depth_grid_m"]
    lon_axis = surface["lon_axis"]
    lat_axis = surface["lat_axis"]
    theme = DARK_THEME if dark_mode else LIGHT_THEME
    depth_min = float(cloud.depth_m.min())
    depth_max = float(cloud.depth_m.max())

    figure = go.Figure(
        go.Surface(
            x=lon_axis,
            y=lat_axis,
            z=z_grid,
            surfacecolor=z_grid,
            colorscale=[
                [idx / (len(SONAR_COLORS) - 1), color]
                for idx, color in enumerate(SONAR_COLORS)
            ],
            cmin=depth_min,
            cmax=depth_max,
            colorbar={"title": "Depth (m)", "len": 0.65, "thickness": 14},
            lighting={
                "ambient": 0.55,
                "diffuse": 0.78,
                "specular": 0.15,
                "roughness": 0.8,
            },
            name="NOAA Multibeam Bathymetry",
            hovertemplate=(
                "Lon %{x:.5f}°<br>Lat %{y:.5f}°<br>"
                "Depth %{z:.2f} m<extra></extra>"
            ),
        )
    )

    if show_point_cloud and cloud.point_count > 0:
        step = max(1, cloud.point_count // max_scatter_points)
        figure.add_trace(
            go.Scatter3d(
                x=cloud.lon[::step],
                y=cloud.lat[::step],
                z=cloud.depth_m[::step],
                mode="markers",
                marker={
                    "size": 1.8,
                    "color": "#FFFFFF" if dark_mode else "#172A38",
                    "opacity": 0.45,
                },
                name="Sampled XYZ soundings",
                hoverinfo="skip",
            )
        )

    summary = cloud.summary()
    mean_lat_rad = np.radians(float(np.mean(lat_axis)))
    x_km = (float(lon_axis.max()) - float(lon_axis.min())) * 111.32 * float(np.cos(mean_lat_rad))
    y_km = (float(lat_axis.max()) - float(lat_axis.min())) * 110.574
    xy_scale = max(x_km, y_km, 1e-6)

    figure.update_layout(
        **plotly_template(dark_mode)["layout"],
        title={
            "text": "NOAA RB1601 real bathymetric seabed terrain (WGS84 · meters below sea level)",
            "x": 0.02,
            "xanchor": "left",
        },
        height=580,
        margin={"l": 0, "r": 0, "t": 50, "b": 0},
        scene={
            "bgcolor": theme["surface"],
            "xaxis": {"title": "Longitude (°)", "gridcolor": theme["border"]},
            "yaxis": {"title": "Latitude (°)", "gridcolor": theme["border"]},
            "zaxis": {"title": "Depth (m)", "gridcolor": theme["border"]},
            "aspectmode": "manual",
            "aspectratio": {
                "x": max(0.35, float(x_km / xy_scale)),
                "y": max(0.35, float(y_km / xy_scale)),
                "z": 0.35,
            },
            "camera": {"eye": {"x": 1.45, "y": -1.55, "z": 1.05}},
        },
    )
    stats = {
        **summary,
        "grid_size": grid_size,
        "measured_cell_count": surface["measured_cell_count"],
        "interpolated_cell_count": surface["interpolated_cell_count"],
        "coverage_fraction": surface["coverage_fraction"],
        "filled_coverage_fraction": surface["filled_coverage_fraction"],
    }
    return figure, stats
