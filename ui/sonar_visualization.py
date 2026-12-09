from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from ui.theme import (
    BRAND_COLORS,
    DARK_THEME,
    LIGHT_THEME,
    SONAR_COLORS,
    class_color,
    plotly_template,
)

SELECTION_COLOR = BRAND_COLORS["cyan"]
ERROR_HEATMAP_COLORS = (
    "#2B0A0E",
    "#7A1725",
    "#C52D3A",
    "#EB5A55",
    "#FFD0B5",
)
SEABED_COLORS = (
    "#10242D",
    "#334A48",
    "#576255",
    "#84745B",
    "#B6A37B",
)


def _grayscale_intensity(image: np.ndarray | Image.Image) -> np.ndarray:
    """Convert an image to normalized intensity without inventing depth data."""
    array = np.asarray(image.convert("RGB") if isinstance(image, Image.Image) else image)
    if array.size == 0:
        raise ValueError("The sonar image is empty.")
    if array.ndim == 3:
        if array.shape[2] == 1:
            array = array[:, :, 0]
        elif array.shape[2] >= 3:
            rgb = array[:, :, :3].astype(np.float32)
            array = rgb @ np.array((0.2126, 0.7152, 0.0722), dtype=np.float32)
        else:
            raise ValueError("The sonar image must be grayscale, RGB, or RGBA.")
    if array.ndim != 2 or not np.issubdtype(array.dtype, np.number):
        raise ValueError("The sonar image must be a numeric 2-D or color array.")
    intensity = array.astype(np.float32)
    if not np.isfinite(intensity).all():
        raise ValueError("The sonar image contains non-finite pixel values.")
    if np.issubdtype(array.dtype, np.integer) and array.dtype != np.uint8:
        intensity /= float(np.iinfo(array.dtype).max)
    elif float(intensity.max()) > 1:
        intensity /= 255.0
    return np.clip(intensity, 0, 1)


def intensity_surface_grid(
    image: np.ndarray | Image.Image,
    *,
    max_dimension: int = 96,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return an edge-preserving, downsampled intensity-height grid."""
    if max_dimension < 2:
        raise ValueError("max_dimension must be at least 2.")
    intensity = _grayscale_intensity(image)
    height, width = intensity.shape
    grid_height = min(height, max_dimension)
    grid_width = min(width, max_dimension)
    interpolation = (
        cv2.INTER_AREA
        if grid_height < height or grid_width < width
        else cv2.INTER_LINEAR
    )
    sampled = cv2.resize(
        intensity,
        (grid_width, grid_height),
        interpolation=interpolation,
    )
    if min(sampled.shape) >= 3:
        sampled = cv2.bilateralFilter(
            np.ascontiguousarray(sampled, dtype=np.float32),
            d=5,
            sigmaColor=0.07,
            sigmaSpace=1.35,
        )
    x = np.linspace(0, width - 1, grid_width, dtype=float)
    y = np.linspace(0, height - 1, grid_height, dtype=float)
    return x, y, np.clip(sampled, 0, 1)


def _detection_geometry(
    image_shape: tuple[int, ...],
    detections: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    height, width = image_shape[:2]
    objects = []
    for index, detection in enumerate(detections):
        coordinates = np.asarray(detection["xyxy"], dtype=float)
        if coordinates.shape != (4,) or not np.isfinite(coordinates).all():
            raise ValueError(f"Detection {index} has an invalid YOLO bounding box.")
        x1, y1, x2, y2 = coordinates.tolist()
        x1, x2 = np.clip((x1, x2), 0, width - 1)
        y1, y2 = np.clip((y1, y2), 0, height - 1)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Detection {index} has an empty YOLO bounding box.")
        class_name = str(detection["class_name"])
        confidence = float(detection["confidence"])
        if not np.isfinite(confidence):
            raise ValueError(f"Detection {index} has an invalid confidence.")
        objects.append(
            {
                "index": index,
                "class_name": class_name,
                "label": class_name.replace("_", " "),
                "confidence": confidence,
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
            }
        )
    return objects


def _scene_theme(dark_mode: bool) -> dict[str, str]:
    theme = DARK_THEME if dark_mode else LIGHT_THEME
    return {
        "background": theme["background"],
        "surface": theme["surface"],
        "text": theme["text"],
        "muted_text": theme["muted_text"],
        "border": theme["border"],
    }


def _grid_faces(rows: int, columns: int) -> tuple[list[int], list[int], list[int]]:
    first: list[int] = []
    second: list[int] = []
    third: list[int] = []
    for row in range(rows - 1):
        for column in range(columns - 1):
            top_left = row * columns + column
            top_right = top_left + 1
            bottom_left = top_left + columns
            bottom_right = bottom_left + 1
            first.extend((top_left, top_left))
            second.extend((top_right, bottom_right))
            third.extend((bottom_right, bottom_left))
    return first, second, third


def _box_mesh(
    *,
    x1: float,
    x2: float,
    y1: float,
    y2: float,
    z1: float,
    z2: float,
    name: str,
    detection_index: int,
    geometry_type: str,
    color: str,
    opacity: float,
) -> go.Mesh3d:
    return go.Mesh3d(
        x=[x1, x2, x2, x1, x1, x2, x2, x1],
        y=[y1, y1, y2, y2, y1, y1, y2, y2],
        z=[z1, z1, z1, z1, z2, z2, z2, z2],
        i=[0, 0, 4, 4, 0, 0, 1, 1, 2, 2, 3, 3],
        j=[2, 3, 5, 6, 1, 5, 2, 6, 3, 7, 0, 4],
        k=[1, 2, 6, 7, 5, 4, 6, 5, 7, 6, 4, 7],
        color=color,
        opacity=opacity,
        flatshading=False,
        lighting={
            "ambient": 0.35,
            "diffuse": 0.8,
            "specular": 0.3,
            "roughness": 0.55,
            "fresnel": 0.12,
        },
        lightposition={"x": 1000, "y": 1200, "z": 900},
        name=name,
        hoverinfo="skip",
        showscale=False,
        meta={"detection_index": detection_index, "geometry_type": geometry_type},
    )


def _round_body_meshes(
    item: dict[str, Any],
    *,
    base: float,
    selected: bool,
    geometry_type: str,
) -> list[go.BaseTraceType]:
    x1, x2 = item["x1"], item["x2"]
    y1, y2 = item["y1"], item["y2"]
    box_width = x2 - x1
    box_height = y2 - y1
    along_x = box_width >= box_height
    long_start, long_end = (x1, x2) if along_x else (y1, y2)
    minor_center = (y1 + y2) / 2 if along_x else (x1 + x2) / 2
    radius_scale = 0.31 if geometry_type == "pipeline" else 0.39
    radius = min(box_width, box_height) * radius_scale
    stations = np.linspace(0, 1, 25)
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    vertices_x: list[float] = []
    vertices_y: list[float] = []
    vertices_z: list[float] = []
    for station in stations:
        profile = (
            0.96 + 0.04 * np.sin(np.pi * station) ** 2
            if geometry_type == "pipeline"
            else max(0.04, float(np.sin(np.pi * station) ** 0.42))
        )
        long_coordinate = long_start + station * (long_end - long_start)
        for angle in angles:
            lateral = radius * profile * np.cos(angle)
            vertical = radius * profile * np.sin(angle)
            if along_x:
                vertices_x.append(float(long_coordinate))
                vertices_y.append(float(minor_center + lateral))
            else:
                vertices_x.append(float(minor_center + lateral))
                vertices_y.append(float(long_coordinate))
            vertices_z.append(float(base + radius + vertical))

    face_i: list[int] = []
    face_j: list[int] = []
    face_k: list[int] = []
    ring_count = len(angles)
    for station in range(len(stations) - 1):
        for ring in range(ring_count):
            next_ring = (ring + 1) % ring_count
            first = station * ring_count + ring
            second = station * ring_count + next_ring
            third = (station + 1) * ring_count + next_ring
            fourth = (station + 1) * ring_count + ring
            face_i.extend((first, first))
            face_j.extend((second, third))
            face_k.extend((third, fourth))

    color = SELECTION_COLOR if selected else class_color(item["class_name"])
    mesh = go.Mesh3d(
        x=vertices_x,
        y=vertices_y,
        z=vertices_z,
        i=face_i,
        j=face_j,
        k=face_k,
        color=color,
        opacity=0.96 if selected else 0.9,
        flatshading=False,
        lighting={
            "ambient": 0.3,
            "diffuse": 0.82,
            "specular": 0.55,
            "roughness": 0.34 if geometry_type == "pipeline" else 0.5,
            "fresnel": 0.24,
        },
        lightposition={"x": -900, "y": -1200, "z": 1200},
        name=(
            "pipeline · simulated cylindrical body"
            if geometry_type == "pipeline"
            else "mine cylinder · simulated rounded body"
        ),
        hoverinfo="skip",
        showscale=False,
        meta={"detection_index": item["index"], "geometry_type": geometry_type},
    )

    band_x: list[float | None] = []
    band_y: list[float | None] = []
    band_z: list[float | None] = []
    for station in ((0.18, 0.82) if geometry_type == "pipeline" else (0.22, 0.78)):
        center = long_start + station * (long_end - long_start)
        profile = (
            0.96 + 0.04 * np.sin(np.pi * station) ** 2
            if geometry_type == "pipeline"
            else max(0.04, float(np.sin(np.pi * station) ** 0.42))
        )
        for angle in np.linspace(0, 2 * np.pi, 25):
            lateral = radius * profile * 1.07 * np.cos(angle)
            vertical = radius + radius * profile * 1.07 * np.sin(angle)
            if along_x:
                band_x.append(float(center))
                band_y.append(float(minor_center + lateral))
            else:
                band_x.append(float(minor_center + lateral))
                band_y.append(float(center))
            band_z.append(float(base + vertical))
        band_x.append(None)
        band_y.append(None)
        band_z.append(None)
    bands = go.Scatter3d(
        x=band_x,
        y=band_y,
        z=band_z,
        mode="lines",
        line={"color": "#D8C9A1" if not selected else SELECTION_COLOR, "width": 4},
        name=(
            "pipeline · simulated couplings"
            if geometry_type == "pipeline"
            else "mine cylinder · simulated bands"
        ),
        hoverinfo="skip",
        showlegend=False,
        meta={"detection_index": item["index"], "geometry_type": f"{geometry_type}_details"},
    )
    return [mesh, bands]


def _crab_pot_mesh(
    item: dict[str, Any],
    *,
    base: float,
    height: float,
    selected: bool,
) -> go.Scatter3d:
    x1, x2 = item["x1"], item["x2"]
    y1, y2 = item["y1"], item["y2"]
    inset_x = (x2 - x1) * 0.09
    inset_y = (y2 - y1) * 0.09
    bottom = base + height * 0.05
    top = base + height * 0.92
    x_low, x_high = x1, x2
    y_low, y_high = y1, y2
    x_top_low, x_top_high = x1 + inset_x, x2 - inset_x
    y_top_low, y_top_high = y1 + inset_y, y2 - inset_y

    line_x: list[float | None] = []
    line_y: list[float | None] = []
    line_z: list[float | None] = []

    def add_line(points: list[tuple[float, float, float]]) -> None:
        line_x.extend(point[0] for point in points)
        line_y.extend(point[1] for point in points)
        line_z.extend(point[2] for point in points)
        line_x.append(None)
        line_y.append(None)
        line_z.append(None)

    for fraction in (0.06, 0.5, 0.94):
        z = bottom + fraction * (top - bottom)
        ratio = fraction
        x_min = x_low + ratio * (x_top_low - x_low)
        x_max = x_high + ratio * (x_top_high - x_high)
        y_min = y_low + ratio * (y_top_low - y_low)
        y_max = y_high + ratio * (y_top_high - y_high)
        add_line(
            [
                (x_min, y_min, z),
                (x_max, y_min, z),
                (x_max, y_max, z),
                (x_min, y_max, z),
                (x_min, y_min, z),
            ]
        )

    for x_bottom, x_top in ((x_low, x_top_low), (x_high, x_top_high)):
        for y_bottom, y_top in ((y_low, y_top_low), (y_high, y_top_high)):
            add_line([(x_bottom, y_bottom, bottom), (x_top, y_top, top)])

    net_divisions = 5
    for division in range(1, net_divisions):
        fraction = division / net_divisions
        for z in (bottom + height * 0.08, top):
            height_ratio = (z - bottom) / (top - bottom)
            x_min = x_low + fraction * (x_top_low - x_low) * height_ratio
            x_max = x_high + fraction * (x_top_high - x_high) * height_ratio
            add_line([(x_min, y_low, z), (x_min, y_high, z)])
        y_side = y_low + fraction * (y_high - y_low)
        top_y = y_top_low + fraction * (y_top_high - y_top_low)
        add_line([(x_low, y_side, bottom), (x_top_low, top_y, top)])
        add_line([(x_high, y_side, bottom), (x_top_high, top_y, top)])
        x_side = x_low + fraction * (x_high - x_low)
        top_x = x_top_low + fraction * (x_top_high - x_top_low)
        add_line([(x_side, y_low, bottom), (top_x, y_top_low, top)])
        add_line([(x_side, y_high, bottom), (top_x, y_top_high, top)])

    return go.Scatter3d(
        x=line_x,
        y=line_y,
        z=line_z,
        mode="lines",
        line={
            "color": SELECTION_COLOR if selected else class_color(item["class_name"]),
            "width": 3.5 if selected else 2.2,
        },
        name="crab pot · simulated framed trap and netting",
        hoverinfo="skip",
        showlegend=False,
        meta={"detection_index": item["index"], "geometry_type": "crab_pot_frame"},
    )


def _contact_shadow(
    item: dict[str, Any],
    *,
    base: float,
    scale: float,
    selected: bool,
) -> go.Mesh3d:
    center_x = (item["x1"] + item["x2"]) / 2
    center_y = (item["y1"] + item["y2"]) / 2
    radius_x = (item["x2"] - item["x1"]) * 0.48
    radius_y = (item["y2"] - item["y1"]) * 0.48
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    shadow_z = base + scale * 0.0008
    x = [center_x, *(center_x + radius_x * np.cos(angles))]
    y = [center_y, *(center_y + radius_y * np.sin(angles))]
    z = [shadow_z] * len(x)
    return go.Mesh3d(
        x=x,
        y=y,
        z=z,
        i=[0] * len(angles),
        j=list(range(1, len(angles) + 1)),
        k=[index + 2 if index + 2 < len(x) else 1 for index in range(len(angles))],
        color="#071521",
        opacity=0.34 if selected else 0.23,
        flatshading=True,
        name="simulated contact shadow · not model output",
        hoverinfo="skip",
        showlegend=False,
        meta={"detection_index": item["index"], "geometry_type": "simulated_shadow"},
    )


def _detection_footprint(
    item: dict[str, Any],
    *,
    base: float,
    selected: bool,
    scale: float,
) -> go.Scatter3d:
    return go.Scatter3d(
        x=[item["x1"], item["x2"], item["x2"], item["x1"], item["x1"]],
        y=[item["y1"], item["y1"], item["y2"], item["y2"], item["y1"]],
        z=[base + scale * 0.0015] * 5,
        mode="lines",
        line={
            "color": SELECTION_COLOR if selected else "#F2EBDD",
            "width": 3 if selected else 1.6,
            "dash": "dash",
        },
        name=f"YOLO bbox · {item['label']} · actual source pixels",
        hoverinfo="skip",
        showlegend=False,
        meta={"detection_index": item["index"], "role": "model_output"},
    )


def _shipwreck_meshes(
    item: dict[str, Any],
    *,
    base: float,
    height: float,
    selected: bool,
) -> list[go.Mesh3d]:
    x1, x2 = item["x1"], item["x2"]
    y1, y2 = item["y1"], item["y2"]
    box_width = x2 - x1
    box_height = y2 - y1
    along_x = box_width >= box_height
    long_start, long_end = (x1, x2) if along_x else (y1, y2)
    long_length = long_end - long_start
    minor_center = (y1 + y2) / 2 if along_x else (x1 + x2) / 2
    minor_half = (box_height if along_x else box_width) * 0.48
    station_count = 9
    ring_count = 12
    vertices_x: list[float] = []
    vertices_y: list[float] = []
    vertices_z: list[float] = []
    for station in np.linspace(0, 1, station_count):
        profile = 0.1 + 0.9 * np.sin(np.pi * station) ** 0.72
        long_coordinate = long_start + station * long_length
        for angle in np.linspace(0, 2 * np.pi, ring_count, endpoint=False):
            lateral = minor_half * profile * np.cos(angle)
            vertical = height * (0.08 + 0.62 * (0.5 + 0.5 * np.sin(angle)))
            if along_x:
                vertices_x.append(float(long_coordinate))
                vertices_y.append(float(minor_center + lateral))
            else:
                vertices_x.append(float(minor_center + lateral))
                vertices_y.append(float(long_coordinate))
            vertices_z.append(float(base + vertical))

    face_i: list[int] = []
    face_j: list[int] = []
    face_k: list[int] = []
    for station in range(station_count - 1):
        for ring in range(ring_count):
            next_ring = (ring + 1) % ring_count
            top_left = station * ring_count + ring
            top_right = station * ring_count + next_ring
            bottom_left = top_left + ring_count
            bottom_right = top_right + ring_count
            face_i.extend((top_left, top_left))
            face_j.extend((top_right, bottom_right))
            face_k.extend((bottom_right, bottom_left))

    color = SELECTION_COLOR if selected else class_color(item["class_name"])
    opacity = 0.94 if selected else 0.84
    hull = go.Mesh3d(
        x=vertices_x,
        y=vertices_y,
        z=vertices_z,
        i=face_i,
        j=face_j,
        k=face_k,
        color=color,
        opacity=opacity,
        flatshading=False,
        lighting={
            "ambient": 0.32,
            "diffuse": 0.85,
            "specular": 0.42,
            "roughness": 0.42,
            "fresnel": 0.18,
        },
        lightposition={"x": 1000, "y": 1200, "z": 1000},
        name="shipwreck · simulated hull",
        hoverinfo="skip",
        showscale=False,
        meta={"detection_index": item["index"], "geometry_type": "shipwreck_hull"},
    )

    cabin_long_start = long_start + long_length * 0.39
    cabin_long_end = long_start + long_length * 0.61
    cabin_minor_half = minor_half * 0.34
    if along_x:
        cabin_x1, cabin_x2 = cabin_long_start, cabin_long_end
        cabin_y1, cabin_y2 = minor_center - cabin_minor_half, minor_center + cabin_minor_half
    else:
        cabin_x1, cabin_x2 = minor_center - cabin_minor_half, minor_center + cabin_minor_half
        cabin_y1, cabin_y2 = cabin_long_start, cabin_long_end
    cabin = _box_mesh(
        x1=cabin_x1,
        x2=cabin_x2,
        y1=cabin_y1,
        y2=cabin_y2,
        z1=base + height * 0.57,
        z2=base + height * 0.98,
        name="shipwreck · simulated superstructure",
        detection_index=item["index"],
        geometry_type="shipwreck_superstructure",
        color=SELECTION_COLOR if selected else class_color("shipwreck"),
        opacity=0.96 if selected else 0.9,
    )
    return [hull, cabin]


def _ghost_net_meshes(
    item: dict[str, Any],
    *,
    base: float,
    height: float,
    selected: bool,
) -> tuple[go.Mesh3d, go.Scatter3d]:
    rows = 7
    columns = 9
    u, v = np.meshgrid(
        np.linspace(0, 1, columns),
        np.linspace(0, 1, rows),
    )
    x = item["x1"] + u * (item["x2"] - item["x1"])
    y = item["y1"] + v * (item["y2"] - item["y1"])
    sag = (
        0.1
        + 0.55 * np.square(2 * u - 1)
        + 0.18 * np.square(2 * v - 1)
        + 0.06 * np.cos(4 * np.pi * u) * np.cos(3 * np.pi * v)
    )
    z = base + height * sag
    face_i, face_j, face_k = _grid_faces(rows, columns)
    color = SELECTION_COLOR if selected else class_color(item["class_name"])
    mesh = go.Mesh3d(
        x=x.ravel().tolist(),
        y=y.ravel().tolist(),
        z=z.ravel().tolist(),
        i=face_i,
        j=face_j,
        k=face_k,
        color=color,
        opacity=0.5 if selected else 0.3,
        flatshading=False,
        lighting={
            "ambient": 0.5,
            "diffuse": 0.7,
            "specular": 0.28,
            "roughness": 0.75,
            "fresnel": 0.2,
        },
        lightposition={"x": 1000, "y": 1200, "z": 900},
        name="ghost net · simulated net mesh",
        hoverinfo="skip",
        showscale=False,
        meta={"detection_index": item["index"], "geometry_type": "ghost_net_mesh"},
    )

    wire_x: list[float | None] = []
    wire_y: list[float | None] = []
    wire_z: list[float | None] = []
    for row in range(rows):
        wire_x.extend([*x[row, :].tolist(), None])
        wire_y.extend([*y[row, :].tolist(), None])
        wire_z.extend([*z[row, :].tolist(), None])
    for column in range(columns):
        wire_x.extend([*x[:, column].tolist(), None])
        wire_y.extend([*y[:, column].tolist(), None])
        wire_z.extend([*z[:, column].tolist(), None])
    strands = go.Scatter3d(
        x=wire_x,
        y=wire_y,
        z=wire_z,
        mode="lines",
        line={
            "color": color,
            "width": 3.2 if selected else 1.8,
        },
        name="ghost net · simulated strands",
        hoverinfo="skip",
        showlegend=False,
        meta={"detection_index": item["index"], "geometry_type": "ghost_net_strands"},
    )
    return mesh, strands


def build_sonar_surface_figure(
    image: np.ndarray | Image.Image,
    detections: list[dict[str, Any]],
    *,
    selected_detection_index: int | None = None,
    dark_mode: bool = False,
) -> go.Figure:
    """Build an intensity-height surface with overlays from actual YOLO boxes."""
    x, y, intensity = intensity_surface_grid(image)
    image_shape = np.asarray(image).shape
    image_height, image_width = image_shape[:2]
    objects = _detection_geometry(image_shape, detections)
    theme = _scene_theme(dark_mode)
    image_scale = float(max(image_width, image_height))
    figure = go.Figure(
        go.Surface(
            x=x,
            y=y,
            z=intensity,
            surfacecolor=intensity,
            colorscale=[
                [position / (len(SONAR_COLORS) - 1), color]
                for position, color in enumerate(SONAR_COLORS)
            ],
            cmin=0,
            cmax=1,
            colorbar={"title": "Sonar return", "len": 0.62, "thickness": 14},
            lighting={
                "ambient": 0.62,
                "diffuse": 0.72,
                "specular": 0.18,
                "roughness": 0.82,
                "fresnel": 0.12,
            },
            lightposition={"x": 900, "y": 1200, "z": 1000},
            name="Sonar intensity",
            hovertemplate="x %{x:.0f} px<br>y %{y:.0f} px<br>Intensity %{surfacecolor:.3f}<extra></extra>",
        )
    )
    for item in objects:
        selected = item["index"] == selected_detection_index
        figure.add_trace(
            go.Scatter3d(
                x=[item["x1"], item["x2"], item["x2"], item["x1"], item["x1"]],
                y=[item["y1"], item["y1"], item["y2"], item["y2"], item["y1"]],
                z=[1.045] * 5,
                mode="lines",
                line={
                    "color": SELECTION_COLOR
                    if selected
                    else class_color(item["class_name"]),
                    "width": 7 if selected else 3.5,
                },
                name=f"YOLO box · {item['label']}",
                hoverinfo="skip",
                showlegend=False,
                meta={"detection_index": item["index"], "geometry_type": "yolo_box"},
            )
        )

    selectable_trace_index = len(figure.data)
    figure.add_trace(
        go.Scatter3d(
            x=[(item["x1"] + item["x2"]) / 2 for item in objects],
            y=[(item["y1"] + item["y2"]) / 2 for item in objects],
            z=[1.085] * len(objects),
            mode="markers+text",
            text=[item["label"] for item in objects],
            textposition="top center",
            textfont={"size": 11, "color": theme["text"]},
            customdata=[
                [item["index"], item["confidence"]]
                for item in objects
            ],
            marker={
                "size": [
                    15 if item["index"] == selected_detection_index else 7
                    for item in objects
                ],
                "color": [
                    SELECTION_COLOR
                    if item["index"] == selected_detection_index
                    else class_color(item["class_name"])
                    for item in objects
                ],
                "line": {
                    "color": [
                        SELECTION_COLOR
                        if item["index"] == selected_detection_index
                        else theme["background"]
                        for item in objects
                    ],
                    "width": 2.5 if selected_detection_index is not None else 1,
                },
            },
            name="YOLO detections",
            hovertemplate=(
                "%{text}<br>Confidence %{customdata[1]:.3f}<br>"
                "x %{x:.0f} px · y %{y:.0f} px"
                "<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        **plotly_template(dark_mode)["layout"],
        title={
            "text": "Smoothed sonar intensity · source-pixel coordinates",
            "x": 0.02,
            "xanchor": "left",
        },
        height=540,
        margin={"l": 0, "r": 0, "t": 50, "b": 0},
        meta={"selectable_trace_index": selectable_trace_index},
        uirevision="sonar-intensity-surface",
        scene={
            "bgcolor": theme["surface"],
            "xaxis": {
                "title": "Image X (source px)",
                "gridcolor": theme["border"],
                "backgroundcolor": theme["surface"],
                "showspikes": False,
            },
            "yaxis": {
                "title": "Image Y (source px)",
                "autorange": "reversed",
                "gridcolor": theme["border"],
                "backgroundcolor": theme["surface"],
                "showspikes": False,
            },
            "zaxis": {
                "title": "Intensity-derived height (not depth)",
                "range": [0, 1.2],
                "gridcolor": theme["border"],
                "backgroundcolor": theme["surface"],
                "showspikes": False,
            },
            "aspectmode": "manual",
            "aspectratio": {
                "x": image_width / image_scale,
                "y": image_height / image_scale,
                "z": 0.42,
            },
            "dragmode": "orbit",
            "camera": {
                "eye": {"x": 1.55, "y": -1.65, "z": 1.2},
                "up": {"x": 0, "y": 0, "z": 1},
                "projection": {"type": "perspective"},
            },
        },
    )
    return figure


def build_error_heatmap_figure(
    error_map: np.ndarray,
    *,
    dark_mode: bool = False,
) -> go.Figure:
    """Build a standalone autoencoder absolute reconstruction-error heatmap."""
    values = np.asarray(error_map, dtype=float).squeeze()
    if values.ndim != 2 or values.size == 0:
        raise ValueError("The autoencoder error map must be a non-empty 2-D array.")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("The autoencoder error map must contain finite, non-negative values.")
    colorscale = [
        [position / (len(ERROR_HEATMAP_COLORS) - 1), color]
        for position, color in enumerate(ERROR_HEATMAP_COLORS)
    ]
    theme = _scene_theme(dark_mode)
    height, width = values.shape
    figure = go.Figure(
        go.Heatmap(
            z=values,
            x=np.arange(width),
            y=np.arange(height),
            colorscale=colorscale,
            zmin=0,
            zmax=max(float(values.max()), 1e-6),
            colorbar={
                "title": "Absolute error",
                "len": 0.88,
                "thickness": 14,
                "outlinewidth": 0,
            },
            name="Autoencoder error",
            hovertemplate="input x %{x} px<br>input y %{y} px<br>Absolute error %{z:.5f}<extra></extra>",
        )
    )
    layout = plotly_template(dark_mode)["layout"]
    layout.update(
        {
            "title": {
                "text": "Autoencoder reconstruction error",
                "x": 0.02,
                "xanchor": "left",
            },
            "width": int(np.clip(560 * width / height, 320, 760)),
            "height": int(np.clip(560 * height / width, 300, 560)),
            "margin": {"l": 8, "r": 8, "t": 48, "b": 8},
            "xaxis": {
                **layout["xaxis"],
                "title": "Autoencoder input X (px)",
                "scaleanchor": "y",
                "scaleratio": 1,
                "constrain": "domain",
                "showgrid": False,
                "zeroline": False,
            },
            "yaxis": {
                **layout["yaxis"],
                "title": "Autoencoder input Y (px)",
                "autorange": "reversed",
                "constrain": "domain",
                "showgrid": False,
                "zeroline": False,
            },
            "plot_bgcolor": theme["surface"],
        }
    )
    figure.update_layout(**layout)
    return figure


def build_illustrative_detection_scene_figure(
    image: np.ndarray | Image.Image,
    detections: list[dict[str, Any]],
    *,
    selected_detection_index: int | None = None,
    dark_mode: bool = False,
) -> go.Figure:
    """Build a synthetic 3D scene that places real 2D YOLO detections in image coordinates."""
    image_array = np.asarray(image)
    image_height, image_width = image_array.shape[:2]
    objects = _detection_geometry(image_array.shape, detections)
    theme = _scene_theme(dark_mode)
    figure = go.Figure()
    scale = float(max(image_width, image_height))
    seabed_x, seabed_y, seabed_intensity = intensity_surface_grid(
        image,
        max_dimension=80,
    )
    mesh_x, mesh_y = np.meshgrid(seabed_x, seabed_y)
    normalized_x = mesh_x / max(image_width - 1, 1)
    normalized_y = mesh_y / max(image_height - 1, 1)
    broad_ridge = (
        np.sin(2 * np.pi * (2.1 * normalized_x + 0.35 * normalized_y))
        * np.cos(2 * np.pi * (1.35 * normalized_y - 0.2 * normalized_x))
    )
    fine_ripple = np.sin(
        2 * np.pi * (7.5 * normalized_x + 4.2 * normalized_y)
    ) * np.cos(2 * np.pi * (2.7 * normalized_x - 8.0 * normalized_y))
    seabed_z = (
        -0.075 * scale
        + (seabed_intensity - 0.5) * 0.018 * scale
        + broad_ridge * 0.0045 * scale
        + fine_ripple * 0.0014 * scale
    )
    seabed_texture = np.clip(
        0.66 * seabed_intensity
        + 0.22 * (0.5 + broad_ridge * 0.5)
        + 0.12 * (0.5 + fine_ripple * 0.5),
        0,
        1,
    )
    figure.add_trace(
        go.Surface(
            x=mesh_x,
            y=mesh_y,
            z=seabed_z,
            surfacecolor=seabed_texture,
            colorscale=[
                [position / (len(SEABED_COLORS) - 1), color]
                for position, color in enumerate(SEABED_COLORS)
            ],
            cmin=0,
            cmax=1,
            opacity=1,
            lighting={
                "ambient": 0.38,
                "diffuse": 0.84,
                "specular": 0.3,
                "roughness": 0.9,
                "fresnel": 0.16,
            },
            lightposition={"x": -image_width, "y": -image_height, "z": 1.8 * scale},
            name="Illustrative seabed · sonar-textured relief",
            hovertemplate=(
                "Illustrative relief · not measured depth"
                "<br>Texture / sonar return %{surfacecolor:.3f}"
                "<br>x %{x:.0f} px · y %{y:.0f} px<extra></extra>"
            ),
        )
    )

    object_centers_z: list[float] = []
    for item in objects:
        box_width = item["x2"] - item["x1"]
        box_height = item["y2"] - item["y1"]
        center_x = (item["x1"] + item["x2"]) / 2
        center_y = (item["y1"] + item["y2"]) / 2
        seabed_column = int(np.argmin(np.abs(seabed_x - center_x)))
        seabed_row = int(np.argmin(np.abs(seabed_y - center_y)))
        object_base = float(seabed_z[seabed_row, seabed_column])
        object_height = min(
            min(box_width, box_height) * 0.36,
            scale * 0.06,
        )
        selected = item["index"] == selected_detection_index
        figure.add_trace(
            _detection_footprint(
                item,
                base=object_base,
                selected=selected,
                scale=scale,
            )
        )
        figure.add_trace(
            _contact_shadow(
                item,
                base=object_base,
                scale=scale,
                selected=selected,
            )
        )
        if item["class_name"] == "shipwreck":
            figure.add_traces(
                _shipwreck_meshes(
                    item,
                    base=object_base,
                    height=object_height,
                    selected=selected,
                )
            )
        elif item["class_name"] == "ghost_net":
            figure.add_traces(
                _ghost_net_meshes(
                    item,
                    base=object_base,
                    height=object_height,
                    selected=selected,
                )
            )
        elif item["class_name"] == "submarine_pipeline":
            figure.add_traces(
                _round_body_meshes(
                    item,
                    base=object_base,
                    selected=selected,
                    geometry_type="pipeline",
                )
            )
        elif item["class_name"] == "mine_cylinder":
            figure.add_traces(
                _round_body_meshes(
                    item,
                    base=object_base,
                    selected=selected,
                    geometry_type="mine_cylinder",
                )
            )
        elif item["class_name"] == "crab_pot":
            figure.add_trace(
                _crab_pot_mesh(
                    item,
                    base=object_base,
                    height=object_height,
                    selected=selected,
                )
            )
        else:
            figure.add_trace(
                _box_mesh(
                    x1=item["x1"],
                    x2=item["x2"],
                    y1=item["y1"],
                    y2=item["y2"],
                    z1=object_base,
                    z2=object_base + object_height,
                    name=f"{item['label']} · simulated bounding proxy",
                    detection_index=item["index"],
                    geometry_type="bounding_proxy",
                    color=(
                        SELECTION_COLOR
                        if selected
                        else class_color(item["class_name"])
                    ),
                    opacity=0.92 if selected else 0.62,
                )
            )
        object_centers_z.append(object_base + object_height * 0.55)

    selectable_trace_index = len(figure.data)
    figure.add_trace(
        go.Scatter3d(
            x=[(item["x1"] + item["x2"]) / 2 for item in objects],
            y=[(item["y1"] + item["y2"]) / 2 for item in objects],
            z=object_centers_z,
            mode="markers",
            text=[item["label"] for item in objects],
            customdata=[
                [item["index"], item["confidence"]]
                for item in objects
            ],
            marker={
                "size": [
                    16 if item["index"] == selected_detection_index else 8
                    for item in objects
                ],
                "color": [
                    SELECTION_COLOR
                    if item["index"] == selected_detection_index
                    else "#F2EBDD"
                    for item in objects
                ],
                "line": {
                    "color": [
                        SELECTION_COLOR
                        if item["index"] == selected_detection_index
                        else theme["background"]
                        for item in objects
                    ],
                    "width": 2.5 if selected_detection_index is not None else 1,
                },
            },
            name="YOLO detections",
            meta={"role": "model_output"},
            hovertemplate=(
                "YOLO output · %{text}<br>Confidence %{customdata[1]:.3f}"
                "<br>Source X %{x:.0f} px · Y %{y:.0f} px"
                "<br>Vertical position is illustrative, not measured<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        **plotly_template(dark_mode)["layout"],
        title={
            "text": "Illustrative geometry · actual YOLO positions",
            "x": 0.02,
            "xanchor": "left",
        },
        height=540,
        margin={"l": 0, "r": 0, "t": 50, "b": 0},
        meta={"selectable_trace_index": selectable_trace_index},
        uirevision="illustrative-sonar-detection-scene",
        scene={
            "bgcolor": theme["surface"],
            "xaxis": {
                "title": "Image X (source px)",
                "range": [0, image_width - 1],
                "gridcolor": theme["border"],
                "backgroundcolor": theme["surface"],
                "showspikes": False,
            },
            "yaxis": {
                "title": "Image Y (source px)",
                "autorange": "reversed",
                "gridcolor": theme["border"],
                "backgroundcolor": theme["surface"],
                "showspikes": False,
            },
            "zaxis": {
                "title": "Simulated height (not depth)",
                "range": [-0.14 * scale, 0.11 * scale],
                "gridcolor": theme["border"],
                "backgroundcolor": theme["surface"],
                "showspikes": False,
            },
            "aspectmode": "manual",
            "aspectratio": {
                "x": image_width / scale,
                "y": image_height / scale,
                "z": 0.25,
            },
            "dragmode": "orbit",
            "camera": {
                "eye": {"x": 1.45, "y": -1.85, "z": 1.35},
                "up": {"x": 0, "y": 0, "z": 1},
                "projection": {"type": "orthographic"},
            },
        },
    )
    return figure


def selected_detection_from_points(
    points: list[dict[str, Any]],
    detection_indices: list[int],
    selectable_trace_index: int,
) -> int | None:
    """Map a Plotly point event to its original YOLO detection index."""
    for point in reversed(points):
        if point.get("curve_number") != selectable_trace_index:
            continue
        point_index = point.get("point_index")
        if isinstance(point_index, int) and 0 <= point_index < len(detection_indices):
            return detection_indices[point_index]
    return None


def render_sonar_visualizations(
    image: np.ndarray | Image.Image,
    detections: list[dict[str, Any]],
    error_map: np.ndarray | None,
    *,
    key_prefix: str,
    dark_mode: bool = False,
) -> None:
    """Render linked sonar and illustrative detection views with a separate error map."""
    objects = _detection_geometry(np.asarray(image).shape, detections)
    detection_indices = [item["index"] for item in objects]
    selection_key = f"{key_prefix}_selected_detection"
    selection_options: list[str | int] = ["all", *detection_indices]

    def format_selection(value: str | int) -> str:
        if value == "all":
            return "All detected objects"
        item = objects[detection_indices.index(value)]
        return f"{item['index'] + 1}. {item['label']} · {item['confidence']:.2f}"

    st.selectbox(
        "Object selection · linked across both 3D views",
        options=selection_options,
        format_func=format_selection,
        key=selection_key,
        disabled=not detection_indices,
    )
    current_selection = st.session_state.get(selection_key, "all")
    selected_index = current_selection if isinstance(current_selection, int) else None
    figure_intensity = build_sonar_surface_figure(
        image,
        detections,
        selected_detection_index=selected_index,
        dark_mode=dark_mode,
    )
    figure_twin = build_illustrative_detection_scene_figure(
        image,
        detections,
        selected_detection_index=selected_index,
        dark_mode=dark_mode,
    )

    surface_tab, twin_tab, error_tab = st.tabs(
        ("Intensity Surface (3D)", "Illustrative 3D Scene", "Reconstruction Error Map"),
        key=f"{key_prefix}_visualization_tabs",
        on_change="rerun",
    )
    with surface_tab:
        st.caption(
            "The edge-preserving surface uses sonar intensity as simulated height, not measured "
            "elevation or depth. YOLO boxes and labels are actual model outputs."
        )
        _render_selectable_figure(
            figure_intensity,
            chart_key=f"{key_prefix}_surface_chart",
            selection_key=selection_key,
            detection_indices=detection_indices,
            alt="Interactive 3D sonar intensity surface with actual YOLO bounding boxes and labels.",
        )
    with twin_tab:
        st.info(
            "Illustrative 3D scene — not a measured digital twin. The surface texture comes from this "
            "sonar image; relief, object shapes, and shadows are generated for display. YOLO produces "
            "only 2D classes, boxes, and confidence scores; their positions here use source-image pixels. "
            "No object height, range, depth, or seabed elevation is estimated. The separate NOAA "
            "bathymetry view uses real soundings, but they are not aligned to this sonar image."
        )
        if not detection_indices:
            st.info("No YOLO detections are available to place in this illustrative scene.")
        _render_selectable_figure(
            figure_twin,
            chart_key=f"{key_prefix}_digital_twin_chart",
            selection_key=selection_key,
            detection_indices=detection_indices,
            alt="Synthetic 3D scene showing the source sonar image and 2D YOLO detection positions.",
        )
    with error_tab:
        if error_map is None:
            st.info("Autoencoder error-map output is unavailable; no substitute heatmap was generated.")
        else:
            st.caption(
                "Pixelwise absolute reconstruction error from the existing autoencoder. "
                "This independent review signal is not a class prediction or probability."
            )
            heatmap_columns = st.columns([1, 3, 1], gap="small")
            with heatmap_columns[1]:
                heatmap_figure = build_error_heatmap_figure(
                    error_map,
                    dark_mode=dark_mode,
                )
                st.plotly_chart(
                    heatmap_figure,
                    width=heatmap_figure.layout.width,
                    height=heatmap_figure.layout.height,
                    theme=None,
                    key=f"{key_prefix}_error_heatmap",
                    config={"displaylogo": False},
                    alt="Separate heatmap of autoencoder absolute reconstruction error.",
                )


def _render_selectable_figure(
    figure: go.Figure,
    *,
    chart_key: str,
    selection_key: str,
    detection_indices: list[int],
    alt: str,
) -> None:
    selectable_trace_index = figure.layout.meta["selectable_trace_index"]

    def sync_selection() -> None:
        chart_state = st.session_state.get(chart_key)
        if chart_state is None:
            return
        selection = chart_state.get("selection", {})
        points = selection.get("points", [])
        if not points:
            st.session_state[selection_key] = "all"
            return
        selected_index = selected_detection_from_points(
            points,
            detection_indices,
            selectable_trace_index,
        )
        if selected_index is not None:
            st.session_state[selection_key] = selected_index

    st.plotly_chart(
        figure,
        width="stretch",
        height="content",
        theme=None,
        key=chart_key,
        on_select=sync_selection,
        selection_mode="points",
        config={
            "displaylogo": False,
            "displayModeBar": True,
            "scrollZoom": True,
        },
        alt=alt,
    )
