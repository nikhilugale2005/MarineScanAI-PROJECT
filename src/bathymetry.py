"""Real bathymetric point-cloud parsing and gridded seabed reconstruction.

Supports whitespace-separated XYZ soundings (e.g. NOAA RB1601 multibeam
``KingmanPalmyra_line_411.xyz.mb162``) and companion ISO-19115 / FGDC XML
metadata without modifying source survey files.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class BathymetryPointCloud:
    """Validated 3-D bathymetric point cloud in geographic WGS84 coordinates."""

    lon: np.ndarray
    lat: np.ndarray
    depth_m: np.ndarray
    source_path: str
    crs: str
    vertical_datum: str

    @property
    def point_count(self) -> int:
        return int(self.lon.size)

    def summary(self) -> dict[str, Any]:
        """Return coverage, depth range, and approximate survey density metrics."""
        if self.point_count == 0:
            raise ValueError("Bathymetry point cloud is empty.")
        lon_min, lon_max = float(self.lon.min()), float(self.lon.max())
        lat_min, lat_max = float(self.lat.min()), float(self.lat.max())
        depth_min, depth_max = float(self.depth_m.min()), float(self.depth_m.max())
        mean_lat_rad = math.radians((lat_min + lat_max) / 2.0)
        width_km = max(1e-6, (lon_max - lon_min) * 111.32 * math.cos(mean_lat_rad))
        height_km = max(1e-6, (lat_max - lat_min) * 110.574)
        bbox_area_km2 = width_km * height_km
        return {
            "point_count": self.point_count,
            "crs": self.crs,
            "vertical_datum": self.vertical_datum,
            "lon_bounds": (lon_min, lon_max),
            "lat_bounds": (lat_min, lat_max),
            "depth_bounds_m": (depth_min, depth_max),
            "mean_depth_m": float(self.depth_m.mean()),
            "relief_m": float(depth_max - depth_min),
            "span_km": (width_km, height_km),
            "bbox_area_km2": bbox_area_km2,
            "point_density_per_km2": float(self.point_count / bbox_area_km2),
        }


def parse_noaa_xyz(
    xyz_path: Path,
    *,
    crs: str = "EPSG:4326 (WGS84, provisional XYZ column order)",
    vertical_datum: str = "Instantaneous sea level (meters)",
) -> BathymetryPointCloud:
    """Load and validate a 3-column whitespace-delimited bathymetry XYZ file."""
    if not xyz_path.is_file():
        raise FileNotFoundError(f"Bathymetry XYZ file not found: {xyz_path}")

    data = np.loadtxt(xyz_path, dtype=np.float64)
    if data.ndim == 1:
        if data.size != 3:
            raise ValueError("XYZ bathymetry rows must contain exactly 3 numeric columns.")
        data = data[None, :]
    if data.ndim != 2 or data.shape[1] != 3 or data.shape[0] == 0:
        raise ValueError(
            f"Expected non-empty Nx3 numeric XYZ table in {xyz_path}, got shape {data.shape}."
        )
    if not np.isfinite(data).all():
        raise ValueError("Bathymetry XYZ contains NaN or infinite coordinate values.")

    lon = data[:, 0]
    lat = data[:, 1]
    depth_m = data[:, 2]
    if np.any((lon < -180.0) | (lon > 180.0)):
        raise ValueError("Longitude values must lie within [-180, 180] degrees.")
    if np.any((lat < -90.0) | (lat > 90.0)):
        raise ValueError("Latitude values must lie within [-90, 90] degrees.")

    return BathymetryPointCloud(
        lon=lon,
        lat=lat,
        depth_m=depth_m,
        source_path=str(xyz_path),
        crs=crs,
        vertical_datum=vertical_datum,
    )


def parse_noaa_xml_metadata(xml_path: Path) -> dict[str, Any]:
    """Extract key survey metadata and CRS bounds from a NOAA ISO-19115 XML file."""
    if not xml_path.is_file():
        raise FileNotFoundError(f"NOAA XML metadata file not found: {xml_path}")
    try:
        tree = ET.parse(xml_path)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid NOAA XML metadata in {xml_path}: {exc}") from exc
    root = tree.getroot()

    def first_text(tag_suffix: str) -> str | None:
        for elem in root.iter():
            if elem.tag.endswith(tag_suffix) and elem.text and elem.text.strip():
                return elem.text.strip()
        return None

    def first_nested_text(parent_suffix: str, child_suffixes: tuple[str, ...]) -> str | None:
        for parent in root.iter():
            if not parent.tag.endswith(parent_suffix):
                continue
            for child in parent.iter():
                if child is parent:
                    continue
                if any(child.tag.endswith(suffix) for suffix in child_suffixes) and child.text and child.text.strip():
                    return child.text.strip()
        return None

    epsg_codes = sorted(
        {
            elem.text.strip()
            for elem in root.iter()
            if elem.tag.endswith("CharacterString")
            and elem.text
            and "EPSG:" in elem.text
        }
    )
    return {
        "file_identifier": first_nested_text("fileIdentifier", ("CharacterString",))
        or first_text("CharacterString"),
        "date_stamp": first_nested_text("dateStamp", ("Date", "DateTime"))
        or first_text("Date"),
        "epsg_identifiers": epsg_codes,
        "west_bound_lon": first_text("westBoundLongitude"),
        "east_bound_lon": first_text("eastBoundLongitude"),
        "south_bound_lat": first_text("southBoundLatitude"),
        "north_bound_lat": first_text("northBoundLatitude"),
    }


def grid_bathymetry_surface(
    cloud: BathymetryPointCloud,
    *,
    grid_size: int = 120,
    interpolate_passes: int = 3,
) -> dict[str, Any]:
    """Bin XYZ soundings onto a regular lat/lon grid with tracked measured coverage.

    Empty cells adjacent to measured soundings can optionally be filled via
    local valid-neighbor averaging (``interpolate_passes``), while preserving
    ``measured_mask`` so callers always know which cells contain direct soundings.
    """
    if grid_size < 4:
        raise ValueError("grid_size must be at least 4.")
    if interpolate_passes < 0:
        raise ValueError("interpolate_passes must be non-negative.")

    lon_min, lon_max = float(cloud.lon.min()), float(cloud.lon.max())
    lat_min, lat_max = float(cloud.lat.min()), float(cloud.lat.max())
    lon_span = max(1e-9, lon_max - lon_min)
    lat_span = max(1e-9, lat_max - lat_min)

    col_idx = np.clip(
        np.round((cloud.lon - lon_min) / lon_span * (grid_size - 1)).astype(np.int64),
        0,
        grid_size - 1,
    )
    row_idx = np.clip(
        np.round((cloud.lat - lat_min) / lat_span * (grid_size - 1)).astype(np.int64),
        0,
        grid_size - 1,
    )

    sums = np.zeros((grid_size, grid_size), dtype=np.float64)
    counts = np.zeros((grid_size, grid_size), dtype=np.int64)
    np.add.at(sums, (row_idx, col_idx), cloud.depth_m)
    np.add.at(counts, (row_idx, col_idx), 1)

    measured_mask = counts > 0
    z_grid = np.full((grid_size, grid_size), np.nan, dtype=np.float64)
    z_grid[measured_mask] = sums[measured_mask] / counts[measured_mask]

    filled = z_grid.copy()
    for _ in range(interpolate_passes):
        missing = np.isnan(filled)
        if not np.any(missing):
            break
        valid = (~missing).astype(np.float64)
        padded_val = np.pad(np.where(missing, 0.0, filled), 1, mode="constant", constant_values=0.0)
        padded_wt = np.pad(valid, 1, mode="constant", constant_values=0.0)
        neighbor_sum = np.zeros_like(filled)
        neighbor_wt = np.zeros_like(filled)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ys = slice(1 + dy, 1 + dy + grid_size)
                xs = slice(1 + dx, 1 + dx + grid_size)
                neighbor_sum += padded_val[ys, xs]
                neighbor_wt += padded_wt[ys, xs]
        can_fill = missing & (neighbor_wt > 0)
        if not np.any(can_fill):
            break
        filled[can_fill] = neighbor_sum[can_fill] / neighbor_wt[can_fill]

    lon_axis = np.linspace(lon_min, lon_max, grid_size)
    lat_axis = np.linspace(lat_min, lat_max, grid_size)
    total_cells = grid_size * grid_size
    measured_cells = int(measured_mask.sum())
    interpolated_cells = int((~np.isnan(filled) & ~measured_mask).sum())
    return {
        "lon_axis": lon_axis,
        "lat_axis": lat_axis,
        "depth_grid_m": filled,
        "counts_grid": counts,
        "measured_mask": measured_mask,
        "measured_cell_count": measured_cells,
        "interpolated_cell_count": interpolated_cells,
        "coverage_fraction": float(measured_cells / total_cells),
        "filled_coverage_fraction": float((measured_cells + interpolated_cells) / total_cells),
    }
