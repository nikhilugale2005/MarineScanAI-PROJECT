from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.bathymetry import (
    grid_bathymetry_surface,
    parse_noaa_xml_metadata,
    parse_noaa_xyz,
)
from ui.bathymetry_visualization import build_bathymetry_terrain_figure


class BathymetryTests(unittest.TestCase):
    def test_parse_grid_and_visualize_synthetic_xyz(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            xyz_path = Path(tmp) / "sample.xyz"
            rows = [
                f"{-162.70 + i * 0.01:.5f} {9.90 + j * 0.01:.5f} {-4500.0 - i * 5.0 - j * 2.0:.2f}"
                for i in range(6)
                for j in range(6)
            ]
            xyz_path.write_text("\n".join(rows), encoding="utf-8")

            cloud = parse_noaa_xyz(xyz_path)
            self.assertEqual(cloud.point_count, 36)
            summary = cloud.summary()
            self.assertAlmostEqual(summary["depth_bounds_m"][1], -4500.0)
            self.assertGreater(summary["point_density_per_km2"], 0.0)

            gridded = grid_bathymetry_surface(cloud, grid_size=6, interpolate_passes=1)
            self.assertEqual(gridded["depth_grid_m"].shape, (6, 6))
            self.assertEqual(gridded["measured_cell_count"], 36)

            fig, stats = build_bathymetry_terrain_figure(cloud, grid_size=6, show_point_cloud=True)
            self.assertEqual(len(fig.data), 2)
            self.assertEqual(stats["point_count"], 36)

    def test_noaa_rb1601_real_sample_if_present(self) -> None:
        xyz_path = Path("datasets/KingmanPalmyra_line_411.xyz.mb162")
        xml_path = Path("datasets/RB1601_Multibeam.xml")
        if not xyz_path.is_file() or not xml_path.is_file():
            self.skipTest("NOAA RB1601 sample files are not present locally.")

        cloud = parse_noaa_xyz(xyz_path)
        self.assertEqual(cloud.point_count, 165701)
        summary = cloud.summary()
        self.assertLess(summary["depth_bounds_m"][0], -4900.0)
        self.assertGreater(summary["depth_bounds_m"][1], -4400.0)

        meta = parse_noaa_xml_metadata(xml_path)
        self.assertTrue(any("4326" in item for item in meta["epsg_identifiers"]))

    def test_parse_xml_metadata_prioritizes_file_identifier_and_rejects_malformed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = Path(tmp) / "meta.xml"
            xml_path.write_text(
                (
                    "<MI_Metadata>"
                    "<language><CharacterString>eng; USA</CharacterString></language>"
                    "<fileIdentifier><CharacterString>noaa:RB1601</CharacterString></fileIdentifier>"
                    "<dateStamp><Date>2024-06-15</Date></dateStamp>"
                    "</MI_Metadata>"
                ),
                encoding="utf-8",
            )
            parsed = parse_noaa_xml_metadata(xml_path)
            self.assertEqual(parsed["file_identifier"], "noaa:RB1601")
            self.assertEqual(parsed["date_stamp"], "2024-06-15")

            bad_xml = Path(tmp) / "bad.xml"
            bad_xml.write_text("<unclosed>", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid NOAA XML"):
                parse_noaa_xml_metadata(bad_xml)


if __name__ == "__main__":
    unittest.main()
